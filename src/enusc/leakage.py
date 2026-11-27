"""Verificación del objetivo y auditoría de target leakage (T04, §2 y §3.1).

Las exclusiones se deciden por NOMBRE de columna (reglas declarativas de
config.py), nunca mirando la correlación con y: así la selección no depende
de los datos y no puede filtrar información del objetivo.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import (AUC_ALARM, DMCS_COMPONENTS, EXPECTED_LEAKAGE_COUNTS,
                     EXPECTED_TARGET_COUNTS, LEAKAGE_EXACT, LEAKAGE_EXTRA_B,
                     LEAKAGE_PREFIXES, SCREEN_WHITELIST_EXACT,
                     SCREEN_WHITELIST_PREFIXES, TARGET)


def assert_target(df, target=TARGET):
    """Afirma que el objetivo es binario {0, 1} y sin nulos.

    Si aparece el valor 10 (la errata del enunciado) u otro código, se detiene
    la ejecución en lugar de recodificar en silencio. Devuelve los conteos.
    """
    y = df[target]
    if y.isna().any():
        raise ValueError(f"{target} contiene {int(y.isna().sum())} NaN tras el filtro Kish; "
                         "revise el filtro o la versión del CSV.")
    values = set(pd.unique(y).tolist())
    if values != {0, 1}:
        raise ValueError(f"{target} debe tomar solo los valores {{0, 1}}; se observó {sorted(values)}. "
                         "No se recodifica automáticamente (ver §3.1 de ARCHITECTURE.md).")
    counts = {int(k): int(v) for k, v in y.value_counts().sort_index().items()}
    if counts != EXPECTED_TARGET_COUNTS:
        # Advertencia (no error): una versión nueva del CSV del INE no debe romper el notebook.
        warnings.warn(f"Conteos de {target} = {counts} difieren de los verificados en diseño "
                      f"{EXPECTED_TARGET_COUNTS}. Investigue antes de interpretar resultados.")
    return counts


def assert_reconstruction(df, target=TARGET, components=DMCS_COMPONENTS):
    """Afirma que OR(7 DMCS == 1) reproduce el objetivo en el 100 % de las filas.

    Es la evidencia de que los 7 componentes son el objetivo desagregado
    (fuga determinística, categoría A1). RDV/RDDV son NaN en hogares sin
    vehículo: un NaN cuenta como "no victimizado" en ese delito.
    Devuelve la fracción de coincidencia (debe ser 1.0).
    """
    rebuilt = (df[components] == 1).any(axis=1).astype(int)
    match = float((rebuilt.values == df[target].astype(int).values).mean())
    if match != 1.0:
        raise AssertionError(f"OR({components}) coincide con {target} solo en {match:.4%} "
                             "de las filas: el CSV cambió o la definición del objetivo no es la esperada.")
    return match


def _is_vehicle_whitelisted(col):
    """Preguntas SCREEN_ sobre tenencia y uso de vehículo: perfil del hogar, no delito."""
    return col in SCREEN_WHITELIST_EXACT or col.startswith(tuple(SCREEN_WHITELIST_PREFIXES))


def leakage_category(col):
    """Devuelve la categoría de fuga (§2.2) de una columna, o None si es candidata."""
    for cat, names in LEAKAGE_EXACT.items():
        if col in names:
            return cat
    if col in LEAKAGE_EXTRA_B:
        return "B"
    for cat, prefixes in LEAKAGE_PREFIXES.items():
        if col.startswith(tuple(prefixes)):
            if cat == "B" and _is_vehicle_whitelisted(col):
                return None
            return cat
    return None


def split_leakage(columns):
    """Separa las columnas en candidatas (keep) y excluidas por categoría.

    Devuelve (keep, excluded_by_category) con excluded_by_category = {cat: [cols]}.
    El objetivo aparece como categoría "T" para que el total cuadre con §2.2.
    """
    keep, excluded = [], {cat: [] for cat in EXPECTED_LEAKAGE_COUNTS}
    for col in columns:
        cat = leakage_category(col)
        if cat is None:
            keep.append(col)
        else:
            excluded[cat].append(col)
    observed = {cat: len(cols) for cat, cols in excluded.items()}
    if observed != EXPECTED_LEAKAGE_COUNTS:
        warnings.warn(f"Conteo de exclusiones por categoría {observed} difiere del diseño "
                      f"{EXPECTED_LEAKAGE_COUNTS}.")
    return keep, excluded


def assert_no_leakage(columns):
    """Afirma que ninguna columna de X cae en la lista negra o en un prefijo prohibido."""
    bad = [c for c in columns if leakage_category(c) is not None]
    if bad:
        raise AssertionError(f"Columnas con fuga presentes en X: {bad}")
    missing_whitelist = [c for c in SCREEN_WHITELIST_EXACT if c not in columns]
    if missing_whitelist:
        raise AssertionError(f"Faltan columnas de vehículo de la lista blanca: {missing_whitelist}")


def build_xy(df, keep, target=TARGET):
    """Construye X (solo columnas candidatas) e y (entero 0/1)."""
    assert_no_leakage(keep)
    X = df[keep].copy()
    y = df[target].astype(int).rename("y")
    return X, y


def univariate_auc(X, y):
    """AUC univariado de cada columna y de su indicador de nulo.

    Cada columna se trata como categórica (todos los predictores son códigos
    enteros; NaN es un nivel más) y cada fila recibe como puntaje la tasa de
    y = 1 de su categoría. Ese ordenamiento es el mejor posible para una
    sola variable, por lo que el AUC resultante es una COTA SUPERIOR del poder
    discriminante univariado (y siempre >= 0,5). Debe calcularse solo sobre train.
    Devuelve un DataFrame ordenado de mayor a menor AUC.
    """
    y = np.asarray(y)
    rows = []
    for col in X.columns:
        key = X[col].astype(object).where(X[col].notna(), "__nan__").astype(str)
        rate = pd.Series(y).groupby(key.values).transform("mean").values
        auc = roc_auc_score(y, rate) if np.unique(rate).size > 1 else 0.5
        isna = X[col].isna().values
        auc_na = 0.5
        if 0 < isna.sum() < len(isna):
            auc_na = roc_auc_score(y, isna)
            auc_na = max(auc_na, 1 - auc_na)
        rows.append({"feature": col, "auc": float(auc), "auc_null_indicator": float(auc_na)})
    out = pd.DataFrame(rows)
    out["auc_max"] = out[["auc", "auc_null_indicator"]].max(axis=1)
    return out.sort_values("auc_max", ascending=False).reset_index(drop=True)


def assert_no_residual_leakage(auc_table, threshold=AUC_ALARM):
    """Detiene la ejecución si alguna columna (o su indicador de nulo) supera el umbral."""
    flagged = auc_table[auc_table["auc_max"] > threshold]
    if len(flagged):
        raise AssertionError("Posible fuga residual (AUC univariado > "
                             f"{threshold}): {flagged[['feature', 'auc', 'auc_null_indicator']].to_dict('records')}")
