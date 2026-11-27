"""Limpieza: redundancias determinísticas y códigos especiales INE (T05, §2.3 y §3.2)."""
import numpy as np
import pandas as pd

from .config import (INE_CODES, NA85_SUFFIX, NO_APLICA_LABEL,
                     NO_SENTINEL_MAP, REDUNDANT_DERIVED, SPECIAL_CODES_REPORTED)


def drop_redundant(X, mapping=REDUNDANT_DERIVED):
    """Elimina binarizaciones INE que son función determinística de otra columna.

    Antes de eliminar se afirma, en tiempo de ejecución, que cada combinación
    de valores de la(s) columna(s) origen implica un único valor de la derivada.
    Devuelve (X_sin_redundantes, lista_eliminadas).
    """
    dropped = []
    for derived, origins in mapping.items():
        if derived not in X.columns:
            continue
        n_values = X.groupby(origins, dropna=False)[derived].nunique(dropna=False)
        if (n_values > 1).any():
            raise AssertionError(f"{derived} no está determinada por {origins}; no se elimina a ciegas.")
        dropped.append(derived)
    return X.drop(columns=dropped), dropped


def special_codes_by_column(X, codes=SPECIAL_CODES_REPORTED, exclude=NO_SENTINEL_MAP):
    """Tabla columna x código con el número de celdas que contienen cada código especial,
    más el número de NaN nativos. Se calcula ANTES del mapeo (insumo del EDA)."""
    cols = [c for c in X.columns if c not in exclude and pd.api.types.is_numeric_dtype(X[c])]
    table = pd.DataFrame({code: (X[cols] == code).sum() for code in codes})
    table["nan_nativo"] = X[cols].isna().sum()
    return table


def count_special_codes(X, codes=SPECIAL_CODES_REPORTED, exclude=NO_SENTINEL_MAP):
    """Resumen {código: {n_celdas, n_columnas}} sobre las columnas candidatas."""
    table = special_codes_by_column(X, codes, exclude)
    return {str(code): {"n_celdas": int(table[code].sum()), "n_columnas": int((table[code] > 0).sum())}
            for code in codes}


def map_ine_codes(X, column_types, no_map=NO_SENTINEL_MAP):
    """Traduce los códigos especiales INE según el tipo de variable (§3.2).

    - Ordinales y binarias: se crea la bandera {col}__na85 = (col == 85) si la
      columna contiene algún 85, y luego {85, 88, 96, 99, -88, -99, 999} -> NaN.
      Así "no aplica" no se confunde con un punto de la escala, pero tampoco se pierde.
    - Nominales: 85 -> "no_aplica"; {88, 96, 99, ...} -> NaN (luego "faltante"
      en el imputador); 77 ("otro") se conserva; todo se convierte a texto.
    - Numéricas de dominio amplio y la comuna (NO_SENTINEL_MAP) no se tocan.

    Es una transformación pura fila a fila: no aprende parámetros de los datos
    (la única dependencia del conjunto es decidir si una bandera __na85 tiene
    al menos un 1, lo que no usa y). Por eso puede aplicarse antes del split sin fuga.
    """
    struct, missing = INE_CODES["NA_STRUCT"], INE_CODES["NA_MISSING"]
    to_nan = sorted(struct | missing)
    out = X.copy()
    new_flags = {}
    for col in column_types["ord"] + column_types["bin"]:
        if col in no_map:
            continue
        is85 = out[col].isin(struct)
        if is85.any():
            new_flags[col + NA85_SUFFIX] = is85.astype(np.int8)
        out[col] = out[col].where(~out[col].isin(to_nan), np.nan)
    for col in column_types["nom"]:
        if col in no_map:
            continue
        s = out[col]
        as_text = s.map(lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else v)
        as_text = as_text.where(~s.isin(sorted(missing)), np.nan)
        as_text = as_text.where(~s.isin(sorted(struct)), NO_APLICA_LABEL)
        out[col] = as_text.astype(object)
    if new_flags:
        out = pd.concat([out, pd.DataFrame(new_flags, index=out.index)], axis=1)
    return out


def assert_codes_mapped(X, column_types, no_map=NO_SENTINEL_MAP):
    """Afirma que, tras el mapeo, ninguna columna numérica mapeable conserva 85/88/96/99."""
    residual = {}
    for col in column_types["num"] + column_types["ord"] + column_types["bin"]:
        if col in no_map or not pd.api.types.is_numeric_dtype(X[col]):
            continue
        n = int(X[col].isin([85, 88, 96, 99]).sum())
        if n:
            residual[col] = n
    if residual:
        raise AssertionError(f"Códigos especiales sin mapear: {residual}")

