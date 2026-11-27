"""Ingeniería de variables de hogar y tipado de columnas (T06, §3.3 y §3.4)."""
import re

import pandas as pd

from .config import NA85_SUFFIX

# --------------------------------------------------------------------------
# Contrato de tipos (§3.3). Cada regla es un nombre exacto o una expresión
# regular anclada; toda columna final debe caer en exactamente un tipo.
# --------------------------------------------------------------------------
COLUMN_TYPES = {
    # Conteos: imputación por mediana + escalado.
    "num": [
        "IH_residencia_habitual", "IH_cantidad_hogar", "IH_numero_grupos",
        "hh_n_personas", "hh_n_menores15",
    ],
    # Escalas ordenadas: el código entero se usa como posición en la escala.
    # [HIPÓTESIS] el orden numérico de los códigos es monótono en la escala Likert.
    "ord": [
        "rph_edad", "rph_nivel", "rph_nse", r"re:rph_disc_[a-f]",
        r"re:P_AUMENTO_.+", r"re:P_INSEG_LUGARES_\d+", r"re:P_INSEG_OSCURO_\d+",
        r"re:P_INSEG_DIA_\d+", r"re:P_DESORDENES_\d+", r"re:P_INCIVILIDADES_\d+",
        r"re:EV_CONFIA_.+", r"re:EVAL_.+", "PRESENCIA_CARABINEROS", "ANTIG_SECTOR",
        "COSTOS_MEDIDAS", r"re:P_ACCIONES_VECINOS_\d+", "PRESENCIA_TRAFICO",
        "PRESENCIA_ARMAS",
    ],
    # Indicadores 0/1 (incluye las banderas __na85 creadas al mapear los códigos INE).
    "bin": [
        "com102", "rph_proveedor", "rph_desocupados", "rph_inactivos", "FILTRO_VEHIC",
        "PCOS", r"re:P_DELITO_PRONOSTICO__\d+", r"re:MEDIDAS_.+", r"re:ADOPTADAS_.+",
        r"re:VECINOS_MEDIDAS_.+", r"re:VECINOS_ADOPTADAS_.+",
        r"re:SCREEN_P_VEHI_DETA__\d+", r"re:SCREEN_USO_VEHICULO__\d+",
        r"re:MEDIO_DENUNCIA__\d+",  # + toda columna con sufijo __na85 (ver assign_types)
    ],
    # Categorías sin orden: one-hot.
    "nom": [
        "enc_region", "rph_parentesco", "rph_sexo", "rph_idgen", "rph_orientacion_sexual",
        "rph_pert_indigena", "rph_lugar_nacimiento", "rph_migracion", "rph_nacionalidad",
        "rph_estadocivil", r"re:rph_situacion_laboral_[ab]", "rph_categoria_ocupacional",
        "rph_ciuo", "rph_busqueda_empleo", "rph_disponibilidad_trabajar",
        "rph_razon_inactividad", "IH_comparte_gastos", r"re:P_FUENTE_INFO_.+",
        "P_EXPOS_DELITO", r"re:P_MOD_ACTIVIDADES_\d+", r"re:EV_CONOCE_.+",
        "SCREEN_PROP_VEHICULO", "CONOCE_DS", "UTILIZO_DS", "CONOCE_PAV_1", "USARIA_PAV_1",
        "DENUNCIO_TRAFICO", "MOTIVO_NO_DENUNCIA", "POSESION_ARMA", "ADQUISICION_ARMA",
        "MOTIVO_ARMA",
    ],
    # Alta cardinalidad (136 comunas): TargetEncoder (ADR-03).
    "rpc": ["enc_rpc"],
}
TYPE_ORDER = ["num", "ord", "bin", "nom", "rpc"]


def _matches(col, rule):
    """True si la columna cumple la regla (nombre exacto o 're:<regex>' anclada)."""
    if rule.startswith("re:"):
        return re.fullmatch(rule[3:], col) is not None
    return col == rule


def assign_types(columns, rules=COLUMN_TYPES):
    """Asigna cada columna a exactamente un tipo y afirma la partición.

    Columnas sin tipo o con más de un tipo detienen la ejecución con su lista,
    para que ninguna variable nueva entre al modelo sin una decisión explícita.
    """
    types = {t: [] for t in TYPE_ORDER}
    untyped, ambiguous = [], {}
    for col in columns:
        if col.endswith(NA85_SUFFIX):
            # Las banderas "no aplica" son siempre binarias, aunque su prefijo
            # coincida con una regla ordinal (p. ej. EVAL_ACUDE__na85).
            types["bin"].append(col)
            continue
        hits = [t for t in TYPE_ORDER if any(_matches(col, r) for r in rules[t])]
        if not hits:
            untyped.append(col)
        elif len(hits) > 1:
            ambiguous[col] = hits
        else:
            types[hits[0]].append(col)
    if untyped:
        raise ValueError(f"Columnas sin tipo asignado (añadir a COLUMN_TYPES): {untyped}")
    if ambiguous:
        raise ValueError(f"Columnas con más de un tipo: {ambiguous}")
    assert sum(len(v) for v in types.values()) == len(columns)
    return types


def household_aggregates(df_all, household_col="idhogar", age_col="rph_edad"):
    """Agregados de composición del hogar a partir de TODAS las filas de personas.

    - hh_n_personas: número de integrantes registrados del hogar.
    - hh_n_menores15: integrantes con rph_edad == 0 (tramo menor de 15 años;
      verificado que nunca ocurre en filas Kish).
    No usan el objetivo: son variables pre-evento y no generan fuga.
    """
    key = df_all[household_col]
    return pd.DataFrame({
        "hh_n_personas": key.groupby(key).size(),
        "hh_n_menores15": (df_all[age_col] == 0).groupby(key).sum().astype(int),
    })
