"""Configuración central del proyecto (T02).

Todas las constantes viven aquí para que cualquier decisión (semilla, umbrales,
listas de fuga, códigos INE) sea auditable en un único lugar. No hay rutas
absolutas: todo se resuelve relativo al directorio de trabajo del notebook.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Reproducibilidad y protocolo experimental (ADR-05, ADR-08)
# --------------------------------------------------------------------------
SEED = 42                      # semilla global: random_state, numpy y particiones
RANDOM_STATE = SEED            # alias usado en los estimadores de scikit-learn
TEST_SIZE = 0.20               # partición 80/20 estratificada
N_SPLITS = 5                   # StratifiedKFold para CV, umbral y tuning
FAST_MODE = False              # True solo para depurar; debe ser False en la entrega
ALLOW_DOWNLOAD = True          # si el CSV no está en disco, se descarga desde el INE
AUC_ALARM = 0.80               # AUC univariado sobre el cual se sospecha fuga residual
MISSING_DROP_THRESHOLD = 0.95  # fracción de nulos (en train) sobre la cual se elimina una columna
STRATIFY_TOLERANCE = 0.002     # diferencia máxima de prevalencia train/test (0,2 pp)
DPI = 300                      # resolución de todas las figuras exportadas
THRESHOLD_GRID = (0.05, 0.95, 0.01)   # barrido del umbral de decisión (inicio, fin, paso)
LEARNING_CURVE_SIZES = (0.2, 0.4, 0.6, 0.8, 1.0)   # np.linspace(0.2, 1.0, 5)
LEARNING_CURVE_FOLDS = 3
TUNING_FOLDS = 3
# Presupuesto de tuning (ADR-08): nº de candidatos de RandomizedSearchCV por modelo.
# Presupuesto total del notebook < 15 min: RF a lo sumo 6 candidatos (max_features=0.2
# multiplica ~5x el costo de cada árbol), HGB 10 y árbol 15 (ajustes baratos).
TUNING_N_ITER = {"tree": 15, "rf": 6, "hgb": 10}
TUNING_N_ITER_FAST = {"tree": 4, "rf": 2, "hgb": 3}
PERMUTATION_REPEATS = 5
# Paralelismo entre folds/candidatos. Se limita a 5 procesos: cada uno copia train y su
# modelo (~0,3–0,6 GB medidos), y con 12 procesos la máquina de referencia (16 GB) entra en swap.
N_JOBS = max(1, min(6, (os.cpu_count() or 2) - 1))
# La permutación solo predice (memoria baja por proceso): puede usar todos los núcleos.
N_JOBS_PREDICT = os.cpu_count() or 1

# --------------------------------------------------------------------------
# Rutas (siempre relativas: evita el fallo "No se ejecuta" por rutas locales)
# --------------------------------------------------------------------------
DATA_FILENAME = "enusc_2025.csv"
DATA_RAW_PATH = Path("data") / "raw" / DATA_FILENAME
DATA_ENV_VAR = "ENUSC_CSV"     # permite apuntar a otra ubicación sin editar código
DATA_URL = (
    "https://www.ine.gob.cl/docs/default-source/seguridad-ciudadana/bbdd/2025/"
    "base-de-datos---enusc-2025a0eee586a4154d18b91faf4d1b553658.csv"
    "?sfvrsn=abfba8c6_5&download=true"
)
CSV_SEP = ";"
RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
METRICS_PATH = RESULTS_DIR / "metrics.json"

# Valores de referencia verificados en la sesión de diseño (§0 de ARCHITECTURE.md).
# Una discrepancia se reporta como advertencia; no se "corrige" el código para coincidir.
EXPECTED_RAW_SHAPE = (160378, 1380)
EXPECTED_N_KISH = 55796
EXPECTED_TARGET_COUNTS = {0: 45400, 1: 10396}

# --------------------------------------------------------------------------
# Objetivo y sus componentes
# --------------------------------------------------------------------------
TARGET = "VH_DMCS"
# Los 7 DMCS; en la base anual 2025 "lesiones" se llama AGR.
DMCS_COMPONENTS = ["RVI", "RPS", "RFV", "HUR", "AGR", "RDV", "RDDV"]

# --------------------------------------------------------------------------
# Códigos especiales INE (§3.2)
# --------------------------------------------------------------------------
INE_CODES = {
    "NA_STRUCT": {85},                            # "no aplica": salto lógico, informativo
    "NA_MISSING": {88, 96, 99, -88, -99, 999},    # no sabe / sin dato / no responde -> NaN
    "OTHER": {77},                                # "otro": categoría válida
}
SPECIAL_CODES_REPORTED = [77, 85, 88, 96, 99]     # códigos contados en el EDA
NO_APLICA_LABEL = "no_aplica"
MISSING_LABEL = "faltante"
NA85_SUFFIX = "__na85"

# Columnas de dominio numérico amplio donde 77–99 podrían ser valores legítimos.
NO_SENTINEL_MAP = [
    "enc_rpc", "enc_region", "IH_residencia_habitual", "IH_cantidad_hogar",
    "IH_numero_grupos", "hh_n_personas", "hh_n_menores15",
]

# --------------------------------------------------------------------------
# Auditoría de fuga (§2.2): reglas por NOMBRE, nunca por correlación con y
# --------------------------------------------------------------------------
LEAKAGE_EXACT = {
    "T": [TARGET],
    "A1": list(DMCS_COMPONENTS),
    "A2": ["VH_DC", "VP_DC", "VH_DV", "VP_DV", "VH_ODIO", "VH_CIBER", "VH_VAN",
           "VH_ROBOS", "VH_EMERG", "VH_ECON", "RVH_DC", "VH_ROBOS_NV", "VH_IR", "VP_ACO"],
    "A3": ["VANDVHC", "VANDVIV", "FRB", "EST", "SOB", "EXT", "AMEN", "HACK", "VIRUS",
           "BULLY", "SUPLANT"],
    "F": ["Unnamed: 0", "rph_ID", "idhogar", "enc_idr", "enc_comuna", "rph_numeroLinea",
          "rph_numHogar", "Kish", "Hogar_Kish"],
    "G": ["VarStrat", "Conglomerado"],   # + prefijo Fact_ (ver LEAKAGE_PREFIXES)
}
# Familias de delito cuyo módulo de detalle es post-evento (categorías D y E).
CRIME_FAMILIES_D = list(DMCS_COMPONENTS)
CRIME_FAMILIES_E = ["FRB", "EST", "AMEN", "EXT", "SOB", "HACK", "VIRUS", "BULLY",
                    "SUPLANT", "VANDVHC", "VANDVIV", "ACOSO"]
LEAKAGE_PREFIXES = {
    "B": ["SCREEN_"],
    "C": ["DEN_", "COSC_"],
    "D": [f + "_" for f in CRIME_FAMILIES_D],
    "E": [f + "_" for f in CRIME_FAMILIES_E],
    "G": ["Fact_"],
}
# Filtros de screening fuera del prefijo SCREEN_ (categoría B).
LEAKAGE_EXTRA_B = ["FILTRO_SOBORNO", "FILTRO_SOB"]
# Lista blanca: preguntas SCREEN_ sobre tenencia/uso de vehículo (pre-evento, perfil del hogar).
SCREEN_WHITELIST_EXACT = ["SCREEN_PROP_VEHICULO"]
SCREEN_WHITELIST_PREFIXES = ["SCREEN_P_VEHI_DETA__", "SCREEN_USO_VEHICULO__"]
EXPECTED_LEAKAGE_COUNTS = {"T": 1, "A1": 7, "A2": 14, "A3": 11, "B": 48, "C": 41,
                           "D": 499, "E": 535, "F": 9, "G": 8}

# Binarizaciones INE de otra columna presente (§2.3): derivada -> columnas origen.
REDUNDANT_DERIVED = {
    "PAD": ["P_AUMENTO_PAIS"],
    "PADC": ["P_AUMENTO_COM"],
    "PADB": ["P_AUMENTO_BARRIO"],
    "PED": ["P_EXPOS_DELITO"],
    "PRESENCIA_TRAFICO_SCS": ["PRESENCIA_TRAFICO"],
    "PRESENCIA_ARMAS_SCS": ["PRESENCIA_ARMAS"],
    "rph_ranget": ["rph_edad"],
    "rph_ocupados": ["rph_situacion_laboral_a", "rph_situacion_laboral_b"],
}

# Columnas auxiliares que se leen del CSV pero no son predictores.
AUX_COLUMNS = ["idhogar", "Kish", "rph_edad", "Fact_Hog_Com"]
WEIGHT_COLUMN = "Fact_Hog_Com"

# Medidas de seguridad adoptadas en el periodo: riesgo de causalidad inversa (§2.4, T17).
SENSITIVITY_PREFIXES = ["ADOPTADAS_", "VECINOS_ADOPTADAS_"]

# --------------------------------------------------------------------------
# Visualización: un color fijo por modelo en todas las figuras (paleta apta CVD)
# --------------------------------------------------------------------------
MODEL_COLORS = {
    "logreg": "#2a78d6",
    "tree": "#eb6834",
    "rf": "#1baf7a",
    "hgb": "#eda100",
    "linsvm": "#e87ba4",
    "dummy_stratified": "#8a8984",
    "dummy_majority": "#52514e",
}
MODEL_LABELS = {
    "logreg": "Regresión logística",
    "tree": "Árbol de decisión",
    "rf": "Random Forest",
    "hgb": "Gradient Boosting (HGB)",
    "linsvm": "SVM lineal",
    "dummy_stratified": "Dummy estratificado",
    "dummy_majority": "Dummy mayoritario",
}
COLOR_PRIMARY = "#2a78d6"     # serie única (azul)
COLOR_SECONDARY = "#eb6834"   # segunda serie (naranja)
COLOR_NEUTRAL = "#8a8984"     # referencias y líneas base
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"
SURFACE = "#fcfcfb"

# Nombres oficiales de las regiones según el código territorial (CUT) del INE.
# Se verifica en ejecución que el prefijo de enc_rpc coincide con enc_region.
REGION_NAMES = {
    1: "Tarapacá", 2: "Antofagasta", 3: "Atacama", 4: "Coquimbo", 5: "Valparaíso",
    6: "O'Higgins", 7: "Maule", 8: "Biobío", 9: "La Araucanía", 10: "Los Lagos",
    11: "Aysén", 12: "Magallanes", 13: "Metropolitana", 14: "Los Ríos",
    15: "Arica y Parinacota", 16: "Ñuble",
}
