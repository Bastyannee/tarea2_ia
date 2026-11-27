"""Partición estratificada y fábrica del preprocesador (T08–T09, §3.5, ADR-05)."""
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from .config import (MISSING_DROP_THRESHOLD, MISSING_LABEL, SEED, STRATIFY_TOLERANCE,
                     TEST_SIZE)


def stratified_split(X, y, test_size=TEST_SIZE, seed=SEED):
    """Partición 80/20 estratificada por y con semilla fija.

    Se ejecuta antes del EDA de asociaciones para que el test no influya en
    ninguna decisión. Afirma que la prevalencia de train y test difiere a lo
    sumo STRATIFY_TOLERANCE (0,2 pp). Cada fila es una vivienda distinta, por
    lo que no hay integrantes del mismo hogar a ambos lados del corte.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    gap = abs(float(y_train.mean()) - float(y_test.mean()))
    if gap > STRATIFY_TOLERANCE:
        raise AssertionError(f"Prevalencia train/test difiere {gap:.4f} > {STRATIFY_TOLERANCE}.")
    return X_train, X_test, y_train, y_test


def drop_high_missing(X_train, threshold=MISSING_DROP_THRESHOLD):
    """Columnas con fracción de nulos > threshold, calculada SOLO en train.

    La decisión se aprende de train y se aplica igual a train y test, para que
    el test no influya en la selección de variables.
    """
    share = X_train.isna().mean()
    return share[share > threshold].index.tolist()


def drop_constant(X_train):
    """Columnas sin variación en train (regla defensiva; no se espera ninguna)."""
    return [c for c in X_train.columns if X_train[c].nunique(dropna=False) <= 1]


def restrict_types(column_types, columns):
    """Filtra el diccionario de tipos a las columnas que siguen presentes."""
    keep = set(columns)
    return {t: [c for c in cols if c in keep] for t, cols in column_types.items()}


def make_target_encoder(seed=SEED):
    """TargetEncoder reproducible y compatible con scikit-learn 1.4 a 1.9+.

    Desde 1.9 la aleatoriedad del cross-fitting interno se fija pasando un
    generador de CV; en versiones anteriores, con shuffle/random_state.
    """
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):
        return TargetEncoder(target_type="binary",
                             cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
    return TargetEncoder(target_type="binary", shuffle=True, random_state=seed)


def build_preprocessor(column_types, seed=SEED):
    """ColumnTransformer único para los 5 modelos (§3.5).

    - num/ord: mediana + indicador de nulo -> escalado estándar.
    - bin: 0 + indicador de nulo (el nulo es estructural: "no se preguntó").
    - nom: "faltante" -> one-hot (categorías con < 30 casos se agrupan como infrecuentes).
    - rpc: TargetEncoder con cross-fitting interno (ADR-03).
    Todo se ajusta dentro del Pipeline, por lo que en CV se reajusta en cada
    fold de entrenamiento y nunca ve datos de validación ni de test.
    """
    numeric = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                        ("esc", StandardScaler())])
    ordinal = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                        ("esc", StandardScaler())])
    binary = SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)
    nominal = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=MISSING_LABEL)),
                        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                              sparse_output=False))])
    commune = make_target_encoder(seed)
    blocks = [("num", numeric, column_types["num"]), ("ord", ordinal, column_types["ord"]),
              ("bin", binary, column_types["bin"]), ("nom", nominal, column_types["nom"]),
              ("rpc", commune, column_types["rpc"])]
    return ColumnTransformer([b for b in blocks if b[2]], remainder="drop",
                             verbose_feature_names_out=True)
