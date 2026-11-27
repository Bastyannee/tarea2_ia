"""Catálogo de los 5 modelos clásicos + baselines Dummy (T10, ADR-07).

Solo scikit-learn: ningún estimador de sklearn.neural_network (prohibido por
el enunciado) ni dependencias externas de boosting, para minimizar el riesgo
de que el notebook no se ejecute en otra máquina.
"""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .preprocessing import build_preprocessor

MODEL_IDS = ["logreg", "tree", "rf", "hgb", "linsvm"]
DUMMY_IDS = ["dummy_stratified", "dummy_majority"]
MODEL_FAMILIES = {"logreg": "lineal regularizado", "tree": "árbol único", "rf": "ensamble bagging",
                  "hgb": "ensamble boosting", "linsvm": "márgenes (SVM)"}


def base_estimators(fast_mode=False, seed=SEED):
    """Clasificadores con los hiperparámetros base del ADR-07.

    class_weight="balanced" repondera la pérdida según la frecuencia inversa
    de cada clase (desbalance ≈ 4,4 : 1) sin generar muestras sintéticas.
    """
    return {
        "logreg": LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                     class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced",
                                       random_state=seed),
        "rf": RandomForestClassifier(n_estimators=100 if fast_mode else 200, max_features="sqrt",
                                     min_samples_leaf=5, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed),
        # early_stopping usa un 10 % interno de validación: expone train_score_ y
        # validation_score_ (log-loss por iteración) para la curva de entrenamiento.
        "hgb": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
                                              l2_regularization=1.0, early_stopping=True,
                                              scoring="loss", validation_fraction=0.1,
                                              n_iter_no_change=30, class_weight="balanced",
                                              random_state=seed),
        # LinearSVC no entrega probabilidades: la calibración de Platt (sigmoide)
        # las aproxima, necesarias para ROC-AUC y para mover el umbral.
        "linsvm": CalibratedClassifierCV(LinearSVC(C=0.1, class_weight="balanced", dual="auto",
                                                   max_iter=2000, random_state=seed),
                                         method="sigmoid", cv=3),
        "dummy_stratified": DummyClassifier(strategy="stratified", random_state=seed),
        "dummy_majority": DummyClassifier(strategy="most_frequent"),
    }


def make_pipeline(estimator, column_types, seed=SEED):
    """Pipeline completo: preprocesador (ajustado solo con los datos de fit) + clasificador."""
    return Pipeline([("prep", build_preprocessor(column_types, seed)), ("clf", estimator)])


def get_models(column_types, fast_mode=False, seed=SEED):
    """Diccionario model_id -> Pipeline sin ajustar (5 modelos + 2 dummies)."""
    models = {mid: make_pipeline(est, column_types, seed)
              for mid, est in base_estimators(fast_mode, seed).items()}
    assert_catalog(models)
    return models


def assert_catalog(models):
    """Invariantes del catálogo: 5 familias, sin redes neuronales, todos con predict_proba."""
    assert [m for m in models if m in MODEL_IDS] == MODEL_IDS, "Se requieren exactamente 5 modelos."
    for mid, pipe in models.items():
        clf = pipe.named_steps["clf"]
        inner = [clf] + ([clf.estimator] if hasattr(clf, "estimator") and clf.estimator is not None else [])
        for est in inner:
            if "neural_network" in type(est).__module__:
                raise AssertionError(f"{mid}: redes neuronales prohibidas ({type(est).__module__}).")
        if not hasattr(pipe, "predict_proba"):
            raise AssertionError(f"{mid} no expone predict_proba.")
