"""Validación cruzada, umbral óptimo OOF, curvas, tuning y evaluación en test (T11–T17).

Invariante anti-fuga: toda función recibe el Pipeline COMPLETO (preprocesador +
clasificador) y lo clona antes de ajustar, de modo que el preprocesador se
reajusta en cada fold solo con los datos de entrenamiento de ese fold.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, ParameterGrid, ParameterSampler,
                                     StratifiedKFold, learning_curve)

from .config import (LEARNING_CURVE_FOLDS, LEARNING_CURVE_SIZES, N_JOBS, N_JOBS_PREDICT, N_SPLITS,
                     PERMUTATION_REPEATS, SEED, THRESHOLD_GRID, TUNING_FOLDS, TUNING_N_ITER,
                     TUNING_N_ITER_FAST)

METRIC_KEYS = ["accuracy", "precision", "recall", "f1_macro", "f1_pos", "roc_auc", "pr_auc",
               "precision_macro", "recall_macro", "balanced_accuracy"]

# Espacios de búsqueda del ADR-07 (prefijo clf__ porque se busca sobre el Pipeline completo).
TUNING_SPACES = {
    "logreg": ("GridSearchCV", {"clf__C": np.logspace(-3, 1, 9).tolist()}),
    "linsvm": ("GridSearchCV", {"clf__estimator__C": [0.01, 0.03, 0.1, 0.3]}),
    "tree": ("RandomizedSearchCV", {"clf__max_depth": list(range(4, 15)),
                                    "clf__min_samples_leaf": [20, 50, 100, 200],
                                    "clf__criterion": ["gini", "entropy"]}),
    "rf": ("RandomizedSearchCV", {"clf__n_estimators": [150, 200], "clf__max_depth": [12, 20, None],
                                  "clf__min_samples_leaf": [1, 5, 20],
                                  "clf__max_features": ["sqrt", 0.2]}),
    "hgb": ("RandomizedSearchCV", {"clf__learning_rate": [0.03, 0.05, 0.1],
                                   "clf__max_leaf_nodes": [15, 31, 63],
                                   "clf__min_samples_leaf": [20, 50, 100],
                                   "clf__l2_regularization": [0.0, 1.0, 5.0]}),
}


def log_progress(label, t0):
    """Imprime el tiempo acumulado desde t0 (seguimiento en tiempo real del notebook)."""
    elapsed = time.perf_counter() - t0
    print(f"[{int(elapsed // 60):02d}:{int(elapsed % 60):02d} acumulado] {label}", flush=True)


def cv_splitter(n_splits=N_SPLITS, seed=SEED):
    """StratifiedKFold con barajado y semilla fija (mismas particiones para todos los modelos)."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def set_inner_jobs(pipe, n_jobs):
    """Evita el paralelismo anidado: cuando el bucle externo (CV, búsqueda, learning_curve,
    permutación) ya reparte trabajo en N_JOBS procesos, el Random Forest usa n_jobs=1; solo el
    ajuste final sobre todo train usa n_jobs=-1. LogisticRegression ya no admite n_jobs
    (sklearn >= 1.8) y los hilos OpenMP de HGB los acota joblib dentro de cada proceso."""
    if isinstance(pipe.named_steps["clf"], RandomForestClassifier):
        pipe.set_params(clf__n_jobs=n_jobs)
    return pipe


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------
def metric_block(y_true, proba, threshold=0.5):
    """Bloque de métricas del §5.1. Precision/recall/f1_pos se refieren a la clase y=1."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    has_both = np.unique(y_true).size == 2
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "f1_pos": float(f1_score(y_true, pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if has_both else 0.5,
        "pr_auc": float(average_precision_score(y_true, proba)) if has_both else float(y_true.mean()),
        "precision_macro": float(precision_score(y_true, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
    }


def confusion_counts(y_true, proba, threshold):
    """Matriz de confusión como {tn, fp, fn, tp} (clase positiva = 1)."""
    tn, fp, fn, tp = confusion_matrix(np.asarray(y_true), (np.asarray(proba) >= threshold).astype(int),
                                      labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def summarize_folds(folds):
    """Media y desviación estándar (muestral) de cada métrica a través de los folds."""
    frame = pd.DataFrame(folds)[METRIC_KEYS]
    return ({k: float(v) for k, v in frame.mean().items()},
            {k: float(v) for k, v in frame.std(ddof=1).items()})


# --------------------------------------------------------------------------
# Validación cruzada con predicciones out-of-fold (T11 + T13 en una sola pasada)
# --------------------------------------------------------------------------
def _fit_fold(pipe, X, y, train_idx, val_idx):
    """Ajusta un clon del Pipeline en el fold de entrenamiento y predice el de validación."""
    model = set_inner_jobs(clone(pipe), 1)
    t0 = time.perf_counter()
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    fit_time = time.perf_counter() - t0
    proba = model.predict_proba(X.iloc[val_idx])[:, 1]
    return val_idx, proba, fit_time


def run_cv(pipe, X, y, cv=None, n_jobs=N_JOBS):
    """CV estratificada 5-fold: métricas por fold a umbral 0,5 + probabilidades OOF.

    Las probabilidades OOF de cada fila provienen de un modelo que NO la vio al
    entrenar; se reutilizan para elegir el umbral (T13) sin tocar el test.
    """
    cv = cv or cv_splitter()
    splits = list(cv.split(X, y))
    results = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(pipe, X, y, tr, va) for tr, va in splits)
    oof = np.full(len(y), np.nan)
    folds, fit_times, fold_index = [], [], np.zeros(len(y), dtype=int)
    for k, (val_idx, proba, fit_time) in enumerate(results):
        oof[val_idx] = proba
        fold_index[val_idx] = k
        folds.append(metric_block(y.iloc[val_idx], proba, 0.5))
        fit_times.append(fit_time)
    mean, std = summarize_folds(folds)
    return {"folds": folds, "mean": mean, "std": std, "fit_time_mean_s": float(np.mean(fit_times)),
            "oof": oof, "fold_index": fold_index}


def threshold_search(y, oof, grid=THRESHOLD_GRID):
    """Elige t* = argmax F1-macro sobre las probabilidades OOF de train.

    Devuelve t*, F1-macro OOF en t* y en 0,5, y la curva completa (para F10).
    En caso de empate se toma el umbral más cercano a 0,5.
    """
    start, stop, step = grid
    thresholds = np.round(np.arange(start, stop + step / 2, step), 2)
    y = np.asarray(y)
    scores = np.array([f1_score(y, (oof >= t).astype(int), average="macro", zero_division=0)
                       for t in thresholds])
    best = np.flatnonzero(scores == scores.max())
    t_star = float(thresholds[best[np.argmin(np.abs(thresholds[best] - 0.5))]])
    f1_05 = float(f1_score(y, (oof >= 0.5).astype(int), average="macro", zero_division=0))
    return {"t_star": t_star, "oof_f1_macro_at_t_star": float(scores.max()),
            "oof_f1_macro_at_0_5": f1_05, "curve_thresholds": thresholds.tolist(),
            "curve_f1_macro": scores.tolist()}


def fold_f1_at_threshold(y, oof, fold_index, threshold):
    """F1-macro por fold de las predicciones OOF a un umbral dado (criterio secundario ADR-09)."""
    y = np.asarray(y)
    return [float(f1_score(y[fold_index == k], (oof[fold_index == k] >= threshold).astype(int),
                           average="macro", zero_division=0)) for k in np.unique(fold_index)]


# --------------------------------------------------------------------------
# Curvas de aprendizaje (T12)
# --------------------------------------------------------------------------
def run_learning_curve(pipe, X, y, sizes=LEARNING_CURVE_SIZES, folds=LEARNING_CURVE_FOLDS,
                       seed=SEED, n_jobs=N_JOBS):
    """F1-macro en train y validación vs. tamaño de entrenamiento (umbral 0,5)."""
    sizes_abs, train_scores, val_scores = learning_curve(
        set_inner_jobs(clone(pipe), 1), X, y, train_sizes=list(sizes),
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed),
        scoring="f1_macro", n_jobs=n_jobs, shuffle=True, random_state=seed)
    return {"train_sizes": [int(s) for s in sizes_abs],
            "train_f1_macro_mean": train_scores.mean(axis=1).tolist(),
            "train_f1_macro_std": train_scores.std(axis=1).tolist(),
            "val_f1_macro_mean": val_scores.mean(axis=1).tolist(),
            "val_f1_macro_std": val_scores.std(axis=1).tolist()}


def hgb_training_curve(fitted_pipe):
    """Log-loss por iteración (train y validación interna) de un HGB ya ajustado.

    Con scoring="loss", scikit-learn guarda la pérdida con signo negativo
    (convención "más alto es mejor"); aquí se devuelve la pérdida positiva.
    """
    clf = fitted_pipe.named_steps["clf"]
    return {"n_iter": int(clf.n_iter_), "train_loss": (-np.asarray(clf.train_score_)).tolist(),
            "val_loss": (-np.asarray(clf.validation_score_)).tolist()}


# --------------------------------------------------------------------------
# Tuning (T14)
# --------------------------------------------------------------------------
def tune_model(model_id, pipe, X, y, fast_mode=False, seed=SEED, n_jobs=N_JOBS):
    """Búsqueda de hiperparámetros con CV interna de 3 folds sobre train (scoring ROC-AUC).

    - GridSearchCV (LR, SVM): todas las combinaciones del espacio.
    - RandomizedSearchCV (árbol, RF, HGB): n_iter combinaciones muestreadas con
      ParameterSampler(random_state=SEED), es decir, el mismo muestreo de RandomizedSearchCV.
    La configuración base del ADR-07 se evalúa como un candidato más, con las MISMAS
    particiones y en el mismo lote paralelo: la comparación base vs. tuneado es justa y no
    se repiten ajustes. Ningún objeto de búsqueda recibe datos de test.
    """
    method, space = TUNING_SPACES[model_id]
    cv = StratifiedKFold(n_splits=TUNING_FOLDS, shuffle=True, random_state=seed)
    base = set_inner_jobs(clone(pipe), 1)
    base_params = {k: v for k, v in base.get_params().items() if k in space}
    if method == "GridSearchCV":
        candidates = list(ParameterGrid(space))
    else:
        n_iter = (TUNING_N_ITER_FAST if fast_mode else TUNING_N_ITER)[model_id]
        candidates = list(ParameterSampler(space, n_iter=n_iter, random_state=seed))
    n_candidates = len(candidates)
    if base_params not in candidates:
        candidates.append(base_params)
    base_index = candidates.index(base_params)
    t0 = time.perf_counter()
    search = GridSearchCV(base, [{k: [v] for k, v in c.items()} for c in candidates], cv=cv,
                          scoring="roc_auc", n_jobs=n_jobs, refit=False)
    search.fit(X, y)
    elapsed = time.perf_counter() - t0
    scores = search.cv_results_["mean_test_score"]
    best = int(np.argmax(scores))
    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in candidates[best].items()}
    baseline = float(scores[base_index])
    return {"method": method, "n_candidates": n_candidates, "cv_folds": TUNING_FOLDS,
            "scoring": "roc_auc", "best_params": best_params, "best_cv_score": float(scores[best]),
            "baseline_cv_score": baseline, "search_time_s": float(elapsed),
            "improved": bool(scores[best] > baseline)}


# --------------------------------------------------------------------------
# Evaluación final en test (T15) — se llama UNA sola vez por modelo
# --------------------------------------------------------------------------
def fit_final(pipe, X_train, y_train):
    """Reajusta el Pipeline final sobre todo train (RF con todos los núcleos)."""
    model = set_inner_jobs(clone(pipe), -1)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    return model, time.perf_counter() - t0


def evaluate_test(fitted, X_test, y_test, t_star):
    """Métricas y matrices de confusión en test a umbral 0,5 y a t* (fijado en train)."""
    t0 = time.perf_counter()
    proba = fitted.predict_proba(X_test)[:, 1]
    predict_time = time.perf_counter() - t0
    out = {"at_0_5": metric_block(y_test, proba, 0.5), "at_t_star": metric_block(y_test, proba, t_star),
           "confusion_at_0_5": confusion_counts(y_test, proba, 0.5),
           "confusion_at_t_star": confusion_counts(y_test, proba, t_star),
           "predict_time_s": float(predict_time)}
    n_pos = int(np.sum(y_test))
    for key in ("confusion_at_0_5", "confusion_at_t_star"):
        c = out[key]
        assert c["tn"] + c["fp"] + c["fn"] + c["tp"] == len(y_test) and c["fn"] + c["tp"] == n_pos
    return out, proba


def curve_tables(y_test, proba):
    """Curvas ROC y Precision-Recall como DataFrames (se exportan a CSV para el informe)."""
    fpr, tpr, thr = roc_curve(y_test, proba)
    prec, rec, thr_pr = precision_recall_curve(y_test, proba)
    roc = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
    pr = pd.DataFrame({"precision": prec, "recall": rec, "threshold": np.append(thr_pr, np.nan)})
    return roc, pr


def rank_models(scores, tie_breaker=None):
    """Ordena model_id de mayor a menor puntaje (desempate opcional por un segundo criterio)."""
    tie_breaker = tie_breaker or {}
    return sorted(scores, key=lambda m: (scores[m], tie_breaker.get(m, 0.0)), reverse=True)


# --------------------------------------------------------------------------
# Interpretabilidad (T17)
# --------------------------------------------------------------------------
def permutation_importance_table(fitted, X_test, y_test, repeats=PERMUTATION_REPEATS, seed=SEED,
                                 n_jobs=N_JOBS_PREDICT):
    """Importancia por permutación (caída de ROC-AUC) a nivel de COLUMNA ORIGINAL.

    Se permuta cada columna del DataFrame de entrada al Pipeline, de modo que
    una variable nominal cuenta como un todo y no como sus dummies.
    """
    set_inner_jobs(fitted, 1)  # la permutación ya es paralela: sin paralelismo anidado
    result = permutation_importance(fitted, X_test, y_test, scoring="roc_auc", n_repeats=repeats,
                                    random_state=seed, n_jobs=n_jobs)
    table = pd.DataFrame({"feature": X_test.columns, "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def logreg_coefficients(fitted, top=15):
    """Top ± coeficientes de la regresión logística sobre las variables codificadas."""
    names = fitted.named_steps["prep"].get_feature_names_out()
    coef = fitted.named_steps["clf"].coef_.ravel()
    table = pd.DataFrame({"feature": names, "coef": coef})
    pos = table.nlargest(top, "coef")
    neg = table.nsmallest(top, "coef")
    return pd.concat([pos, neg]).sort_values("coef", ascending=False).reset_index(drop=True)
