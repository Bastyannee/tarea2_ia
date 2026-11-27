"""Serialización y validación de results/metrics.json y tablas CSV (T18, §5.1 y §5.3).

metrics.json es el contrato con el informe: ninguna cifra del informe se
transcribe a mano, todas se leen de este archivo o de results/tables/.
"""
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np

from .config import DPI, METRICS_PATH

_METRIC_PROPS = {k: {"type": "number", "minimum": 0, "maximum": 1} for k in
                 ["accuracy", "precision", "recall", "f1_macro", "f1_pos", "roc_auc", "pr_auc",
                  "precision_macro", "recall_macro", "balanced_accuracy"]}

# Esquema JSON (draft 2020-12) del §5.1 de ARCHITECTURE.md.
METRICS_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ENUSC2025_VH_DMCS_metrics",
    "type": "object",
    "required": ["meta", "dataset", "leakage_audit", "split", "cv", "threshold", "test", "tuning",
                 "best_model", "feature_importance", "figures"],
    "additionalProperties": False,
    "$defs": {
        "metric_block": {"type": "object",
                         "required": ["accuracy", "precision", "recall", "f1_macro", "roc_auc", "pr_auc"],
                         "properties": _METRIC_PROPS},
        "confusion": {"type": "object", "required": ["tn", "fp", "fn", "tp"],
                      "properties": {k: {"type": "integer"} for k in ["tn", "fp", "fn", "tp"]}},
    },
    "properties": {
        "meta": {"type": "object", "required": ["generated_at", "seed", "fast_mode", "python_version",
                                                "library_versions", "runtime_seconds_total"]},
        "dataset": {"type": "object", "required": [
            "n_rows_raw", "n_cols_raw", "n_rows_kish", "target_counts", "positive_rate",
            "positive_rate_weighted", "n_features_candidate", "n_features_final", "n_features_encoded",
            "dropped_redundant", "dropped_high_missing", "special_codes_counts"]},
        "leakage_audit": {"type": "object", "required": [
            "excluded_by_category", "n_excluded_total", "max_univariate_auc",
            "max_univariate_auc_feature", "auc_alarm_threshold"]},
        "split": {"type": "object", "required": ["test_size", "n_train", "n_test", "positive_rate_train",
                                                 "positive_rate_test", "cv_scheme"]},
        "cv": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["params", "folds", "mean", "std", "fit_time_mean_s"],
            "properties": {"folds": {"type": "array", "items": {"$ref": "#/$defs/metric_block"}},
                           "mean": {"$ref": "#/$defs/metric_block"},
                           "std": {"type": "object"}}}},
        "threshold": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["t_star", "oof_f1_macro_at_t_star", "oof_f1_macro_at_0_5"]}},
        "test": {"type": "object", "additionalProperties": {
            "type": "object",
            "required": ["at_0_5", "at_t_star", "confusion_at_0_5", "confusion_at_t_star", "predict_time_s"],
            "properties": {"at_0_5": {"$ref": "#/$defs/metric_block"},
                           "at_t_star": {"$ref": "#/$defs/metric_block"},
                           "confusion_at_0_5": {"$ref": "#/$defs/confusion"},
                           "confusion_at_t_star": {"$ref": "#/$defs/confusion"}}}},
        "tuning": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["method", "n_candidates", "cv_folds", "scoring", "best_params",
                                           "best_cv_score", "baseline_cv_score", "search_time_s"],
            "properties": {"method": {"enum": ["GridSearchCV", "RandomizedSearchCV"]}}}},
        "best_model": {"type": "object", "required": [
            "model_id", "selection_criterion", "cv_roc_auc_mean", "cv_f1_macro_mean_at_t_star",
            "ranking_cv", "ranking_test"]},
        "feature_importance": {"type": "object", "required": ["model_id", "method", "items"],
                               "properties": {"items": {"type": "array", "items": {
                                   "type": "object",
                                   "required": ["feature", "importance_mean", "importance_std"]}}}},
        "figures": {"type": "array", "items": {"type": "object", "required": ["id", "path", "caption"]}},
    },
}


def to_jsonable(obj):
    """Convierte tipos de numpy/pandas a tipos nativos de JSON (recursivo)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def library_versions():
    """Versiones de las librerías usadas (trazabilidad de la ejecución)."""
    import matplotlib
    import pandas
    import scipy
    import sklearn
    return {"numpy": np.__version__, "pandas": pandas.__version__, "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}


def build_meta(seed, fast_mode, runtime_seconds):
    """Bloque meta: fecha, semilla, modo, versiones y hardware."""
    ram_gb = None
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):  # Windows u otros sistemas sin sysconf
        pass
    hardware = {"cpu_count": os.cpu_count() or 1}
    if ram_gb is not None:
        hardware["ram_gb"] = float(ram_gb)
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed,
            "fast_mode": bool(fast_mode), "python_version": sys.version.split()[0],
            "platform": platform.platform(), "library_versions": library_versions(),
            "hardware": hardware, "runtime_seconds_total": float(runtime_seconds)}


def _manual_validate(doc, schema):
    """Validación mínima sin jsonschema: claves requeridas, rangos [0,1] y ausencia de NaN."""
    missing = [k for k in schema["required"] if k not in doc]
    extra = [k for k in doc if k not in schema["properties"]]
    if missing or extra:
        raise ValueError(f"metrics.json: faltan {missing}, sobran {extra}")
    for key, sub in schema["properties"].items():
        for req in sub.get("required", []):
            if req not in doc[key]:
                raise ValueError(f"metrics.json: falta {key}.{req}")

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                if k in _METRIC_PROPS and isinstance(v, (int, float)) and not path.endswith("std"):
                    if not 0 <= v <= 1:
                        raise ValueError(f"{path}.{k} = {v} fuera de [0, 1]")
                walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif isinstance(node, float) and not math.isfinite(node):
            raise ValueError(f"{path} no es finito")
    walk(doc, "$")


def validate_metrics(doc, schema=METRICS_SCHEMA):
    """Valida contra el esquema (jsonschema si está instalado; si no, validación manual)."""
    _manual_validate(doc, schema)
    try:
        import jsonschema
    except ImportError:
        return "manual"
    jsonschema.validate(doc, schema)
    return "jsonschema"


def assert_figures(figures):
    """Cada figura registrada existe y es un PNG guardado a 300 DPI."""
    for fig in figures:
        path = fig["path"]
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with open(path, "rb") as fh:
            data = fh.read()
        idx = data.find(b"pHYs")
        if idx < 0:
            raise ValueError(f"{path}: sin metadato de resolución")
        ppm = int.from_bytes(data[idx + 4:idx + 8], "big")
        if round(ppm * 0.0254) != DPI:
            raise ValueError(f"{path}: {ppm * 0.0254:.1f} DPI (se esperaban {DPI})")


def write_metrics(doc, path=METRICS_PATH):
    """Escribe metrics.json en UTF-8, indentado y sin NaN/Infinity (allow_nan=False)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False, allow_nan=False)
    return path


LEAKAGE_RULES = {
    "T": "Variable objetivo VH_DMCS",
    "A1": "Los 7 DMCS individuales (su OR reconstruye el objetivo al 100 %)",
    "A2": "Indicadores agregados de victimización (super/subconjuntos del objetivo)",
    "A3": "Indicadores de otros delitos no DMCS (resultado contemporáneo)",
    "B": "Preguntas filtro (screening) de victimización, excepto tenencia/uso de vehículo",
    "C": "Derivados de denuncia y cifra oscura (DEN_, COSC_)",
    "D": "Módulo de detalle post-evento de los 7 DMCS",
    "E": "Módulo de detalle post-evento de otros delitos",
    "F": "Identificadores e índices",
    "G": "Diseño muestral y factores de expansión",
}


def _simple_params(estimator):
    """Hiperparámetros serializables del clasificador (anidados para CalibratedClassifierCV)."""
    out = {}
    for k, v in estimator.get_params(deep=True).items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
    return out


def build_metrics(state):
    """Ensambla el documento metrics.json a partir del estado de la ejecución (dict)."""
    s = state
    cv_block = {}
    for mid, res in s["cv_results"].items():
        entry = {"params": _simple_params(s["models_final"][mid].named_steps["clf"]),
                 "tuned": bool(s["tuned_flags"].get(mid, False)),
                 "folds": res["folds"], "mean": res["mean"], "std": res["std"],
                 "fit_time_mean_s": res["fit_time_mean_s"],
                 "f1_macro_folds_at_t_star": res.get("f1_macro_folds_at_t_star", [])}
        if mid in s["learning_curves"]:
            entry["learning_curve"] = s["learning_curves"][mid]
        if mid in s["cv_results_base"] and entry["tuned"]:
            entry["base_config"] = {"mean": s["cv_results_base"][mid]["mean"],
                                    "std": s["cv_results_base"][mid]["std"]}
        cv_block[mid] = entry
    threshold_block = {mid: {k: v for k, v in th.items()} for mid, th in s["thresholds"].items()}
    top_auc = s["auc_table"].head(20)
    doc = {
        "meta": build_meta(s["seed"], s["fast_mode"], s["runtime_seconds_total"]),
        "dataset": {
            "n_rows_raw": s["raw_info"]["n_rows_raw"], "n_cols_raw": s["raw_info"]["n_cols_raw"],
            "n_rows_kish": s["raw_info"]["n_rows_kish"],
            "n_households_all_rows": s["raw_info"]["n_households_all"],
            "unit_note": ("La fila Kish es una por vivienda (enc_idr); 1.175 viviendas tienen más de un "
                          "hogar y solo uno aporta informante. hh_n_personas/hh_n_menores15 se agregan por "
                          "idhogar (hogar del informante)."),
            "load_seconds": s["raw_info"]["load_seconds"],
            "load_peak_ram_gb": s["raw_info"]["load_peak_ram_gb"],
            "target_counts": {str(k): v for k, v in s["target_counts"].items()},
            "positive_rate": s["positive_rate"], "positive_rate_weighted": s["positive_rate_weighted"],
            "target_reconstruction_match": s["reconstruction_match"],
            "n_features_candidate": s["n_features_candidate"],
            "n_features_engineered": 2,
            "n_na85_flags": s["n_na85_flags"],
            "n_features_final": s["n_features_final"],
            "n_features_encoded": s["n_features_encoded"],
            "column_types": s["column_types"],
            "dropped_redundant": s["dropped_redundant"],
            "dropped_high_missing": s["dropped_high_missing"],
            "dropped_constant": s["dropped_constant"],
            "special_codes_counts": s["special_codes_counts"],
        },
        "leakage_audit": {
            "excluded_by_category": {cat: {"n": len(cols), "rule": LEAKAGE_RULES.get(cat, ""),
                                           "columns": cols}
                                     for cat, cols in s["excluded_by_category"].items()},
            "n_excluded_total": sum(len(c) for c in s["excluded_by_category"].values()),
            "n_excluded_note": "Incluye la variable objetivo (categoría T): 1.172 columnas de fuga + objetivo.",
            "max_univariate_auc": float(s["auc_table"]["auc_max"].iloc[0]),
            "max_univariate_auc_feature": str(s["auc_table"]["feature"].iloc[0]),
            "auc_alarm_threshold": s["auc_alarm"],
            "auc_method": "Tasa de y por categoría (NaN como nivel) sobre train; cota superior univariada.",
            "top_univariate_auc": [{"feature": r.feature, "auc": float(r.auc),
                                    "auc_null_indicator": float(r.auc_null_indicator)}
                                   for r in top_auc.itertuples()],
        },
        "split": {"test_size": s["test_size"], "n_train": s["n_train"], "n_test": s["n_test"],
                  "positive_rate_train": s["positive_rate_train"],
                  "positive_rate_test": s["positive_rate_test"], "cv_scheme": s["cv_scheme"]},
        "cv": cv_block,
        "threshold": threshold_block,
        "test": s["test_results"],
        "tuning": s["tuning"],
        "best_model": s["best_model"],
        "feature_importance": s["feature_importance"],
        "figures": sorted(s["figures"], key=lambda f: f["id"]),
    }
    return to_jsonable(doc)


# --------------------------------------------------------------------------
# Tablas derivadas para el informe (§5.3)
# --------------------------------------------------------------------------
def export_tables(state, table_dir):
    """Escribe los CSV de results/tables/ (UTF-8, punto decimal). Devuelve las rutas."""
    import pandas as pd
    table_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(frame, name):
        path = table_dir / name
        frame.to_csv(path, index=False, encoding="utf-8")
        paths.append(path.as_posix())

    rows = []
    for mid, res in state["cv_results"].items():
        row = {"model_id": mid}
        for k, v in res["mean"].items():
            row[f"{k}_mean"] = v
            row[f"{k}_std"] = res["std"][k]
        row["fit_time_mean_s"] = res["fit_time_mean_s"]
        rows.append(row)
    save(pd.DataFrame(rows), "cv_summary.csv")
    for key, name in [("at_0_5", "test_metrics_t05.csv"), ("at_t_star", "test_metrics_tstar.csv")]:
        frame = pd.DataFrame([{"model_id": mid, **res[key],
                               **{f"cm_{k}": v for k, v in res["confusion_" + key].items()},
                               "t_star": state["thresholds"][mid]["t_star"]}
                              for mid, res in state["test_results"].items()])
        save(frame, name)
    save(pd.DataFrame([{"model_id": mid, "method": t["method"], "n_candidates": t["n_candidates"],
                        "baseline_cv_score": t["baseline_cv_score"], "best_cv_score": t["best_cv_score"],
                        "improved": t["improved"], "search_time_s": t["search_time_s"],
                        "best_params": json.dumps(t["best_params"], ensure_ascii=False)}
                       for mid, t in state["tuning"].items()]), "tuning_summary.csv")
    save(pd.DataFrame([{"categoria": cat, "n": len(cols), "regla": LEAKAGE_RULES.get(cat, "")}
                       for cat, cols in state["excluded_by_category"].items()]), "leakage_summary.csv")
    save(pd.DataFrame([{"codigo": code, **v} for code, v in state["special_codes_counts"].items()]),
         "special_codes_summary.csv")
    for mid in state["roc_tables"]:
        save(state["roc_tables"][mid], f"roc_{mid}.csv")
        save(state["pr_tables"][mid], f"pr_{mid}.csv")
    return paths
