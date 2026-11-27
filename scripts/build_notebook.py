"""Ensambla Notebook.ipynb incrustando el código de src/enusc (T19, ADR-01).

El notebook resultante es autocontenido: no importa `enusc` ni modifica
sys.path. El código de cada módulo se copia literalmente (sin las líneas de
import relativo entre módulos, innecesarias en un único espacio de nombres)
y el script verifica, función por función, que el código del notebook es
idéntico al de src/ (hash del AST).

Uso:
    python scripts/build_notebook.py                 # escribe Notebook.ipynb
    python scripts/build_notebook.py --export-py X   # además, todo el código en un .py (depuración)
"""
import argparse
import ast
import hashlib
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "enusc"
NOTEBOOK = ROOT / "Notebook.ipynb"
MODULE_ORDER = ["config", "features", "io", "leakage", "cleaning", "preprocessing", "models",
                "evaluation", "plots", "reporting"]
MODULE_TITLES = {
    "config": "Configuración central (constantes, rutas relativas, listas de fuga, códigos INE)",
    "features": "Tipado de columnas y agregados de hogar",
    "io": "Resolución de la ruta del CSV, carga y filtro Kish",
    "leakage": "Verificación del objetivo y auditoría de fuga",
    "cleaning": "Redundancias y códigos especiales INE",
    "preprocessing": "Partición estratificada y preprocesador (ColumnTransformer)",
    "models": "Catálogo de modelos",
    "evaluation": "Validación cruzada, umbral, tuning y evaluación",
    "plots": "Figuras (300 DPI, en español)",
    "reporting": "Serialización de metrics.json y tablas",
}


def strip_relative_imports(source):
    """Elimina los `from .x import ...` (pueden ocupar varias líneas)."""
    tree = ast.parse(source)
    drop = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            drop.update(range(node.lineno, node.end_lineno + 1))
    lines = source.splitlines()
    kept = [line for i, line in enumerate(lines, start=1) if i not in drop]
    text = "\n".join(kept)
    while "\n\n\n\n" in text:
        text = text.replace("\n\n\n\n", "\n\n\n")
    return text.strip() + "\n"


def function_hashes(source):
    """{nombre: sha256(ast.dump)} de cada función y clase de nivel superior."""
    out = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = hashlib.sha256(ast.dump(node).encode()).hexdigest()
    return out


def top_level_names(source):
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def md(text):
    return new_markdown_cell(text.strip())


def code(text):
    return new_code_cell(text.strip())


INTERPRETAR = "<!-- INTERPRETAR: redacción del autor a partir de la figura/tabla anterior -->"


def stage_cells():
    """Celdas narrativas y de ejecución, por etapa (secciones 2–15 del T19)."""
    c = []
    c.append(md("""
## 2. Carga de datos

Se ubica el CSV (variable de entorno `ENUSC_CSV` → `data/raw/enusc_2025.csv` → `enusc_2025.csv`
→ descarga desde el INE si `ALLOW_DOWNLOAD=True`). Se leen solo las columnas necesarias
(`usecols`): candidatas, objetivo, los 7 DMCS (para verificar el objetivo) y auxiliares.
Los agregados de hogar se calculan sobre **todas** las personas antes de filtrar al informante Kish.
"""))
    c.append(code("""
# Estado global de la ejecución: se acumula aquí todo lo que irá a metrics.json.
T0 = time.perf_counter()
setup_style()
FIGURES = []

data_path = resolve_data_path(allow_download=ALLOW_DOWNLOAD)
header = read_header(data_path)
keep, excluded_by_category = split_leakage(header)
df_kish, raw_info = load_enusc(data_path, keep)
print(f"Archivo: {data_path}")
print(f"Dimensiones brutas: {raw_info['n_rows_raw']:,} filas x {raw_info['n_cols_raw']:,} columnas "
      f"(leídas {raw_info['n_cols_read']})")
print(f"Filas Kish (una por vivienda): {raw_info['n_rows_kish']:,} | hogares en el archivo: "
      f"{raw_info['n_households_all']:,}")
print(f"Carga: {raw_info['load_seconds']:.1f} s, pico de memoria {raw_info['load_peak_ram_gb']:.2f} GB")
log_progress("carga", T0)
"""))
    c.append(md("""
## 3. Verificación del objetivo y auditoría de fuga (target leakage)

* `VH_DMCS` debe ser binaria {0, 1} sin nulos; la errata "10" del enunciado haría fallar la ejecución.
* El OR de los 7 DMCS (`RVI, RPS, RFV, HUR, AGR, RDV, RDDV`) debe reconstruir el objetivo al 100 %:
  son el objetivo desagregado y se excluyen.
* Las exclusiones se deciden **por nombre** (reglas del §2.2), nunca por correlación con `y`.
"""))
    c.append(code("""
target_counts = assert_target(df_kish)
reconstruction_match = assert_reconstruction(df_kish)
print("Conteos del objetivo:", target_counts, "| reconstrucción OR(DMCS) == VH_DMCS:",
      f"{reconstruction_match:.2%}")

leak_summary = pd.DataFrame([{"categoría": cat, "n columnas": len(cols), "regla": LEAKAGE_RULES[cat]}
                             for cat, cols in excluded_by_category.items()])
display(leak_summary)
print(f"Total excluido (incluye el objetivo): {leak_summary['n columnas'].sum():,} | "
      f"candidatas: {len(keep)}")

X_raw, y = build_xy(df_kish, keep + ["hh_n_personas", "hh_n_menores15"])
weights = df_kish[WEIGHT_COLUMN].to_numpy()
del df_kish  # libera memoria: desde aquí solo se usan X_raw, y y los pesos descriptivos
"""))
    c.append(md("""
## 4. Limpieza y códigos especiales INE

1. Se eliminan 8 binarizaciones INE redundantes (verificando que son función de su columna origen).
2. Se cuentan los códigos especiales **antes** de mapearlos.
3. Mapeo por tipo de variable: `88/96/99 → NaN`; `85` ("no aplica") → categoría `no_aplica` en nominales
   o bandera `__na85` en ordinales/binarias; `77` ("otro") se conserva. Es una transformación fila a fila
   sin parámetros aprendidos, por eso puede aplicarse antes del split.
"""))
    c.append(code("""
X_clean, dropped_redundant = drop_redundant(X_raw)
special_codes_table = special_codes_by_column(X_clean)
special_codes_counts = count_special_codes(X_clean)
types_pre = assign_types(X_clean.columns)
X_mapped = map_ine_codes(X_clean, types_pre)
column_types_all = assign_types(X_mapped.columns)
assert_codes_mapped(X_mapped, column_types_all)
n_na85_flags = sum(c.endswith(NA85_SUFFIX) for c in X_mapped.columns)

print("Redundantes eliminadas:", dropped_redundant)
display(pd.DataFrame(special_codes_counts).T.rename_axis("código"))
print("Columnas por tipo:", {t: len(v) for t, v in column_types_all.items()},
      f"| banderas __na85 creadas: {n_na85_flags}")
"""))
    c.append(md("""
## 5. Análisis exploratorio (descriptivo, conjunto Kish completo)

Las figuras univariadas (distribución del objetivo y faltantes) usan las 55.796 viviendas.
Las asociaciones con `y` (sección 6) se calculan **solo sobre train**, para que el test no influya en
ninguna decisión.
"""))
    c.append(code("""
eda_rates = plot_target_distribution(y, weights, FIGURES)
plot_missing_special_codes(special_codes_table, len(X_clean), FIGURES)
print(f"Prevalencia muestral: {eda_rates['positive_rate']:.4f} | "
      f"ponderada (Fact_Hog_Com): {eda_rates['positive_rate_weighted']:.4f}")
print(f"Accuracy de un clasificador que siempre predice 0: {1 - eda_rates['positive_rate']:.4f}")
"""))
    c.append(md(INTERPRETAR))
    c.append(md("""
## 6. Partición estratificada 80/20 y EDA de asociaciones (train)

* `train_test_split(test_size=0.20, stratify=y, random_state=42)`; se afirma que la prevalencia de
  train y test difiere ≤ 0,2 pp.
* Se eliminan las columnas con > 95 % de nulos **calculado en train**.
* Auditoría residual de fuga: AUC univariado de cada columna (y de su indicador de nulo) sobre train;
  cualquier valor > 0,80 detiene la ejecución.
"""))
    c.append(code("""
X_train, X_test, y_train, y_test = stratified_split(X_mapped, y)
dropped_high_missing = drop_high_missing(X_train)
dropped_constant = drop_constant(X_train.drop(columns=dropped_high_missing))
X_train = X_train.drop(columns=dropped_high_missing + dropped_constant)
X_test = X_test.drop(columns=dropped_high_missing + dropped_constant)
column_types = restrict_types(column_types_all, X_train.columns)
print(f"Train: {len(X_train):,} ({y_train.mean():.4f} positivos) | Test: {len(X_test):,} "
      f"({y_test.mean():.4f} positivos)")
print(f"Eliminadas por > {MISSING_DROP_THRESHOLD:.0%} de nulos en train ({len(dropped_high_missing)}):",
      dropped_high_missing)
print("Eliminadas por varianza nula:", dropped_constant)
print(f"Variables finales: {X_train.shape[1]} ->", {t: len(v) for t, v in column_types.items()})

auc_table = univariate_auc(X_train, y_train)
assert_no_residual_leakage(auc_table, AUC_ALARM)
print(f"AUC univariado máximo: {auc_table['auc_max'].iloc[0]:.3f} ({auc_table['feature'].iloc[0]}) "
      f"< alarma {AUC_ALARM}")
display(auc_table.head(10))
"""))
    c.append(code("""
rho_with_y = plot_correlation_matrix(numeric_view(X_train, column_types), y_train, FIGURES)
plot_target_association(auc_table, FIGURES)
plot_rate_by_region(X_train["enc_region"], y_train, FIGURES)
plot_rate_by_key_vars(X_train, y_train, FIGURES)
log_progress("EDA", T0)
"""))
    c.append(md(INTERPRETAR))
    c.append(md("""
## 7. Preprocesamiento (`ColumnTransformer` dentro de `Pipeline`)

Un único preprocesador para los cinco modelos: numéricas/ordinales (mediana + indicador de nulo +
escalado), binarias (0 + indicador de nulo), nominales (`faltante` + one-hot) y comuna (`TargetEncoder`).
Aquí solo se **verifica** el preprocesador; en el modelado siempre se ajusta dentro del `Pipeline`.
"""))
    c.append(code("""
prep_check = build_preprocessor(column_types).fit(X_train, y_train)
Z_train = prep_check.transform(X_train)
assert np.isfinite(Z_train).all(), "La salida del preprocesador contiene NaN o inf."
n_features_encoded = Z_train.shape[1]

# Prueba anti-fuga: transformar test no altera ningún parámetro aprendido en train.
learned_before = [prep_check.named_transformers_[b]["imp"].statistics_.copy() for b in ("num", "ord")]
_ = prep_check.transform(X_test)
learned_after = [prep_check.named_transformers_[b]["imp"].statistics_ for b in ("num", "ord")]
assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(learned_before, learned_after))
print(f"Columnas de entrada: {X_train.shape[1]} -> columnas codificadas: {n_features_encoded}")
del Z_train, prep_check
"""))
    c.append(md("""
## 8. Modelos

Cinco familias de ML tradicional (scikit-learn) más dos baselines `DummyClassifier`. Ninguna red
neuronal (se afirma en código). El desbalance (≈ 4,4 : 1) se trata con `class_weight="balanced"` y con
la optimización del umbral de decisión (sección 10).
"""))
    c.append(code("""
models = get_models(column_types, fast_mode=FAST_MODE)
display(pd.DataFrame([{"model_id": m, "familia": MODEL_FAMILIES.get(m, "baseline"),
                       "estimador": type(p.named_steps["clf"]).__name__} for m, p in models.items()]))
"""))
    c.append(md("""
## 9. Validación cruzada (5 folds) y curvas de entrenamiento

`StratifiedKFold(5, shuffle=True, random_state=42)` sobre train. Cada fold reajusta el `Pipeline`
completo; se guardan las métricas por fold (umbral 0,5) y las probabilidades *out-of-fold*.
"""))
    c.append(code("""
t_stage = time.perf_counter()
cv_results_base = {}
for mid, pipe in models.items():
    cv_results_base[mid] = run_cv(pipe, X_train, y_train)
    log_progress(f"CV 5 folds {mid}: ROC-AUC {cv_results_base[mid]['mean']['roc_auc']:.4f} "
                 f"({cv_results_base[mid]['fit_time_mean_s']:.1f} s/ajuste)", T0)
display(pd.DataFrame({mid: r["mean"] for mid, r in cv_results_base.items()}).T
        [["roc_auc", "pr_auc", "f1_macro", "recall", "precision", "accuracy"]].round(4))
for mid in MODEL_IDS:
    assert cv_results_base[mid]["mean"]["roc_auc"] > cv_results_base["dummy_stratified"]["mean"]["roc_auc"], \\
        f"{mid} no supera al dummy estratificado en ROC-AUC"
print(f"CV base: {time.perf_counter() - t_stage:.0f} s")
"""))
    c.append(code("""
t_stage = time.perf_counter()
learning_curves = {}
for mid in MODEL_IDS:
    learning_curves[mid] = run_learning_curve(models[mid], X_train, y_train)
    log_progress(f"curva de aprendizaje {mid}", T0)
plot_learning_curves(learning_curves, FIGURES)
print(f"Curvas de aprendizaje: {time.perf_counter() - t_stage:.0f} s")
"""))
    c.append(md(INTERPRETAR))
    c.append(md("""
## 10. Umbral de decisión óptimo (solo predicciones OOF de train)

Para cada modelo se barre `t ∈ [0,05; 0,95]` (paso 0,01) sobre sus probabilidades *out-of-fold* y se
elige `t* = argmax F1-macro`. El test no interviene. Los dummies conservan `t = 0,5`.
"""))
    c.append(code("""
def thresholds_for(cv_results):
    out = {}
    for mid, res in cv_results.items():
        if mid in DUMMY_IDS:  # sin señal: el umbral no tiene sentido, se fija en 0,5
            f1 = float(np.mean([f["f1_macro"] for f in res["folds"]]))
            out[mid] = {"t_star": 0.5, "oof_f1_macro_at_t_star": f1, "oof_f1_macro_at_0_5": f1}
        else:
            out[mid] = threshold_search(y_train, res["oof"])
        res["f1_macro_folds_at_t_star"] = fold_f1_at_threshold(y_train, res["oof"], res["fold_index"],
                                                               out[mid]["t_star"])
    return out

thresholds_base = thresholds_for(cv_results_base)
display(pd.DataFrame({m: {k: v for k, v in t.items() if not k.startswith("curve")}
                      for m, t in thresholds_base.items()}).T.round(4))
"""))
    c.append(md("""
## 11. Tuning de hiperparámetros (CV interna de 3 folds sobre train)

`GridSearchCV` para regresión logística y SVM; `RandomizedSearchCV` para árbol, RF y HGB, con un
número de candidatos acotado (ADR-08) para que el notebook completo termine en ≤ 25 min.
La configuración base se evalúa con las mismas particiones. Si el tuning no mejora la ROC-AUC, se
conserva la base. Para los modelos tuneados se repite la CV de 5 folds y la selección de `t*`.
"""))
    c.append(code("""
t_stage = time.perf_counter()
tuning, tuned_flags = {}, {}
models_final, cv_results = dict(models), dict(cv_results_base)
for mid in MODEL_IDS:
    tuning[mid] = tune_model(mid, models[mid], X_train, y_train, fast_mode=FAST_MODE)
    tuned_flags[mid] = tuning[mid]["improved"]
    if tuned_flags[mid]:
        models_final[mid] = clone(models[mid]).set_params(**tuning[mid]["best_params"])
        cv_results[mid] = run_cv(models_final[mid], X_train, y_train)
    log_progress(f"tuning {mid}", T0)
    print(f"{mid:7s} base {tuning[mid]['baseline_cv_score']:.4f} -> mejor {tuning[mid]['best_cv_score']:.4f} "
          f"({'se adopta' if tuned_flags[mid] else 'se conserva la base'}) {tuning[mid]['best_params']} "
          f"[{tuning[mid]['search_time_s']:.0f} s]")
thresholds = thresholds_for(cv_results)
print(f"Tuning: {time.perf_counter() - t_stage:.0f} s")
plot_tuning(tuning, MODEL_IDS, FIGURES)
plot_cv_boxplots(cv_results, MODEL_IDS, FIGURES)
plot_threshold_curves(thresholds, MODEL_IDS, FIGURES)
plot_fit_time(cv_results, MODEL_IDS, FIGURES)
"""))
    c.append(md("""
### Selección del mejor modelo (ADR-09, solo con CV)

Criterio primario: ROC-AUC media en CV de 5 folds; desempate: F1-macro en CV al umbral `t*`.
El modelo se elige **antes** de mirar el test; el test solo confirma.
"""))
    c.append(code("""
cv_auc = {m: cv_results[m]["mean"]["roc_auc"] for m in MODEL_IDS}
cv_f1_tstar = {m: float(np.mean(cv_results[m]["f1_macro_folds_at_t_star"])) for m in MODEL_IDS}
ranking_cv = rank_models(cv_auc, cv_f1_tstar)
best_id = ranking_cv[0]
display(pd.DataFrame({"ROC-AUC CV": cv_auc, "F1-macro CV (t*)": cv_f1_tstar}).loc[ranking_cv].round(4))
print("Mejor modelo según CV:", best_id, f"({MODEL_LABELS[best_id]})")
"""))
    c.append(md(INTERPRETAR))
    c.append(md("""
## 12. Evaluación final en test (una sola vez)

Cada modelo final se reajusta sobre todo train y se evalúa **una vez** en test, al umbral estándar 0,5
y al `t*` fijado en train.
"""))
    c.append(code("""
t_stage = time.perf_counter()
fitted, test_results, test_probas, roc_tables, pr_tables = {}, {}, {}, {}, {}
for mid, pipe in models_final.items():
    fitted[mid], fit_seconds = fit_final(pipe, X_train, y_train)
    test_results[mid], test_probas[mid] = evaluate_test(fitted[mid], X_test, y_test, thresholds[mid]["t_star"])
    test_results[mid]["fit_time_full_train_s"] = float(fit_seconds)
    roc_tables[mid], pr_tables[mid] = curve_tables(y_test, test_probas[mid])
    test_results[mid]["roc_curve_file"] = (TABLE_DIR / f"roc_{mid}.csv").as_posix()
    test_results[mid]["pr_curve_file"] = (TABLE_DIR / f"pr_{mid}.csv").as_posix()
    log_progress(f"ajuste final + test {mid}", T0)
print(f"Ajuste final y test: {time.perf_counter() - t_stage:.0f} s")

def test_table(key):
    cols = ["accuracy", "precision", "recall", "f1_macro", "roc_auc", "pr_auc"]
    return pd.DataFrame({m: r[key] for m, r in test_results.items()}).T[cols].round(4)

print("Test a umbral 0,5:"); display(test_table("at_0_5"))
print("Test a umbral t*:"); display(test_table("at_t_star"))
"""))
    c.append(code("""
hgb_curve = hgb_training_curve(fitted["hgb"])
plot_hgb_loss(hgb_curve, FIGURES)
plot_roc_curves(roc_tables, test_results, MODEL_IDS, FIGURES)
plot_pr_curves(pr_tables, test_results, MODEL_IDS, float(y_test.mean()), FIGURES)
plot_confusion_matrices(test_results, thresholds, MODEL_IDS + ["dummy_stratified"], FIGURES)
plot_metrics_comparison(test_results, MODEL_IDS, FIGURES)
plot_metrics_heatmap(test_results, MODEL_IDS + DUMMY_IDS, FIGURES)
plot_calibration(test_probas, y_test, MODEL_IDS, FIGURES)
"""))
    c.append(md(INTERPRETAR))
    c.append(md("""
## 13. Benchmarking

Se compara el ranking de CV (que decidió el modelo) con el de test. Si difieren, se informa sin
re-seleccionar.
"""))
    c.append(code("""
ranking_test = rank_models({m: test_results[m]["at_0_5"]["roc_auc"] for m in MODEL_IDS})
ranking_mismatch = ranking_test[0] != ranking_cv[0]
if ranking_mismatch:
    warnings.warn(f"El mejor modelo en test ({ranking_test[0]}) difiere del elegido por CV ({ranking_cv[0]}); "
                  "se mantiene la selección por CV (ADR-09).")
bench = pd.DataFrame({
    "ROC-AUC CV": cv_auc, "ROC-AUC test": {m: test_results[m]["at_0_5"]["roc_auc"] for m in MODEL_IDS},
    "F1-macro test (0,5)": {m: test_results[m]["at_0_5"]["f1_macro"] for m in MODEL_IDS},
    "F1-macro test (t*)": {m: test_results[m]["at_t_star"]["f1_macro"] for m in MODEL_IDS},
    "t*": {m: thresholds[m]["t_star"] for m in MODEL_IDS},
    "s/ajuste (CV)": {m: cv_results[m]["fit_time_mean_s"] for m in MODEL_IDS}}).loc[ranking_cv]
display(bench.round(4))
print("Ranking CV:  ", ranking_cv)
print("Ranking test:", ranking_test)
"""))
    c.append(md(INTERPRETAR))
    c.append(md("""
## 14. Interpretabilidad y análisis de sensibilidad

* Importancia por permutación del mejor modelo en test, a nivel de **columna original**.
* Coeficientes de la regresión logística.
* **Sensibilidad (causalidad inversa):** las medidas de seguridad *adoptadas en el periodo*
  (`ADOPTADAS_*`, `VECINOS_ADOPTADAS_*`) pueden ser consecuencia de la victimización. Se reentrena el
  mejor modelo sin ellas (mismo protocolo: CV, `t*` en train, una evaluación en test) y se reporta la
  diferencia.
"""))
    c.append(code("""
t_stage = time.perf_counter()
perm_table = permutation_importance_table(fitted[best_id], X_test, y_test)
plot_permutation_importance(perm_table, best_id, FIGURES)
coef_table = logreg_coefficients(fitted["logreg"])
plot_logreg_coefficients(coef_table, FIGURES)
display(perm_table.head(10).round(4))
print(f"Importancia por permutación: {time.perf_counter() - t_stage:.0f} s")
log_progress("interpretabilidad", T0)
"""))
    c.append(code("""
t_stage = time.perf_counter()
sens_prefixes = tuple(SENSITIVITY_PREFIXES)
sens_removed = [c for c in X_train.columns if c.removesuffix(NA85_SUFFIX).startswith(sens_prefixes)]
sens_keep = [c for c in X_train.columns if c not in sens_removed]
pipe_sens = make_pipeline(clone(models_final[best_id].named_steps["clf"]),
                          restrict_types(column_types, sens_keep))
cv_sens = run_cv(pipe_sens, X_train[sens_keep], y_train)
thr_sens = threshold_search(y_train, cv_sens["oof"])
fitted_sens, _ = fit_final(pipe_sens, X_train[sens_keep], y_train)
test_sens, _ = evaluate_test(fitted_sens, X_test[sens_keep], y_test, thr_sens["t_star"])
ref = test_results[best_id]
sensitivity = {
    "model_id": best_id, "removed_columns": sens_removed, "n_removed": len(sens_removed),
    "cv_roc_auc_mean": cv_sens["mean"]["roc_auc"],
    "delta_cv_roc_auc": cv_sens["mean"]["roc_auc"] - cv_results[best_id]["mean"]["roc_auc"],
    "t_star": thr_sens["t_star"],
    "roc_auc_test": test_sens["at_0_5"]["roc_auc"],
    "delta_roc_auc": test_sens["at_0_5"]["roc_auc"] - ref["at_0_5"]["roc_auc"],
    "pr_auc_test": test_sens["at_0_5"]["pr_auc"],
    "delta_pr_auc": test_sens["at_0_5"]["pr_auc"] - ref["at_0_5"]["pr_auc"],
    "f1_macro_test_at_t_star": test_sens["at_t_star"]["f1_macro"],
    "delta_f1_macro_at_t_star": test_sens["at_t_star"]["f1_macro"] - ref["at_t_star"]["f1_macro"],
    "test_at_0_5": test_sens["at_0_5"], "test_at_t_star": test_sens["at_t_star"],
}
print(f"Sin {len(sens_removed)} variables de medidas adoptadas: ROC-AUC test "
      f"{ref['at_0_5']['roc_auc']:.4f} -> {sensitivity['roc_auc_test']:.4f} "
      f"(Δ = {sensitivity['delta_roc_auc']:+.4f}); F1-macro (t*) "
      f"{ref['at_t_star']['f1_macro']:.4f} -> {sensitivity['f1_macro_test_at_t_star']:.4f}")
print(f"Sensibilidad: {time.perf_counter() - t_stage:.0f} s")
log_progress("análisis de sensibilidad", T0)
"""))
    c.append(md(INTERPRETAR))
    c.append(md("""
## 15. Exportación de resultados

Se escriben `results/metrics.json` (validado contra el esquema del §5.1), las tablas CSV de
`results/tables/` y se verifica que cada figura existe y está a 300 DPI.
"""))
    c.append(code("""
state = {
    "seed": SEED, "fast_mode": FAST_MODE, "runtime_seconds_total": time.perf_counter() - T0,
    "raw_info": raw_info, "target_counts": target_counts, "reconstruction_match": reconstruction_match,
    "positive_rate": eda_rates["positive_rate"], "positive_rate_weighted": eda_rates["positive_rate_weighted"],
    "n_features_candidate": len(keep), "n_na85_flags": n_na85_flags, "n_features_final": X_train.shape[1],
    "n_features_encoded": n_features_encoded, "column_types": column_types,
    "dropped_redundant": dropped_redundant, "dropped_high_missing": dropped_high_missing,
    "dropped_constant": dropped_constant, "special_codes_counts": special_codes_counts,
    "excluded_by_category": excluded_by_category, "auc_table": auc_table, "auc_alarm": AUC_ALARM,
    "test_size": TEST_SIZE, "n_train": len(X_train), "n_test": len(X_test),
    "positive_rate_train": float(y_train.mean()), "positive_rate_test": float(y_test.mean()),
    "cv_scheme": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})",
    "cv_results": {m: {k: v for k, v in r.items() if k not in ("oof", "fold_index")} for m, r in cv_results.items()},
    "cv_results_base": cv_results_base, "learning_curves": learning_curves, "models_final": models_final,
    "tuned_flags": tuned_flags, "thresholds": thresholds, "test_results": test_results, "tuning": tuning,
    "roc_tables": roc_tables, "pr_tables": pr_tables, "figures": FIGURES,
    "best_model": {
        "model_id": best_id,
        "selection_criterion": "ROC-AUC media en CV estratificada de 5 folds (desempate: F1-macro en CV a t*)",
        "cv_roc_auc_mean": cv_auc[best_id], "cv_f1_macro_mean_at_t_star": cv_f1_tstar[best_id],
        "ranking_cv": ranking_cv, "ranking_test": ranking_test, "ranking_mismatch": bool(ranking_mismatch),
        "hgb_training_curve": hgb_curve,
    },
    "feature_importance": {
        "model_id": best_id, "method": f"permutation_importance(scoring='roc_auc', n_repeats={PERMUTATION_REPEATS}) en test, columnas originales",
        "items": perm_table.to_dict("records"),
        "logreg_top_coefficients": coef_table.to_dict("records"),
        "sensitivity_without_adoptadas": sensitivity,
    },
}
table_paths = export_tables(state, TABLE_DIR)
metrics_doc = build_metrics(state)
validation_mode = validate_metrics(metrics_doc)
assert_figures(metrics_doc["figures"])
assert metrics_doc["meta"]["fast_mode"] is False or FAST_MODE
write_metrics(metrics_doc, METRICS_PATH)
print(f"metrics.json validado ({validation_mode}) y escrito en {METRICS_PATH}")
print(f"{len(table_paths)} tablas en {TABLE_DIR} | {len(FIGURES)} figuras en {FIG_DIR}")
print(f"Tiempo total de ejecución: {metrics_doc['meta']['runtime_seconds_total'] / 60:.1f} min")
"""))
    return c


HEADER = """
# Clasificación de victimización de hogares por DMCS — ENUSC 2025

**Objetivo:** predecir `VH_DMCS` (1 = al menos un integrante del hogar fue víctima de algún Delito de
Mayor Connotación Social en el periodo de referencia; 0 = ninguno) a partir del perfil de la vivienda y
del informante Kish, su entorno y percepción del barrio, usando **solo Machine Learning tradicional**
(scikit-learn; sin redes neuronales).

**Fuente:** Encuesta Nacional Urbana de Seguridad Ciudadana 2025 (INE / Subsecretaría de Prevención del
Delito).

**Ejecución:** `Kernel → Restart & Run All`. El notebook es autocontenido: todo el código está en las
celdas. Solo requiere el CSV del INE en `data/raw/enusc_2025.csv` (o `enusc_2025.csv` junto al notebook,
o la variable de entorno `ENUSC_CSV`); si no lo encuentra y `ALLOW_DOWNLOAD = True`, lo descarga desde la
URL oficial del INE. Salidas: `results/metrics.json`, `results/tables/*.csv` y `results/figures/*.png`
(300 DPI).
"""

DEPENDENCIES = """
# Verificación de dependencias: si falta alguna, se instala en el entorno del kernel actual.
import importlib.util
import subprocess
import sys

AUTO_INSTALL = True
REQUIRED = {"numpy": "numpy>=2.0", "pandas": "pandas>=2.2", "sklearn": "scikit-learn>=1.4",
            "scipy": "scipy>=1.11", "matplotlib": "matplotlib>=3.8"}
missing = [spec for module, spec in REQUIRED.items() if importlib.util.find_spec(module) is None]
if missing:
    if not AUTO_INSTALL:
        raise ImportError(f"Faltan dependencias: {missing}. Instale con: pip install {' '.join(missing)}")
    print("Instalando dependencias faltantes:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])

import sklearn
if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) < (1, 4):
    raise ImportError(f"Se requiere scikit-learn >= 1.4 (TargetEncoder); versión instalada {sklearn.__version__}")

# Importaciones usadas por las celdas de ejecución.
import time
import warnings

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.base import clone

warnings.filterwarnings("ignore", category=FutureWarning)  # avisos de deprecación de librerías
print("Python", sys.version.split()[0], "| scikit-learn", sklearn.__version__, "| pandas", pd.__version__,
      "| numpy", np.__version__)
"""


def build(export_py=None):
    sources = {m: (SRC / f"{m}.py").read_text(encoding="utf-8") for m in MODULE_ORDER}
    inlined = {m: strip_relative_imports(src) for m, src in sources.items()}

    # Sin colisiones de nombres entre módulos (todos comparten un único espacio de nombres).
    seen = {}
    for m in MODULE_ORDER:
        for name in top_level_names(inlined[m]):
            if name in seen and name != "__all__":
                raise SystemExit(f"Colisión de nombre '{name}' entre {seen[name]} y {m}")
            seen[name] = m

    cells = [md(HEADER), md("## 0. Configuración y dependencias"), code(DEPENDENCIES)]
    cells.append(md("""
## 1. Funciones del proyecto

Código fuente del paquete del proyecto, incrustado literalmente (una celda por módulo). Las banderas
editables están en la primera celda: `FAST_MODE` (debe ser `False` en la entrega), `ALLOW_DOWNLOAD`
y `SEED`.
"""))
    for m in MODULE_ORDER:
        cells.append(md(f"### 1.{MODULE_ORDER.index(m) + 1} `{m}` — {MODULE_TITLES[m]}"))
        cells.append(code(inlined[m]))
    cells += stage_cells()

    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    all_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    if "import enusc" in all_code or "from enusc" in all_code or "sys.path" in all_code:
        raise SystemExit("El notebook no debe importar enusc ni modificar sys.path.")

    # Verificación: cada función del notebook es idéntica (AST) a la de src/enusc.
    nb_hashes = function_hashes(all_code)
    for m in MODULE_ORDER:
        for name, digest in function_hashes(sources[m]).items():
            if nb_hashes.get(name) != digest:
                raise SystemExit(f"La función {m}.{name} del notebook difiere de src/")
    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK)
    print(f"Notebook escrito: {NOTEBOOK.relative_to(ROOT)} ({len(nb.cells)} celdas, "
          f"{sum(len(function_hashes(sources[m])) for m in MODULE_ORDER)} funciones verificadas)")
    if export_py:
        Path(export_py).write_text(all_code, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-py", help="ruta opcional para volcar todo el código como script")
    build(parser.parse_args().export_py)
