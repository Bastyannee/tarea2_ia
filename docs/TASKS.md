# TASKS.md — Plan de implementación secuencial

> **Fuente normativa:** `docs/ARCHITECTURE.md` v1.0. Ante conflicto, prevalece ARCHITECTURE.md; si un ticket lo contradice, el Desarrollador **detiene** y reporta al Arquitecto.
> **Convenciones:** `SEED = 42`. Cada ticket se cierra solo cuando **todos** sus criterios de aceptación (CA) son verificables por ejecución. Las cifras "esperadas" provienen de la verificación empírica de la sesión de diseño; una discrepancia **no se corrige ajustando el código para que coincida**, se investiga y se reporta.
> **Prohibiciones transversales:** redes neuronales (`sklearn.neural_network`, PyTorch, TF/Keras); `fit` de cualquier transformador fuera de un `Pipeline` o sobre datos de test; rutas absolutas; cifras escritas a mano en figuras o informe.

## Mapa de dependencias

```
T00 → T01 → T02 → T03 → T04 → T05 → T06 → T07 (EDA)
                                     └→ T08 → T09 → T10 → T11 → T12 → T13 → T14 → T15 → T16 → T17
                                                                                         └→ T18 → T19 → T20 → T21
```

---

## Fase 0 — Entorno y esqueleto

### T00 · Entorno reproducible
- **Descripción:** Crear `requirements.txt` con versiones mínimas: `numpy`, `pandas`, `scikit-learn>=1.4` (requerido por `TargetEncoder`, `class_weight` en HGB, `dual="auto"`), `scipy`, `matplotlib`, `seaborn`. Dependencias de desarrollo separadas (`requirements-dev.txt`): `nbformat`, `nbconvert`, `ipykernel`, `pytest`, `jsonschema` (opcional). Crear `.venv` local.
- **Contexto verificado:** el entorno actual **no tiene** `scikit-learn` ni `scipy`.
- **CA:**
  1. En un `.venv` limpio, la instalación desde `requirements.txt` termina sin errores.
  2. `import sklearn; sklearn.__version__ >= "1.4"` en el kernel del notebook.
  3. Ningún paquete de deep learning ni `xgboost`/`lightgbm`/`catboost` en `requirements.txt`.

### T01 · Esqueleto del repositorio
- **Descripción:** Crear la topología del §1 (`src/enusc/` con módulos vacíos documentados, `scripts/`, `tests/`, `results/figures/`, `results/tables/`), con `.gitkeep` donde aplique. Añadir `results/` a control de versiones (no ignorado), mantener `data/raw/*.csv` ignorado.
- **CA:**
  1. El árbol coincide con §1 de ARCHITECTURE.md.
  2. `git status` no muestra el CSV crudo.

### T02 · Configuración central (`config.py`)
- **Descripción:** Declarar constantes: `SEED`, `TEST_SIZE=0.20`, `N_SPLITS=5`, `FAST_MODE=False`, `ALLOW_DOWNLOAD`, `AUC_ALARM=0.80`, `MISSING_DROP_THRESHOLD=0.95`, `DPI=300`, `INE_CODES` (`NA_STRUCT={85}`, `NA_MISSING={88,96,99,-88,-99,999}`, `OTHER={77}`), `NO_SENTINEL_MAP` (§3.2), `DMCS_COMPONENTS` (7), `LEAKAGE_EXACT` y `LEAKAGE_PREFIXES` (§2.2, categorías A–G con lista blanca de vehículo), `REDUNDANT_DERIVED` (8 columnas, §2.3), `MODEL_COLORS` por `model_id`, rutas relativas (`RESULTS_DIR`, `FIG_DIR`, `TABLE_DIR`).
- **CA:**
  1. Ninguna ruta absoluta en el módulo (búsqueda de `/home`, `C:\` = 0 coincidencias).
  2. `DMCS_COMPONENTS == ["RVI","RPS","RFV","HUR","AGR","RDV","RDDV"]`.
  3. `LEAKAGE_PREFIXES` incluye exactamente las 19 familias de delito de las categorías D/E más `SCREEN_`, `DEN_`, `COSC_`, `Fact_`.

---

## Fase 1 — Datos

### T03 · Carga, agregados de hogar y filtro Kish (`io.py`)
- **Descripción:** Implementar `resolve_data_path()` (ADR-02) y `load_enusc(path) -> (df_kish, raw_info)`:
  1. Lectura con `sep=";"`, `low_memory=False`, `usecols` restringido (ADR-08).
  2. Calcular `hh_n_personas` y `hh_n_menores15` por `idhogar` sobre **todas** las filas (§3.4).
  3. Filtrar `Kish == 1`, unir agregados por `idhogar`.
  4. Convertir `Fact_Hog_Com` (texto con coma decimal) a `float` solo para uso descriptivo.
- **CA:**
  1. `raw_info.n_rows_raw == 160378`, `n_cols_raw == 1380`; `len(df_kish) == 55796`; `df_kish.idhogar.is_unique`.
  2. Si el CSV no existe y `ALLOW_DOWNLOAD=False`, el error indica ruta esperada y URL del INE.
  3. Pico de RAM durante la carga < 4 GB (medido con `tracemalloc` o `psutil`, registrado en log).

### T04 · Verificación del objetivo y auditoría de leakage (`leakage.py`)
- **Descripción:**
  1. `assert_target(df)`: `set(VH_DMCS.unique()) == {0,1}`, sin `NaN`; conteos `{0: 45400, 1: 10396}`.
  2. `assert_reconstruction(df)`: `OR(DMCS_COMPONENTS == 1) == VH_DMCS` en el 100 % de filas.
  3. `split_leakage(columns) -> (keep, excluded_by_category)` aplicando §2.2 por nombre.
  4. Construir `y = VH_DMCS.astype(int)` y `X = df[keep]`.
- **CA:**
  1. Conteos por categoría: A1=7, A2=14, A3=11, B=48, C=41, D=499, E=535, F=9, G=8; total excluido 1.173 (+ objetivo); `len(keep) == 207`.
  2. `set(X.columns) ∩ (LEAKAGE_EXACT ∪ prefijos prohibidos) == ∅` (afirmado).
  3. `SCREEN_PROP_VEHICULO`, `SCREEN_P_VEHI_DETA__*`, `SCREEN_USO_VEHICULO__*` presentes en `X`.
  4. Si el valor `10` u otro aparece en `VH_DMCS`, la ejecución falla con mensaje explícito (probado con un DataFrame sintético en `tests/`).

### T05 · Limpieza y códigos INE (`cleaning.py`)
- **Descripción:**
  1. `drop_redundant(X)`: afirmar en ejecución que cada columna de `REDUNDANT_DERIVED` está determinada por su origen y eliminarla.
  2. `map_ine_codes(X, column_types)`: pseudocódigo §3.2 (banderas `__na85` para ordinales/binarias con algún `85`; `85→"no_aplica"` en nominales; `{88,96,99,…}→NaN`; nominales a `string`).
  3. `count_special_codes(X)` → tabla `{código: {n_celdas, n_columnas}}` **antes** del mapeo (para EDA y `metrics.json`).
- **CA:**
  1. Tras el mapeo, ninguna columna fuera de `NO_SENTINEL_MAP` contiene valores numéricos en `{85,88,96,99}`.
  2. `P_INSEG_LUGARES_15__na85.sum() == 48229`.
  3. `enc_rpc` conserva sus 136 valores originales.
  4. La función no tiene parámetros aprendidos (pura, fila a fila) → documentado en su docstring.

### T06 · Tipado de columnas y features (`features.py`)
- **Descripción:** Declarar `COLUMN_TYPES` (num / ord / bin / nom / rpc) según §3.3 usando listas y patrones explícitos; función `assign_types(columns) -> dict` que afirma partición exacta.
- **CA:**
  1. Cada columna final pertenece a exactamente un tipo; columnas no tipadas → error con su lista.
  2. `hh_n_personas` y `hh_n_menores15` en `num`; `enc_rpc` es el único miembro de `rpc`.

### T07 · Análisis exploratorio (`plots.py`, sección EDA del notebook)
- **Descripción:** Generar F01–F06 (§5.2) sobre el **conjunto completo Kish** para descriptivos univariados (F01, F02) y sobre **train** para asociaciones con `y` (F03–F06), evitando que el test influya en decisiones. Incluir celdas Markdown de interpretación con marcadores `<!-- INTERPRETAR -->` para que el autor redacte (el código no inventa conclusiones).
- **CA:**
  1. Seis PNG en `results/figures/` a 300 DPI (verificado leyendo metadatos `dpi` del archivo).
  2. F01 anota 18,6 % (muestral) y la tasa ponderada calculada (esperado ≈ 21,9 %).
  3. F03 usa Spearman, incluye `y`, escala centrada en 0.
  4. Todos los títulos, ejes y leyendas en español.

---

## Fase 2 — Modelado

### T08 · Partición estratificada
- **Descripción:** `train_test_split` según ADR-05. Calcular columnas con nulos > 95 % **solo en train** y eliminarlas de ambos conjuntos. Ejecutar la auditoría residual de AUC univariado (§2.5.4) **sobre train**.
- **CA:**
  1. `len(train) == 44636`, `len(test) == 11160`; tasas positivas train/test difieren ≤ 0,2 pp.
  2. Lista `dropped_high_missing` registrada (esperado ≈ 15 columnas: `IH_numero_grupos`, 8 `MEDIO_DENUNCIA__*`, `ADQUISICION_ARMA`, `MOTIVO_ARMA`, `ADOPTADAS_OTRO`, `VECINOS_ADOPTADAS_PRIVAD`, `VECINOS_ADOPTADAS_OTRO`; la lista real manda).
  3. Máximo AUC univariado < 0,80; si no, ejecución detenida con el nombre de la columna.

### T09 · Preprocesador (`preprocessing.py`)
- **Descripción:** `build_preprocessor(column_types)` según §3.5. Exponer `get_feature_names_out()`.
- **CA:**
  1. `Pipeline(prep, DummyClassifier)` ajusta y transforma train sin errores; la salida no contiene `NaN` ni `inf`.
  2. Número de columnas codificadas registrado (`n_features_encoded`).
  3. Test anti-fuga: ajustar el preprocesador sobre train y transformar test no modifica los parámetros (medianas/categorías iguales antes y después).

### T10 · Catálogo de modelos (`models.py`)
- **Descripción:** `get_models(fast_mode: bool) -> dict[model_id, Pipeline]` con M1–M5 + dos `DummyClassifier`, hiperparámetros base del ADR-07.
- **CA:**
  1. Exactamente 5 modelos no-dummy, de 5 familias distintas (lineal, árbol, bagging, boosting, márgenes).
  2. Ningún estimador proviene de `sklearn.neural_network` (afirmado por inspección de `type(...).__module__`).
  3. Todos exponen `predict_proba`.

### T11 · Validación cruzada base (`evaluation.py`)
- **Descripción:** `run_cv(models, X_train, y_train)` con `StratifiedKFold(5, shuffle, SEED)` y `cross_validate(return_train_score=True)`; métricas del `metric_block` (§5.1) por fold. Generar F09 y F19.
- **CA:**
  1. Para cada modelo: 5 folds × 10 métricas, media y desviación estándar en `metrics.json → cv`.
  2. Los modelos no-dummy superan a `dummy_stratified` en ROC-AUC media (si no, se reporta; no se fuerza).
  3. Tiempo total de la etapa registrado; < 5 min en el hardware de referencia.

### T12 · Curvas de entrenamiento
- **Descripción:** `learning_curve` por modelo (ADR-08) con `scoring="f1_macro"` → F07; curva de pérdida de HGB desde `train_score_`/`validation_score_` → F08.
- **CA:**
  1. F07 muestra train y validación con bandas ± 1 sd para los 5 modelos.
  2. F08 marca la iteración de early stopping; `n_iter_` registrado en `best_model.hgb_training_curve`.

### T13 · Optimización del umbral
- **Descripción:** `cross_val_predict(method="predict_proba")` sobre train por modelo; barrido `t ∈ [0.05, 0.95]` paso 0,01; `t* = argmax F1-macro`. Generar F10.
- **CA:**
  1. `threshold[model_id].t_star` registrado para los 5 modelos; derivado **solo** de predicciones OOF de train (el test no se toca en este ticket).
  2. `oof_f1_macro_at_t_star ≥ oof_f1_macro_at_0_5` (por construcción).

### T14 · Tuning de hiperparámetros
- **Descripción:** Espacios del ADR-07; `GridSearchCV` (M1, M5) y `RandomizedSearchCV(n_iter=20, cv=3, scoring="roc_auc", random_state=SEED)` (M2–M4). Si el tuneado no mejora la ROC-AUC CV del base, se conserva el base y se documenta. Recalcular `t*` para el modelo tuneado (repetir T13 con sus OOF). Generar F16.
- **CA:**
  1. `tuning[model_id]` completo para los 5 modelos según el esquema.
  2. Tiempo de la etapa < 10 min (`FAST_MODE=False`).
  3. Ningún objeto de búsqueda recibe datos de test.

### T15 · Evaluación final en test (una sola vez)
- **Descripción:** Refit de cada modelo final en train completo; predecir test; métricas a `0.5` y a `t*`; matrices de confusión; exportar curvas ROC/PR a CSV. Generar F11–F15.
- **CA:**
  1. `test[model_id]` completo para los 5 modelos + dummies.
  2. Para cada modelo: `tn+fp+fn+tp == 11160` y `fn+tp ==` nº de positivos del test.
  3. La celda de evaluación en test aparece **después** de todas las celdas de selección (verificable en el orden del notebook).

### T16 · Benchmarking y selección
- **Descripción:** Aplicar ADR-09 → `best_model` con `ranking_cv` y `ranking_test`; tabla `results/tables/cv_summary.csv` y `test_metrics_*.csv`.
- **CA:**
  1. `best_model.model_id` = primero de `ranking_cv` por ROC-AUC CV (desempate F1-macro CV).
  2. Si `ranking_test[0] != ranking_cv[0]`, se emite una advertencia visible en el notebook y se registra en `metrics.json`.

### T17 · Interpretabilidad y sensibilidad
- **Descripción:** Importancia por permutación del mejor modelo sobre test a nivel de columna original (F17); coeficientes de LR (F18); **sensibilidad**: re-entrenar el mejor modelo sin `ADOPTADAS_*` / `VECINOS_ADOPTADAS_*` y reportar Δ ROC-AUC en test (§2.4). Opcional: F20 (calibración).
- **CA:**
  1. `feature_importance.items` con ≥ 20 entradas (o todas si son menos), ordenadas desc.
  2. `sensitivity_without_adoptadas` con `roc_auc_test` y `delta_roc_auc`.

---

## Fase 3 — Artefactos y entrega

### T18 · Serialización de `results/metrics.json` (`reporting.py`)
- **Descripción:** `build_metrics`, `validate_metrics`, `write_metrics` según §5.1; incluir `meta` (versiones, semilla, `fast_mode`, tiempo total) y `figures` (id, ruta relativa, leyenda en español).
- **CA:**
  1. El JSON valida contra el esquema del §5.1 (con `jsonschema` si está instalado; si no, validación manual de claves requeridas y rangos).
  2. Sin `NaN`/`Infinity` en el archivo (`allow_nan=False`).
  3. Cada ruta de `figures[*].path` existe y es PNG de 300 DPI.
  4. `meta.fast_mode == false`.

### T19 · Ensamblado del notebook (`scripts/build_notebook.py`)
- **Descripción:** Generar `Notebook.ipynb` (ADR-01) con secciones: 0) Configuración y dependencias; 1) Funciones del proyecto (código inlined de `src/enusc/`, comentado en español); 2) Carga; 3) Verificación del objetivo y leakage; 4) Limpieza y códigos INE; 5) EDA; 6) Partición; 7) Preprocesamiento; 8) Modelos; 9) Validación cruzada y curvas; 10) Umbral; 11) Tuning; 12) Evaluación en test; 13) Benchmarking; 14) Interpretabilidad; 15) Exportación. Cada sección inicia con Markdown explicativo.
- **CA:**
  1. `Notebook.ipynb` no contiene `import enusc` ni `sys.path` hacia `src/`.
  2. El código de cada función del notebook es idéntico al de `src/enusc/` (verificado por el script: hash por función).
  3. Todo el código lleva comentarios en español que explican el *porqué*.

### T20 · Verificación "Restart & Run All"
- **Descripción:** Ejecutar `jupyter nbconvert --to notebook --execute Notebook.ipynb` en un kernel limpio del `.venv`, y una segunda vez copiando solo `Notebook.ipynb` + CSV a un directorio temporal (simula la entrega).
- **CA:**
  1. Ambas ejecuciones terminan con código 0 y sin celdas con error.
  2. Tiempo total ≤ 25 min (registrado en `meta.runtime_seconds_total`).
  3. Dos ejecuciones consecutivas producen `metrics.json` idénticos salvo `meta.generated_at` y tiempos (reproducibilidad con `SEED`).
  4. El notebook se guarda **con salidas** (gráficos visibles para el equipo docente).

### T21 · Handoff al Redactor y README
- **Descripción:** `README.md` con requisitos, ubicación del CSV, comando de ejecución y tiempo esperado. Nota de handoff en `docs/` que liste: figuras F01–F19 con su sección del informe, tablas CSV, y las hipótesis abiertas (§6 de ARCHITECTURE.md) que el autor debe confirmar.
- **CA:**
  1. Mapeo figura → sección del informe (5 Metodología/EDA, 6 Resultados, 7 Análisis) completo.
  2. Ningún número del handoff fue escrito a mano: todos referencian claves de `metrics.json`.

---

## Pruebas mínimas (`tests/`, ejecutables con `pytest` en < 2 min)

| Prueba | Invariante |
|---|---|
| `test_target_coding` | DataFrame sintético con `VH_DMCS = 10` → error explícito. |
| `test_reconstruction` | Sobre el CSV real: OR(componentes) == objetivo al 100 %. |
| `test_no_leakage_columns` | Intersección de `X` con listas negras/prefijos = ∅; whitelist de vehículo presente. |
| `test_sentinel_mapping` | Vector sintético `[1, 85, 88, 96, 99, 77]` → resultados esperados por tipo (ordinal vs nominal). |
| `test_no_neural_nets` | Ningún modelo del catálogo pertenece a `sklearn.neural_network`. |
| `test_split_stratified` | Tasas positivas train/test dentro de ± 0,2 pp. |
