# IMPLEMENTATION_NOTES.md — Verdad empírica de la implementación (T00–T21)

> Destinatario: Agente Redactor y autor principal. Complementa `docs/ARCHITECTURE.md`.
> Todas las cifras de esta nota se verificaron por ejecución sobre `data/raw/enusc_2025.csv`.
> Las cifras de **resultados** (métricas, tiempos, rankings) **no** se transcriben aquí: se leen de
> `results/metrics.json` y `results/tables/*.csv` (ver mapa al final).

## 1. Hallazgos de T00–T07 (aprobados por el autor)

| # | Hallazgo | Evidencia verificada | Decisión / implicancia para el informe | Clave en `metrics.json` |
|---|---|---|---|---|
| 1 | **La unidad Kish es la vivienda, no el hogar.** | 57.310 `idhogar` distintos en el archivo, pero 55.796 informantes Kish = 55.796 `enc_idr` (viviendas). 1.175 viviendas contienen 2–5 hogares y solo uno aporta informante Kish. `IH_residencia_habitual` = nº de personas de la **vivienda** en el 100 % de las filas Kish. | Se mantiene el diseño §3.4: `hh_n_personas` y `hh_n_menores15` se agregan por `idhogar` (hogar del informante). Redactar la unidad de análisis como "vivienda (informante Kish), con variables del hogar del informante". | `dataset.n_rows_kish`, `dataset.n_households_all_rows`, `dataset.unit_note` |
| 2 | **"1.173 columnas excluidas" = 1.172 de fuga + el objetivo.** | Conteo por categoría: T=1, A1=7, A2=14, A3=11, B=48, C=41, D=499, E=535, F=9, G=8 (total 1.173). 1.380 − 1.173 = 207 candidatas. | Redactar "1.172 columnas excluidas por fuga, más la variable objetivo". | `leakage_audit.excluded_by_category`, `leakage_audit.n_excluded_total`, `leakage_audit.n_excluded_note` |
| 3 | **14 columnas con > 95 % de nulos, no "≈15".** | La propia lista del §2.3 de ARCHITECTURE suma 14: `IH_numero_grupos`, 8 × `MEDIO_DENUNCIA__*`, `ADQUISICION_ARMA`, `MOTIVO_ARMA`, `ADOPTADAS_OTRO`, `VECINOS_ADOPTADAS_PRIVAD`, `VECINOS_ADOPTADAS_OTRO`. Calculado solo sobre train. | Citar la lista real. | `dataset.dropped_high_missing` |
| 4 | **Cuatro columnas sin tipo en §3.3 fueron tipadas.** | `IH_numero_grupos` → numérica; `MEDIO_DENUNCIA__*` → binarias; `ADQUISICION_ARMA`, `MOTIVO_ARMA` → nominales. Necesario porque T06 exige partición exacta antes del split. | Sin efecto en el modelo: las cuatro familias se eliminan en T08 por nulos > 95 %. | `dataset.column_types` |
| 5 | **Política de errores vs. advertencias.** | Error (detiene la ejecución): objetivo ≠ {0,1} o con NaN (p. ej. la errata "10"), reconstrucción OR(DMCS) ≠ 100 %, columna con fuga en X, AUC univariado > 0,80, columna sin tipo. Advertencia: conteos/dimensiones distintos a los de diseño (una versión nueva del CSV del INE no debe romper el notebook). | Mencionar en Metodología como salvaguarda de reproducibilidad. | `dataset.target_reconstruction_match` (= 1.0) |
| 6 | **Banderas `__na85` se deciden sobre todo el conjunto Kish.** | Se crea `{col}__na85` si la columna (ordinal o binaria) contiene algún 85 en las 55.796 filas: 31 banderas. No usa `y` → sin fuga, aunque no es estrictamente "fila a fila". `P_INSEG_LUGARES_15__na85` suma 48.229. | Documentado en la docstring de `map_ine_codes`. | `dataset.n_na85_flags` |
| 7 | **La partición se ejecuta antes del EDA de asociaciones.** | F03–F06 y la auditoría de AUC se calculan solo sobre train (44.636 filas); F01–F02 (descriptivas univariadas) sobre las 55.796 filas. | Explicar en Metodología que el test no participó en ninguna decisión. | `split.*` |
| 8 | **F06 usa códigos numéricos INE en NSE, tramo de edad e incivilidades.** | No se dispone del Libro de Códigos ENUSC 2025 (el manual en `docs/` es el de la base interanual). Solo `FILTRO_VEHIC` tiene etiquetas ("Sin/Con vehículo"), verificadas por el filtro de los módulos de vehículo. Los nombres de regiones siguen la codificación territorial oficial y se verificó que `enc_rpc // 1000 == enc_region` en el 100 % de las filas. | En el informe, no asignar etiquetas semánticas ("bajo/alto") a los códigos sin confirmarlas en el libro de códigos. | — |

### Otros hechos de apoyo verificados

- Objetivo en filas Kish: `{0: 45.400, 1: 10.396}`; prevalencia muestral 18,63 %, ponderada por `Fact_Hog_Com` 21,91 %.
- `rph_edad` es un tramo 0–7; el tramo 0 (< 15 años) nunca aparece en filas Kish (26.777 filas no-Kish).
- Códigos especiales sobre las 199 candidatas (sin redundantes, excluyendo `NO_SENTINEL_MAP`): ver `dataset.special_codes_counts` y `results/tables/special_codes_summary.csv`.
- AUC univariado máximo en train ≈ 0,647 (`P_INCIVILIDADES_6`), lejos del umbral de alarma 0,80: sin fuga residual detectable. Ver `leakage_audit.max_univariate_auc`.
- `P_DELITO_PRONOSTICO__*` es NaN exactamente cuando `P_EXPOS_DELITO ≠ 1`; su indicador de nulo tiene AUC ≈ 0,61.

## 2. Decisiones de implementación de T08–T21

| Tema | Decisión | Motivo |
|---|---|---|
| `TargetEncoder` | En scikit-learn ≥ 1.9 se pasa `cv=StratifiedKFold(5, shuffle=True, random_state=42)`; en versiones anteriores `shuffle=True, random_state=42`. | `shuffle`/`random_state` quedaron obsoletos en 1.9; se mantiene la compatibilidad con ≥ 1.4. |
| CV + umbral en una pasada | Cada fold produce sus métricas (umbral 0,5) y las probabilidades OOF que luego se usan para `t*`. | Evita duplicar `cross_validate` + `cross_val_predict` (misma partición, mitad del costo). |
| Dummies y umbral | `t*` de los dummies se fija en 0,5. | Sin señal, el barrido del umbral no tiene interpretación. |
| Presupuesto de tuning | `RandomizedSearchCV`: árbol 15, RF 6 (`n_estimators ∈ {150, 200}`, `max_depth ∈ {12, 20, None}`), HGB 10 candidatos; CV interna de 3 folds. Grid completo para LR (9) y SVM (4 valores de `C`; `LinearSVC(max_iter=2000)`, calibración `cv=3`). RF base con 200 árboles. Curvas de aprendizaje: `cv=3`, tamaños `linspace(0.2, 1.0, 5)`. Sin paralelismo anidado: RF con `n_jobs=1` dentro de CV, búsqueda, `learning_curve` y permutación; `n_jobs=-1` solo en el ajuste final. | Ajuste del autor para un notebook < 15 min (ADR-08 fijaba ≤ 25 min). |
| Adopción del tuning | La configuración base se evalúa como un candidato más de la misma búsqueda (mismas particiones de 3 folds). Se adopta la configuración tuneada solo si mejora la ROC-AUC CV de la base evaluada con las mismas particiones; entonces se repite la CV de 5 folds y la selección de `t*`. | T14. |
| Selección del mejor modelo | Por ROC-AUC media en CV de 5 folds (desempate F1-macro CV a `t*`), **antes** de evaluar en test. | ADR-09. |
| Sensibilidad (§2.4) | Se reentrena el mejor modelo sin `ADOPTADAS_*` y `VECINOS_ADOPTADAS_*` con el mismo protocolo (CV, `t*` propio en train, una evaluación en test). | T17; se reportan Δ ROC-AUC (CV y test), Δ PR-AUC y Δ F1-macro a `t*`. |
| Figura extra | F20 (calibración) se genera además de F01–F19. | Opcional en §5.2. |
| Dependencias | `seaborn` se quitó de `requirements.txt` (no se usa). El notebook instala automáticamente las faltantes (`AUTO_INSTALL = True`). | Reduce el riesgo de "No se ejecuta". |

## 3. Mapa de artefactos para el informe

| Sección del informe | Figuras | Tablas / claves |
|---|---|---|
| 5. Metodología (datos, EDA, preprocesamiento) | F01 `eda_01_target_distribution`, F02 `eda_02_missing_special_codes`, F03 `eda_03_correlation_matrix`, F04 `eda_04_target_association`, F05 `eda_05_rate_by_region`, F06 `eda_06_rate_by_key_vars` | `leakage_summary.csv`, `special_codes_summary.csv`; `dataset.*`, `leakage_audit.*`, `split.*` |
| 5. Metodología (entrenamiento) | F07 `train_01_learning_curves`, F08 `train_02_hgb_loss_curve`, F10 `train_04_threshold_curves`, F16 `tune_01_before_after` | `tuning_summary.csv`; `threshold.*`, `tuning.*`, `best_model.hgb_training_curve` |
| 6. Presentación de resultados | F11 `test_01_roc_curves`, F12 `test_02_pr_curves`, F13 `test_03_confusion_matrices`, F14 `test_04_metrics_comparison`, F15 `test_05_metrics_heatmap`, F20 `test_06_calibration` | `test_metrics_t05.csv`, `test_metrics_tstar.csv`, `roc_*.csv`, `pr_*.csv`; `test.*` |
| 7. Análisis y benchmarking | F09 `train_03_cv_boxplots`, F17 `interp_01_permutation_importance`, F18 `interp_02_logreg_coefficients`, F19 `bench_01_fit_time` | `cv_summary.csv`; `cv.*`, `best_model.ranking_cv/ranking_test`, `feature_importance.*` (incl. `sensitivity_without_adoptadas`) |

## 4. Hipótesis abiertas (confirmar con el Libro de Códigos ENUSC 2025)

1. Semántica del código `96` (tratado como faltante).
2. Monotonía de los códigos en las escalas Likert usadas como ordinales.
3. Etiquetas de `rph_nse`, `rph_edad` y frecuencias de `P_INCIVILIDADES_*`.
4. Limitaciones de diseño vigentes (ARCHITECTURE §6): causalidad inversa en medidas adoptadas, dependencia espacial no modelada en el split (`Conglomerado`), métricas no ponderadas.
