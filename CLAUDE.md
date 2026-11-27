# CLAUDE.md — Contexto Global: Clasificación de Victimización ENUSC 2025

<privacy_and_ethics_covenant>
## Gobernanza de Privacidad Local y Uso Ético de IA
1. **Entorno Local Aislado:** Este proyecto opera bajo inferencia local sin telemetría ni envío de microdatos, código o borradores a APIs comerciales externas, garantizando soberanía total sobre los datos y el espacio de trabajo.
2. **Transparencia y Defendibilidad (Human-in-the-Loop):** Todo diseño, código o texto generado debe ser auditable, explicable desde primeros principios y comprensible por el autor principal para su eventual defensa oral ante el equipo docente.
3. **Prohibición de Fabricación:** Queda estrictamente prohibido inventar resultados, métricas, citas bibliográficas o comportamientos del dataset que no hayan sido verificados empíricamente en ejecución.
</privacy_and_ethics_covenant>

<domain_and_problem_specification>
## Especificación del Problema (Tarea 2 — Noviembre 2026)
* **Fuente de Datos:** Encuesta Nacional Urbana de Seguridad Ciudadana (ENUSC) 2025, publicada por el Instituto Nacional de Estadísticas (INE) de Chile junto a la Subsecretaría de Prevención del Delito.
* **Unidad de Análisis:** Hogares urbanos de Chile, inferidos a partir de encuestas individuales a personas de $\ge 15$ años seleccionadas mediante el método de Kish.
* **Variable Objetivo ($y$):** Clasificación binaria supervisada de victimización del hogar por Delitos de Mayor Connotación Social (`VH_DMCS`):
  $$y = \text{VH\_DMCS} \in \{0, 1\}$$
  * $y = 1$: Al menos un integrante del hogar fue víctima de alguno de los 7 DMCS (robo con violencia o intimidación, robo por sorpresa, robo con fuerza en la vivienda, hurto, lesiones, robo o hurto de vehículo, robo o hurto desde vehículos).
  * $y = 0$: Ningún integrante del hogar fue víctima *(Nota: verificar codificación exacta en CSV y Manual INE 2008–2025, dado que el enunciado contiene una errata tipográfica indicando `10` en lugar de `0`)*.
* **Restricción Algorítmica Estricta:** Solo se permite **Machine Learning tradicional** (Regresión Logística, Árboles de Decisión, Random Forest, Gradient Boosting / XGBoost / LightGBM / CatBoost, SVM, KNN, Naive Bayes). **Prohibido el uso de Redes Neuronales o Deep Learning** (`MLPClassifier`, PyTorch, TensorFlow/Keras).
</domain_and_problem_specification>

<rubric_invariants>
## Invariantes de Evaluación (60 Puntos Totales)
1. **Código (`Notebook.ipynb` — 30 pts):** Debe ejecutarse de principio a fin (`Restart & Run All`) sin errores ni rutas locales rotas; cualquier fallo de ejecución implica nota mínima. Debe incluir: carga, EDA, limpieza/selección, split estratificado, preprocesamiento, entrenamiento de $\ge 5$ modelos clásicos, evaluación exhaustiva (`Accuracy`, `Precision`, `Recall`, `F1-Score macro`, `ROC-AUC`, `Matriz de Confusión`), tuning opcional y benchmarking.
2. **Informe (`Informe.pdf` — 30 pts):** Formato **Arial 12, texto justificado**, sin capturas de pantalla ni fotos de terminal. Estructura obligatoria de 9 secciones: Portada, Índice, Introducción, Descripción de modelos, Metodología, Presentación de resultados, Análisis y benchmarking, Conclusión y Referencias.
</rubric_invariants>