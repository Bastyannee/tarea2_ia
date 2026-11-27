# Clasificación de victimización de hogares (`VH_DMCS`) — ENUSC 2025

Tarea 2 de clasificación binaria supervisada: predecir si una vivienda encuestada en la
**Encuesta Nacional Urbana de Seguridad Ciudadana 2025** (INE) fue víctima de algún Delito de Mayor
Connotación Social (`VH_DMCS = 1`) a partir del perfil del informante Kish y su hogar, el entorno y la
percepción del barrio. Solo se usa **Machine Learning tradicional** (scikit-learn: regresión logística,
árbol de decisión, Random Forest, Gradient Boosting `HistGradientBoostingClassifier` y SVM lineal
calibrada, más baselines `DummyClassifier`); no se usan redes neuronales.

## Estructura

```
tarea2_ia/
├── Notebook.ipynb          # ENTREGABLE: notebook autocontenido, guardado con salidas
├── README.md
├── requirements.txt        # dependencias de ejecución
├── requirements-dev.txt    # + nbconvert, ipykernel, pytest, jsonschema (desarrollo)
├── src/enusc/              # código fuente (única fuente de verdad, incrustado en el notebook)
├── scripts/
│   └── build_notebook.py   # regenera Notebook.ipynb a partir de src/enusc
├── tests/                  # pruebas de invariantes (fuga, objetivo, códigos INE, partición)
├── data/
│   └── raw/enusc_2025.csv  # dataset del INE (no versionado, ver .gitignore)
├── results/
│   ├── metrics.json        # todas las métricas (contrato con el informe)
│   ├── figures/            # figuras F01–F20 en PNG a 300 DPI
│   └── tables/             # tablas CSV derivadas (CV, test, tuning, curvas ROC/PR)
├── report/                 # fuente LaTeX del informe (Informe.pdf)
└── docs/
    ├── ARCHITECTURE.md         # diseño: fuga, códigos INE, modelos, contrato de datos
    ├── TASKS.md                # plan de implementación (T00–T21)
    ├── IMPLEMENTATION_NOTES.md # hallazgos empíricos y mapa figura → sección del informe
    ├── Tarea2_2026.pdf         # enunciado
    └── manual_enusc_2008_2025.pdf
```

## Reproducción

Todas las rutas son relativas a la raíz del proyecto; ejecutar los comandos desde ella.

1. **Entorno** (Python ≥ 3.10):

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```

2. **Datos:** colocar el CSV del INE en `data/raw/enusc_2025.csv`. Alternativas aceptadas por el
   notebook, en orden: la variable de entorno `ENUSC_CSV`, `enusc_2025.csv` junto al notebook o, si no
   se encuentra y `ALLOW_DOWNLOAD = True` (valor por defecto), la descarga automática desde la URL
   oficial del INE citada en el enunciado.

3. **Ejecución completa** (elegir una):
   - Jupyter: abrir `Notebook.ipynb` y usar `Kernel → Restart & Run All`.
   - Terminal:

     ```bash
     jupyter nbconvert --to notebook --execute --inplace Notebook.ipynb
     ```

   La ejecución certificada (`FAST_MODE = False`, CPU de 12 hilos, 16 GB de RAM) tardó **18,3 min**
   (`results/metrics.json → meta.runtime_seconds_total`). Regenera `results/metrics.json`,
   `results/figures/` y `results/tables/`. La semilla global es `SEED = 42`.

## Desarrollo

- La lógica vive en `src/enusc/`. Tras modificarla, regenerar el notebook con
  `python scripts/build_notebook.py` (verifica que cada función del notebook sea idéntica a la de `src/`)
  y volver a ejecutarlo.
- Pruebas: `python -m pytest -q tests`.
- `FAST_MODE = True` (celda `config` del notebook) reduce el tuning para depurar; debe quedar en `False`
  en la entrega.
