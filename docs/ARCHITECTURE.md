# ARCHITECTURE.md — Clasificación de Victimización de Hogares (`VH_DMCS`), ENUSC 2025

> **Estado:** v1.0 — Diseño arquitectónico inicial (2026-11-27).
> **Autor del diseño:** Agente Arquitecto, bajo supervisión del autor principal.
> **Alcance:** Especificación declarativa. Este documento **no contiene código ejecutable**; la lógica se expresa en pseudocódigo, tablas y contratos de interfaz.
> **Regla de oro:** toda cifra citada aquí fue **verificada empíricamente** sobre `data/raw/enusc_2025.csv` durante la sesión de diseño (ver §0). Cualquier afirmación no verificada se marca explícitamente como **[HIPÓTESIS]**.

---

## 0. Hechos verificados del dataset (línea base empírica)

| Hecho | Valor verificado | Implicancia de diseño |
|---|---|---|
| Formato | CSV UTF-8, separador `;`, decimal `,` (solo en factores de expansión) | Lectura con `sep=";"`; los `Fact_*` llegan como texto y requieren conversión `,`→`.` si se usan. |
| Dimensiones brutas | **160.378 filas × 1.380 columnas** | El archivo es el **registro de personas del hogar**, no solo informantes Kish. |
| Primera columna | Nombre vacío `""` → pandas la nombra `Unnamed: 0` (índice de filas de R) | Descartar. |
| Filas `Kish == 1` | **55.796** (= nº de `enc_idr` únicos = nº de `idhogar` únicos entre Kish) | **Unidad de modelado = fila Kish** (1 por hogar). No existe fuga entre hogares en el split. |
| `VH_DMCS` en filas no-Kish | 100 % `NaN` (104.582 filas) | El objetivo solo existe en filas Kish → filtrar `Kish == 1` es obligatorio. |
| Codificación de `VH_DMCS` (Kish) | `0.0`: **45.400** · `1.0`: **10.396** · sin `NaN` · dtype `float64` | **Binaria {0,1}**. La "errata `10`" del enunciado se descarta empíricamente (ver §3.1). |
| Prevalencia de la clase positiva | **18,63 %** sin ponderar · **21,91 %** ponderada por `Fact_Hog_Com` | Desbalance moderado ≈ 4,4 : 1 (ver ADR-05). |
| Reconstrucción del objetivo | `VH_DMCS ≡ (RVI=1) ∨ (RPS=1) ∨ (RFV=1) ∨ (HUR=1) ∨ (AGR=1) ∨ (RDV=1) ∨ (RDDV=1)` coincide en **100,00 %** de las 55.796 filas | Las 7 columnas son el objetivo desagregado → **fuga determinística** (§2, categoría A1). En la base anual, *lesiones* se llama `AGR` (no `LES`, como en la base interanual). |
| `RDV`/`RDDV` `NaN` | 23.115 filas = hogares sin vehículo (`FILTRO_VEHIC = 0`) | Coherente con el filtro `prop_vehiculos == 1` del Manual (Código 6). |
| Códigos especiales en predictores | `85` (46 cols), `88` (406), `99` (235), `96` (571), `77` (53); `-99` solo en 2 cols de comuna del delito (excluidas); **`-88` y `999` no aparecen** | El protocolo de centinelas se centra en `{77, 85, 88, 96, 99}` (ver §3.2). |
| Tipos | 1.353 `float64`, 18 `int64`, 9 texto (`rph_ID`, `idhogar`, `enc_comuna`, 6 `Fact_*`) | Ningún predictor candidato contiene decimales: todos los valores son enteros codificados. |
| Columnas candidatas tras exclusión por leakage | **207** | Máximo AUC univariado entre ellas = **0,644** (`P_INCIVILIDADES_6`) → **no se detectan fugas residuales** (umbral de alarma: 0,80). |
| Librerías en el entorno local | `pandas 3.0.4`, `numpy 2.4.6`, `matplotlib 3.11.0`, `seaborn 0.13.2` presentes; **`scikit-learn` y `scipy` AUSENTES**; `xgboost`, `lightgbm`, `catboost` ausentes | El ticket T00 debe instalar dependencias; el diseño se restringe a `scikit-learn` (ADR-06). |
| Hardware | 12 hilos CPU, 15 GiB RAM | Presupuesto de cómputo del ADR-08. |

> **Advertencia documental:** `docs/manual_enusc_2008_2025.pdf` es el manual de la **base interanual** (29 variables). **No documenta** las 1.380 columnas de la base anual 2025 ni sus códigos especiales. La semántica de `77/85/88/96/99` del §3.2 está **inferida empíricamente** a partir de los sufijos de las variables multirrespuesta (`__77`, `__85`, `__88`, `__99`, `MEDIDAS_NA/NS/NR`) y de los patrones de salto del cuestionario. Se recomienda al autor adjuntar el *Libro de Códigos ENUSC 2025* del INE para su confirmación antes de la redacción final del informe.

---

## 1. Topología del repositorio

```
tarea2_ia/
├── CLAUDE.md                     # Contexto global (no modificar sin autor)
├── README.md                     # Instrucciones de ejecución (T21)
├── requirements.txt              # Dependencias con versión mínima (T00)
├── Notebook.ipynb                # ENTREGABLE 1 — autocontenido, Restart & Run All
├── data/
│   ├── raw/enusc_2025.csv        # Dato crudo INE (gitignored, inmutable, solo lectura)
│   └── processed/                # Caché opcional (gitignored); el notebook NO depende de él
├── src/
│   └── enusc/                    # Paquete fuente único de verdad de la lógica
│       ├── __init__.py
│       ├── config.py             # Constantes: rutas, SEED, códigos INE, listas de columnas
│       ├── io.py                 # Resolución de ruta + carga + filtro Kish + aserciones del objetivo
│       ├── leakage.py            # Reglas de exclusión (§2) + auditoría de fuga residual
│       ├── cleaning.py           # Mapeo de centinelas INE (§3.2), eliminación de redundantes
│       ├── features.py           # Ingeniería de variables de hogar (§3.4) + tipado de columnas
│       ├── preprocessing.py      # Fábrica del ColumnTransformer (§3.5)
│       ├── models.py             # Catálogo de los 5 modelos + baseline (§4)
│       ├── evaluation.py         # CV, umbral, métricas de test, learning curves
│       ├── plots.py              # Todas las figuras a 300 DPI (§5.2)
│       └── reporting.py          # Serialización + validación de results/metrics.json (§5.1)
├── scripts/
│   └── build_notebook.py         # Ensambla Notebook.ipynb inlining src/enusc (ADR-01)
├── tests/                        # Pruebas rápidas de invariantes (leakage, target, centinelas)
├── results/
│   ├── metrics.json              # Contrato de datos Desarrollador → Redactor (§5.1)
│   ├── tables/                   # CSV derivados para LaTeX (§5.3)
│   └── figures/                  # PNG 300 DPI (§5.2)
├── report/
│   ├── main.tex                  # Fuente del informe (Arial 12, justificado)
│   ├── references.bib
│   └── Informe.pdf               # ENTREGABLE 2
└── docs/
    ├── ARCHITECTURE.md           # Este documento
    ├── TASKS.md                  # Plan de implementación
    ├── Tarea2_2026.pdf
    └── manual_enusc_2008_2025.pdf
```

### ADR-01 — Notebook autocontenido con `src/` como fuente única

- **Contexto:** La rúbrica asigna nota mínima si el notebook no se ejecuta. El equipo docente recibe `Notebook.ipynb` + `Informe.pdf`; no hay garantía de que reciba `src/`. A la vez, se necesita código modular y testeable.
- **Decisión:** La lógica vive en `src/enusc/`. `scripts/build_notebook.py` genera `Notebook.ipynb` **inlining** el código de los módulos en celdas (una sección "Funciones del proyecto" por módulo, con sus comentarios) e intercalando celdas Markdown narrativas y celdas de ejecución por etapa. El notebook resultante **no importa `src/`**.
- **Justificación:** Una sola fuente de verdad evita divergencias; el notebook entregado no depende de rutas del repositorio salvo el CSV, cuya resolución es robusta (ADR-02).
- **Trade-offs:** Añade un paso de build (dependencias de desarrollo `nbformat`, `nbconvert`). Alternativa descartada: notebook escrito a mano importando `src/` (frágil en la entrega); notebook monolítico sin `src/` (no testeable).

### ADR-02 — Resolución robusta de la ruta del dataset

- **Decisión:** `resolve_data_path() -> Path` evalúa en orden: (1) variable de entorno `ENUSC_CSV`; (2) `data/raw/enusc_2025.csv` relativo al directorio del notebook; (3) `enusc_2025.csv` en el directorio de trabajo; (4) si `ALLOW_DOWNLOAD = True` (bandera visible en la primera celda), descarga desde la URL oficial del INE citada en el enunciado [1] hacia `data/raw/`. Si todo falla, lanza un error con mensaje accionable (dónde colocar el archivo y la URL).
- **Justificación:** Elimina rutas absolutas locales (causa típica de "No se ejecuta"). La descarga es de un dato público del INE y no envía información del proyecto, compatible con el pacto de privacidad.
- **Trade-offs:** La descarga depende de que el INE mantenga la URL; por eso es el último recurso.

---

## 2. Auditoría de Target Leakage (CRÍTICO)

### 2.1 Principio

Una columna se excluye de `X` si cumple **cualquiera** de:
1. **Construye el objetivo** (directa o agregadamente).
2. **Es post-evento**: solo existe o cambia de valor porque ocurrió un delito (screening, detalle, denuncia, pérdidas, apoyo a víctimas).
3. **Es un resultado contemporáneo de victimización** medido en el mismo periodo de referencia que el objetivo (no es "perfil ni entorno" de la persona según el enunciado §2).
4. **No es información**: identificadores, índices, diseño muestral.

### 2.2 Inventario categorizado (1.173 columnas excluidas + objetivo)

| Cat. | Descripción | N.º cols | Regla de selección (declarativa) | Evidencia / razón |
|---|---|---:|---|---|
| **T** | Objetivo | 1 | `VH_DMCS` | Variable `y`. |
| **A1** | **Los 7 DMCS individuales** | **7** | `RVI`, `RPS`, `RFV`, `HUR`, `AGR`, `RDV`, `RDDV` | Su OR reconstruye `VH_DMCS` al 100 %. Fuga determinística. |
| **A2** | Indicadores agregados de victimización | 14 | `VH_DC`, `VP_DC`, `VH_DV`, `VP_DV`, `VH_ODIO`, `VH_CIBER`, `VH_VAN`, `VH_ROBOS`, `VH_EMERG`, `VH_ECON`, `RVH_DC`, `VH_ROBOS_NV`, `VH_IR`, `VP_ACO` | Verificado: `VH_DC = 0 ⇒ VH_DMCS = 0` (0 excepciones); `VH_ROBOS = 1 ⇒ VH_DMCS = 1` y `VH_ROBOS_NV = 1 ⇒ VH_DMCS = 1` (0 excepciones). Superconjuntos/subconjuntos del objetivo. |
| **A3** | Indicadores de otros delitos (no DMCS) | 11 | `VANDVHC`, `VANDVIV`, `FRB`, `EST`, `SOB`, `EXT`, `AMEN`, `HACK`, `VIRUS`, `BULLY`, `SUPLANT` | Resultado contemporáneo de victimización (criterio 3). Co-ocurren con DMCS en el mismo periodo y el mismo módulo; no son "perfil/entorno". |
| **B** | Preguntas filtro (screening) de victimización | 48 | Prefijo `SCREEN_` **excepto** `SCREEN_PROP_VEHICULO`, `SCREEN_P_VEHI_DETA__*`, `SCREEN_USO_VEHICULO__*`; más `FILTRO_SOBORNO`, `FILTRO_SOB` | Verificado: `SCREEN_ROB_RVI = 1` ⇔ `RVI = 1` en el 100 % de filas (1.286 casos). `SCREEN_INT_*` (intento **o** consumado) es superconjunto del delito. `*_N` = número de veces. |
| **C** | Derivados de denuncia y cifra oscura | 41 | Prefijos `DEN_`, `COSC_` | Solo definidos si hubo delito (`DEN_DMCS` es `NaN` exactamente en las 45.400 filas con `y = 0`) → su patrón de nulos **es** el objetivo. |
| **D** | Módulo de detalle de los 7 DMCS | 499 | Prefijo `{RVI,RPS,RFV,HUR,AGR,RDV,RDDV}_` | Post-evento: año/mes, lugar, comuna/región del delito, hora, objetos robados, valor, arma, lesiones, denuncia, satisfacción, contacto con Ministerio Público, motivo de no denuncia, PAV, `*_VIOLENTO`, `*_KISH*`, `*_INTENTO`, `*_REGION`, `*_COMUNA`, `*_ODIO_*`. |
| **E** | Módulo de detalle de otros delitos | 535 | Prefijo `{FRB,EST,AMEN,EXT,SOB,HACK,VIRUS,BULLY,SUPLANT,VANDVHC,VANDVIV,ACOSO}_` | Ídem D para delitos no-DMCS (incluye `ACOSO_*` y `VANDV*_DENUNCIA`). |
| **F** | Identificadores e índices | 9 | `Unnamed: 0`, `rph_ID`, `idhogar`, `enc_idr`, `enc_comuna`, `rph_numeroLinea`, `rph_numHogar`, `Kish`, `Hogar_Kish` | Sin contenido predictivo legítimo; `Kish`/`Hogar_Kish` son constantes tras el filtro; `enc_comuna` es el nombre redundante de `enc_rpc`. |
| **G** | Diseño muestral | 8 | `VarStrat`, `Conglomerado`, `Fact_*` (6) | Variables de diseño, no del fenómeno. Ver ADR-04 sobre factores de expansión. |
| | **Total excluido** | **1.173** | | 1.380 − 1.173 = **207 candidatas**. |

Desglose de D + E por familia post-evento (1.034 columnas): **denuncia / satisfacción / acción policial / Ministerio Público / motivo de no denuncia: 298**; **valor, objetos robados, pérdidas económicas, recuperación, daño: 117**; **apoyo a víctimas (PAV): 56**; **otro detalle del hecho (lugar, fecha, hora, arma, victimario, etc.): 563**.

### 2.3 Exclusiones adicionales dentro de las 207 candidatas (no son fuga, sino higiene)

| Motivo | Columnas | Regla |
|---|---|---|
| **Redundancia determinística** (binarizaciones INE de otra columna presente) — **verificada** (cada valor de la columna origen implica un único valor de la derivada) | `PAD`←`P_AUMENTO_PAIS`, `PADC`←`P_AUMENTO_COM`, `PADB`←`P_AUMENTO_BARRIO`, `PED`←`P_EXPOS_DELITO`, `PRESENCIA_TRAFICO_SCS`←`PRESENCIA_TRAFICO`, `PRESENCIA_ARMAS_SCS`←`PRESENCIA_ARMAS`, `rph_ranget`←`rph_edad`, `rph_ocupados`←`rph_situacion_laboral_[a,b]` (8 columnas) | Se conserva la variable original, más rica. T05 re-afirma la determinación en tiempo de ejecución. **No redundantes (verificado, se conservan):** `FILTRO_VEHIC` (485 dueños de vehículo con filtro 0), `PCOS`, `rph_desocupados`, `rph_inactivos`. |
| **Nulos > 95 %** (calculado **solo en train**) | Esperadas ≈ 15 (sobre la muestra completa): `IH_numero_grupos`, `MEDIO_DENUNCIA__*` (8), `ADQUISICION_ARMA`, `MOTIVO_ARMA`, `ADOPTADAS_OTRO`, `VECINOS_ADOPTADAS_PRIVAD`, `VECINOS_ADOPTADAS_OTRO` | Umbral fijo, lista final registrada en `metrics.json → dataset.dropped_high_missing`. |
| **Varianza nula** en train | Ninguna esperada | Regla defensiva. |

### 2.4 Variables conservadas con riesgo documentado (decisión del autor)

| Variables | Riesgo | Decisión | Mitigación |
|---|---|---|---|
| `ADOPTADAS_*`, `VECINOS_ADOPTADAS_*` (medidas adoptadas en el periodo) | **Causalidad inversa**: verificado `P(y=1 \| ADOPTADAS_REJAS=1) = 28,6 %` vs `20,0 %` si `=0`. El hogar pudo adoptar la medida *porque* fue victimizado. | **Conservar**: el enunciado lista explícitamente "medidas de seguridad adoptadas" como predictor válido. | Ticket T17 (opcional): análisis de sensibilidad re-entrenando el mejor modelo sin estas columnas; reportar Δ ROC-AUC en el informe como limitación. |
| `P_MOD_ACTIVIDADES_*`, `P_DELITO_PRONOSTICO__*`, `P_INSEG_*` | Percepciones posiblemente moldeadas por la victimización reciente | Conservar (son "percepción del barrio", explícitamente permitidas). | Discutir en Limitaciones. |
| `DENUNCIO_TRAFICO`, `MOTIVO_NO_DENUNCIA` | Nombre sugiere "denuncia", pero se refieren a **tráfico de drogas en el barrio**, no a un DMCS (verificado: `MOTIVO_NO_DENUNCIA` no nulo ⇔ `DENUNCIO_TRAFICO = 2`, 17.294 filas) | Conservar. | Señalado para revisión del autor. |

### 2.5 Salvaguardas automáticas (invariantes que el código debe afirmar)

1. **Lista negra explícita:** `config.LEAKAGE_EXACT` (A1, A2, A3, F, G, objetivo) y `config.LEAKAGE_PREFIXES` (B, C, D, E con la lista blanca de vehículos). Las reglas son por nombre, nunca por correlación con `y`.
2. **Aserción de reconstrucción:** antes de excluir, verificar que `OR(A1) == VH_DMCS` en el 100 % de filas; si falla, abortar (el CSV cambió).
3. **Aserción de intersección vacía:** `set(X.columns) ∩ (LEAKAGE_EXACT ∪ cols_con_prefijo_prohibido) = ∅`.
4. **Auditoría residual:** AUC univariado de cada columna de `X` (y de su indicador de nulo) **sobre train**; cualquier valor > 0,80 detiene la ejecución con un mensaje. Valor de referencia observado: máx. 0,644 (columna), 0,609 (indicador de nulo de `P_DELITO_PRONOSTICO__*`).
5. **Registro:** el conteo por categoría se serializa en `metrics.json → leakage_audit`.

---

## 3. Protocolo de preprocesamiento y códigos INE

### 3.1 Verificación de la codificación del objetivo (errata "10")

- **Observado:** `VH_DMCS ∈ {0.0, 1.0}` en filas Kish; valor `10` **ausente**; `NaN` solo en filas no-Kish. El Manual (Tabla 5 y §6.3) define `1 Sí / 0 No`, y el Código 5 lo construye con `missing = 0`.
- **Regla:** `y = VH_DMCS.astype(int)` tras el filtro Kish, precedida por la aserción `set(unique(y)) == {0, 1}`. Si apareciera `10` u otro valor, el pipeline **falla explícitamente** (no recodifica silenciosamente).
- **Clase positiva para métricas binarias:** `pos_label = 1` (hogar victimizado).

### 3.2 Diccionario de códigos especiales

| Código | Semántica inferida | Evidencia empírica | Naturaleza | Tratamiento |
|---|---|---|---|---|
| `85` | **No aplica** (p. ej. no frecuenta el lugar, no adoptó medidas) | Sufijos `__85` en multirrespuesta; `P_INSEG_LUGARES_15 = 85` en 48.229 filas (86 %) | **Estructural** (salto lógico) | **No es `NaN`.** Variables nominales → categoría propia `"no_aplica"`. Variables ordinales → valor `NaN` **+** bandera binaria `{col}__na85 = 1`. |
| `88` | No sabe | Sufijos `__88`; `MEDIDAS_NS` | Respuesta no informativa | → `NaN` (faltante real). |
| `99` | No responde | Sufijos `__99`; `MEDIDAS_NR` | Respuesta no informativa | → `NaN` (faltante real). |
| `96` | **[HIPÓTESIS]** Sin dato / no corresponde en registro de personas | Frecuente en `rph_*` (p. ej. `rph_estadocivil` 1.018); 1 fila con `96` en 33 columnas del cuestionario | Indeterminada | → `NaN` (conservador). En nominales el `NaN` queda como categoría `"faltante"`, por lo que no se pierde información. |
| `77` | Otro | Sufijos `__77` | **Categoría válida** | Se conserva como categoría en nominales; no aparece en ordinales candidatas. |
| `-88`, `-99`, `999` | — | **No presentes** en las 207 candidatas (`-99` solo en 2 columnas excluidas) | — | La regla general los mapea a `NaN` por robustez, sin efecto observado. |
| `NaN` nativo | Salto del cuestionario (pregunta no formulada) | P. ej. `EV_CONFIA_CCH` `NaN` ⇔ no conoce a Carabineros; `ADOPTADAS_PERRO` `NaN` ⇔ `MEDIDAS_PERRO = 0` (verificado) | **Estructural** | Nominales → categoría `"faltante"`; ordinales/binarias → imputación + indicador de nulo (`add_indicator`). Modelos de árbol lo aprovechan. |

**Alcance del mapeo:** se aplica a todas las columnas candidatas **excepto** las de dominio numérico amplio donde `77–99` podrían ser valores legítimos: `enc_rpc` (códigos 1101–16302), `enc_region`, `IH_residencia_habitual`, `IH_cantidad_hogar` y las variables de ingeniería (§3.4). Verificado: ninguna de estas contiene valores en `{77,85,88,96,99}` hoy, pero la exclusión del mapeo es por diseño.

**Pseudocódigo (`cleaning.map_ine_codes`):**
```
PARA cada columna c en CANDIDATAS \ NO_MAPEAR:
    SI c ∈ ORDINALES ∪ BINARIAS_0_1:
        crear c__na85 := (c == 85)            # solo si c contiene algún 85 en train
        c[c ∈ {85, 88, 96, 99, -88, -99, 999}] := NaN
    SI c ∈ NOMINALES:
        c[c == 85] := "no_aplica"
        c[c ∈ {88, 96, 99, -88, -99, 999}] := NaN    # luego → "faltante"
        convertir c a categórica (string)
```
> El mapeo es una transformación **fila a fila sin parámetros aprendidos** → puede aplicarse antes del split sin fuga. Toda transformación con parámetros (medianas, escalas, codificaciones) se ajusta **solo en train** dentro del `Pipeline` (§3.5).

### 3.3 Tipado de columnas (contrato `features.COLUMN_TYPES`)

| Tipo | Columnas (reglas) | Codificación |
|---|---|---|
| **Numéricas (conteo)** | `IH_residencia_habitual`, `IH_cantidad_hogar`, `hh_n_personas`, `hh_n_menores15` | Imputación mediana + escalado estándar. |
| **Ordinales** | `rph_edad` (1–7), `rph_nivel` (0–3), `rph_nse` (1–3), `rph_disc_[a-f]` (1–4), `P_AUMENTO_*`, `P_INSEG_LUGARES_*`, `P_INSEG_OSCURO_*`, `P_INSEG_DIA_*`, `P_DESORDENES_*`, `P_INCIVILIDADES_*`, `EV_CONFIA_*`, `EVAL_*`, `PRESENCIA_CARABINEROS`, `ANTIG_SECTOR`, `COSTOS_MEDIDAS`, `P_ACCIONES_VECINOS_*`, `PRESENCIA_TRAFICO`, `PRESENCIA_ARMAS` | Valor entero como escala + bandera `__na85` + imputación mediana con indicador + escalado. **[HIPÓTESIS]** el orden numérico de los códigos es monótono en la escala Likert; verificar con el Libro de Códigos 2025. |
| **Binarias 0/1** | `com102`, `rph_proveedor`, `rph_desocupados`, `rph_inactivos`, `FILTRO_VEHIC`, `PCOS`, `P_DELITO_PRONOSTICO__*`, `MEDIDAS_*`, `ADOPTADAS_*`, `VECINOS_MEDIDAS_*`, `VECINOS_ADOPTADAS_*`, `SCREEN_P_VEHI_DETA__*`, `SCREEN_USO_VEHICULO__*` | Imputación constante `0` **con** indicador de nulo (el nulo es estructural: "no se preguntó"). Sin escalado. |
| **Nominales** | `enc_region`, `rph_parentesco`, `rph_sexo`, `rph_idgen`, `rph_orientacion_sexual`, `rph_pert_indigena`, `rph_lugar_nacimiento`, `rph_migracion`, `rph_nacionalidad`, `rph_estadocivil`, `rph_situacion_laboral_[a,b]`, `rph_categoria_ocupacional`, `rph_ciuo`, `rph_busqueda_empleo`, `rph_disponibilidad_trabajar`, `rph_razon_inactividad`, `IH_comparte_gastos`, `P_FUENTE_INFO_*`, `P_EXPOS_DELITO`, `P_MOD_ACTIVIDADES_*`, `EV_CONOCE_*`, `SCREEN_PROP_VEHICULO`, `CONOCE_DS`, `UTILIZO_DS`, `CONOCE_PAV_1`, `USARIA_PAV_1`, `DENUNCIO_TRAFICO`, `MOTIVO_NO_DENUNCIA`, `POSESION_ARMA` | `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)`; `NaN` → `"faltante"`. |
| **Alta cardinalidad** | `enc_rpc` (136 comunas) | `TargetEncoder` de scikit-learn (cross-fitting interno en `fit_transform`, ajustado solo en train). Ver ADR-03. |

**Regla de cierre:** toda columna candidata debe pertenecer a exactamente un tipo; el código afirma `unión(tipos) == columnas_finales` y `intersecciones == ∅`. Las columnas nuevas no tipadas abortan la ejecución.

### 3.4 Ingeniería de variables de hogar (pre-evento, legítima)

A partir del **archivo completo** (todas las filas, no solo Kish), agrupando por `idhogar`, **antes** de filtrar Kish:
- `hh_n_personas` = número de filas del hogar (verificado: rango 1–12+, moda 2).
- `hh_n_menores15` = número de integrantes con `rph_edad == 0` (verificado: `rph_edad = 0` solo ocurre en no-Kish, 26.777 filas).

Son agregados de composición del hogar (no usan `y`) → sin fuga. Se unen a la fila Kish por `idhogar`, que luego se descarta.

### ADR-03 — Codificación de la comuna con `TargetEncoder`

- **Contexto:** La comuna (136 niveles) captura heterogeneidad territorial del delito, pero el one-hot crea 136 columnas dispersas que degradan KNN/SVM y el árbol único.
- **Decisión:** `TargetEncoder` (scikit-learn ≥ 1.3), dentro del `Pipeline`, de modo que en CV se reajusta en cada fold de entrenamiento; su `fit_transform` usa cross-fitting interno, evitando que una fila vea su propio `y`.
- **Trade-offs:** Menor interpretabilidad que one-hot; riesgo de sobreajuste en comunas pequeñas (verificado: mín. 161, máx. 1.391 Kish/comuna), mitigado por el suavizado empírico-bayesiano del encoder. `enc_region` se mantiene en one-hot como nivel jerárquico superior.

### 3.5 Arquitectura del preprocesador (contrato `preprocessing.build_preprocessor`)

```
build_preprocessor(column_types: dict[str, list[str]]) -> ColumnTransformer
  ├─ "num" : Pipeline[ SimpleImputer(median, add_indicator=True) → StandardScaler ]
  ├─ "ord" : Pipeline[ SimpleImputer(median, add_indicator=True) → StandardScaler ]
  ├─ "bin" : SimpleImputer(constant=0, add_indicator=True)
  ├─ "nom" : Pipeline[ SimpleImputer(constant="faltante") → OneHotEncoder(...) ]
  └─ "rpc" : TargetEncoder(target_type="binary", random_state=SEED)
  remainder = "drop"   # cualquier columna no tipada se descarta y se reporta
```
- **Un único preprocesador para los 5 modelos**, encapsulado en `Pipeline([("prep", ...), ("clf", ...)])`. El escalado es inocuo para árboles y necesario para LR/SVM; usar uno solo simplifica la defensa oral y garantiza comparabilidad.
- **Invariante anti-fuga:** ningún `fit` fuera del `Pipeline`. `cross_validate`, `learning_curve` y `RandomizedSearchCV` reciben el `Pipeline` completo.

### ADR-04 — No usar factores de expansión en el entrenamiento

- **Contexto:** El Manual exige factores para **estimación inferencial poblacional**. El objetivo aquí es **predictivo** a nivel de hogar muestral.
- **Decisión:** Entrenar y evaluar **sin ponderar**. Usar `Fact_Hog_Com` solo en el EDA para reportar la prevalencia poblacional (21,91 %) junto a la muestral (18,63 %).
- **Trade-offs:** Las métricas describen el desempeño sobre la muestra, no sobre la población urbana; se declara como limitación. Ponderar el entrenamiento mezclaría dos mecanismos de reponderación (diseño + desbalance) difíciles de defender.

---

## 4. Diseño experimental y selección de modelos

### 4.1 Flujo

```mermaid
flowchart LR
  A[CSV crudo 160.378 filas] --> B[Agregados de hogar por idhogar]
  B --> C[Filtro Kish = 55.796]
  C --> D[Aserciones del objetivo]
  D --> E[Exclusión leakage 1.173 cols]
  E --> F[Mapeo códigos INE]
  F --> G[Split estratificado 80/20 SEED=42]
  G -->|train 44.636| H[StratifiedKFold 5: CV + umbral + learning curves + tuning]
  G -->|test 11.160 intocable| K[Evaluación final única]
  H --> I[Refit en train completo]
  I --> K
  K --> L[metrics.json + figuras]
```

### ADR-05 — Partición, validación cruzada y protocolo del test

- **Decisión:**
  - `train_test_split(test_size=0.20, stratify=y, random_state=42)` → ≈ 44.636 / 11.160 filas, ambos con 18,6 % positivos (tolerancia ± 0,2 pp, afirmada en código).
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sobre train para: estimación de desempeño, selección del umbral, curvas de aprendizaje y tuning.
  - El **test se usa una sola vez**, después de fijar hiperparámetros y umbral. Ninguna decisión se toma mirando el test.
- **Justificación:** 80/20 es la partición estándar recomendada en ayudantía; con 11.160 filas de test (~2.080 positivos) el error estándar de una proporción ≈ 0,4 pp, suficiente para comparar modelos. Cada fila es un hogar distinto (verificado) → no hay fuga entre integrantes del mismo hogar.
- **Trade-offs:** El split no respeta conglomerados geográficos (`Conglomerado`); vecinos de una misma UPM pueden quedar en train y test, inflando levemente el desempeño. Se declara como limitación; un `StratifiedGroupKFold` por `Conglomerado` queda como mejora futura.

### ADR-06 — Manejo del desbalance (≈ 4,4 : 1)

- **Decisión (doble mecanismo, sin remuestreo sintético):**
  1. `class_weight="balanced"` en LR, Árbol, RF y SVM; `class_weight="balanced"` en `HistGradientBoostingClassifier` (soportado en sklearn ≥ 1.2).
  2. **Umbral de decisión optimizado**: sobre las probabilidades *out-of-fold* (`cross_val_predict` en train) se elige `t* = argmax_t F1-macro(t)` con `t ∈ {0.05, 0.06, …, 0.95}`. Se reportan métricas de test a `t = 0.5` **y** a `t*`.
- **Justificación:** El desbalance es moderado, no extremo; SMOTE añadiría la dependencia `imbalanced-learn`, riesgo de fuga si se aplica fuera del fold y muestras sintéticas difíciles de defender sobre variables categóricas codificadas. La reponderación + umbral actúa sobre la función de pérdida y la regla de decisión, y es explicable desde primeros principios.
- **Métricas sensibles al desbalance:** F1-macro (rúbrica), ROC-AUC, **PR-AUC (average precision)** como complemento, recall de la clase 1, y comparación contra un `DummyClassifier(strategy="stratified")` y `"most_frequent"` (accuracy ingenua = 81,4 %, que debe citarse en el informe para contextualizar la accuracy).

### ADR-07 — Selección de 5 familias algorítmicas heterogéneas (sin Deep Learning)

Dependencia única de modelado: **scikit-learn** (sin `xgboost`/`lightgbm`/`catboost`, ausentes en el entorno, para minimizar el riesgo de "No se ejecuta").

| # | Familia | Estimador | Hiperparámetros base | Por qué es adecuado | Espacio de tuning (T14) |
|---|---|---|---|---|---|
| M1 | **Lineal regularizado** | `LogisticRegression` | `penalty="l2"`, `C=1.0`, `solver="lbfgs"`, `max_iter=2000`, `class_weight="balanced"` | Baseline interpretable (coeficientes ~ log-odds); calibrado por naturaleza; robusto en alta dimensión one-hot. | `C ∈ logspace(-3, 1, 9)` (GridSearch) |
| M2 | **Árbol único** | `DecisionTreeClassifier` | `max_depth=8`, `min_samples_leaf=50`, `class_weight="balanced"` | Reglas legibles; captura interacciones no lineales; referencia de varianza alta para contrastar con ensambles. | `max_depth ∈ {4..14}`, `min_samples_leaf ∈ {20,50,100,200}`, `criterion ∈ {gini, entropy}` |
| M3 | **Ensamble bagging** | `RandomForestClassifier` | `n_estimators=300`, `max_features="sqrt"`, `min_samples_leaf=5`, `class_weight="balanced_subsample"`, `n_jobs=-1` | Reduce la varianza del árbol por promediado y decorrelación; robusto a ruido y a escalas mixtas. | `n_estimators ∈ {200,400}`, `max_depth ∈ {None,12,20}`, `min_samples_leaf ∈ {1,5,20}`, `max_features ∈ {sqrt, 0.2}` |
| M4 | **Ensamble boosting** | `HistGradientBoostingClassifier` | `learning_rate=0.05`, `max_iter=500`, `max_leaf_nodes=31`, `l2_regularization=1.0`, `early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=30`, `class_weight="balanced"` | Estado del arte en datos tabulares; reduce sesgo secuencialmente; histogramas → rápido en CPU; maneja `NaN` nativamente; expone `train_score_`/`validation_score_` para la curva de entrenamiento exigida por la rúbrica. | `learning_rate ∈ {0.03,0.05,0.1}`, `max_leaf_nodes ∈ {15,31,63}`, `min_samples_leaf ∈ {20,50,100}`, `l2_regularization ∈ {0,1,5}` |
| M5 | **Márgenes (SVM)** | `CalibratedClassifierCV(LinearSVC(C=0.1, class_weight="balanced", dual="auto", max_iter=5000), method="sigmoid", cv=3)` | — | Maximiza el margen; objetivo de pérdida distinto (hinge) a M1, aporta heterogeneidad. La calibración Platt provee probabilidades para ROC-AUC y umbral. | `C ∈ {0.01, 0.03, 0.1, 0.3, 1}` |
| B0 | Baseline (no cuenta) | `DummyClassifier` (`stratified` y `most_frequent`) | — | Cota inferior de referencia. | — |

- **Descartes justificados:** `SVC` con kernel RBF → complejidad O(n²)–O(n³) con n ≈ 44.600 (decenas de minutos por fit, × 5 folds × tuning): prohibitivo. `KNeighborsClassifier` → inferencia O(n·d) y degradación por dimensionalidad (~400 columnas tras one-hot); puede añadirse como 6.º modelo opcional (`n_neighbors=51`, `weights="distance"`) si el presupuesto lo permite. `GaussianNB` → supuesto de independencia y gaussianidad violado por variables categóricas codificadas; opcional como 7.º.
- **Prohibido (CLAUDE.md):** `MLPClassifier`, PyTorch, TensorFlow/Keras. El código afirma que ningún estimador del catálogo pertenece a `sklearn.neural_network`.

### ADR-08 — Presupuesto computacional (CPU 12 hilos / 16 GB)

| Etapa | Configuración | Estimación objetivo |
|---|---|---|
| Carga CSV | `usecols` = candidatas + objetivo + A1 (aserción) + `idhogar`, `Kish`, `rph_edad`, `Fact_Hog_Com` | < 60 s, < 2 GB RAM pico |
| CV base | 5 modelos × 5 folds, `n_jobs=-1` en `cross_validate` (RF con `n_jobs=1` dentro para no sobre-suscribir) | < 5 min |
| Curvas de aprendizaje | `train_sizes = [0.1, 0.25, 0.5, 0.75, 1.0]`, `cv=StratifiedKFold(3)`, `scoring="f1_macro"` | < 5 min |
| Tuning | `RandomizedSearchCV(n_iter=20, cv=3, scoring="roc_auc")` para M2–M4; `GridSearchCV` para M1/M5 | < 10 min |
| **Total `Restart & Run All`** | | **≤ 25 min** (criterio de aceptación T20). Bandera `FAST_MODE` (`n_iter=5`, `cv=3`, RF 100 árboles) para depuración, **desactivada** en la entrega. |

Semilla global `SEED = 42` en todo `random_state`, `numpy` y particiones.

### ADR-09 — Criterio de selección del mejor modelo

1. **Primario:** ROC-AUC media en CV (independiente del umbral, robusta al desbalance).
2. **Secundario:** F1-macro en CV con umbral `t*`.
3. **Desempate / defensa:** PR-AUC, recall de clase 1, estabilidad (desv. estándar entre folds), tiempo de entrenamiento.
El modelo se elige **con métricas de CV**; el test solo **confirma**. Si el ranking en test difiere del de CV, se reporta y discute, sin re-seleccionar.

### 4.2 Interpretabilidad (soporte al análisis del informe)

- Importancia por permutación (`permutation_importance`, `n_repeats=5`, `scoring="roc_auc"`) del mejor modelo **sobre test**, a nivel de columna original (antes de la codificación).
- Coeficientes estandarizados de M1 (top ± 15) como contraste lineal.

---

## 5. Contrato de datos y visualizaciones

### 5.1 `results/metrics.json` — esquema exacto (JSON Schema draft 2020-12)

Reglas generales: claves en `snake_case`; números como `float` sin redondear (el Redactor redondea al presentar); toda métrica en `[0, 1]` salvo tiempos (segundos) y conteos; `model_id ∈ {"logreg","tree","rf","hgb","linsvm","dummy_stratified","dummy_majority"}` (+ `"knn"`, `"gnb"` si se añaden).

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ENUSC2025_VH_DMCS_metrics",
  "type": "object",
  "required": ["meta", "dataset", "leakage_audit", "split", "cv", "threshold", "test", "tuning", "best_model", "feature_importance", "figures"],
  "additionalProperties": false,
  "$defs": {
    "metric_block": {
      "type": "object",
      "required": ["accuracy", "precision", "recall", "f1_macro", "roc_auc", "pr_auc"],
      "properties": {
        "accuracy":  {"type": "number", "minimum": 0, "maximum": 1},
        "precision": {"type": "number", "minimum": 0, "maximum": 1, "description": "Clase positiva (y=1)"},
        "recall":    {"type": "number", "minimum": 0, "maximum": 1, "description": "Clase positiva (y=1)"},
        "f1_macro":  {"type": "number", "minimum": 0, "maximum": 1},
        "f1_pos":    {"type": "number", "minimum": 0, "maximum": 1},
        "roc_auc":   {"type": "number", "minimum": 0, "maximum": 1},
        "pr_auc":    {"type": "number", "minimum": 0, "maximum": 1},
        "precision_macro": {"type": "number", "minimum": 0, "maximum": 1},
        "recall_macro":    {"type": "number", "minimum": 0, "maximum": 1},
        "balanced_accuracy": {"type": "number", "minimum": 0, "maximum": 1}
      }
    },
    "confusion": {
      "type": "object",
      "required": ["tn", "fp", "fn", "tp"],
      "properties": {"tn": {"type": "integer"}, "fp": {"type": "integer"}, "fn": {"type": "integer"}, "tp": {"type": "integer"}}
    }
  },
  "properties": {
    "meta": {
      "type": "object",
      "required": ["generated_at", "seed", "fast_mode", "python_version", "library_versions", "runtime_seconds_total"],
      "properties": {
        "generated_at": {"type": "string", "format": "date-time"},
        "seed": {"type": "integer"},
        "fast_mode": {"type": "boolean", "description": "Debe ser false en la entrega"},
        "python_version": {"type": "string"},
        "library_versions": {"type": "object", "additionalProperties": {"type": "string"}},
        "hardware": {"type": "object", "properties": {"cpu_count": {"type": "integer"}, "ram_gb": {"type": "number"}}},
        "runtime_seconds_total": {"type": "number"}
      }
    },
    "dataset": {
      "type": "object",
      "required": ["n_rows_raw", "n_cols_raw", "n_rows_kish", "target_counts", "positive_rate", "positive_rate_weighted", "n_features_candidate", "n_features_final", "n_features_encoded", "dropped_redundant", "dropped_high_missing", "special_codes_counts"],
      "properties": {
        "n_rows_raw": {"type": "integer"},
        "n_cols_raw": {"type": "integer"},
        "n_rows_kish": {"type": "integer"},
        "target_counts": {"type": "object", "required": ["0", "1"], "properties": {"0": {"type": "integer"}, "1": {"type": "integer"}}},
        "positive_rate": {"type": "number"},
        "positive_rate_weighted": {"type": "number", "description": "Ponderada por Fact_Hog_Com (solo descriptivo)"},
        "target_reconstruction_match": {"type": "number", "description": "Fracción de filas donde OR(A1)==VH_DMCS; debe ser 1.0"},
        "n_features_candidate": {"type": "integer"},
        "n_features_final": {"type": "integer"},
        "n_features_encoded": {"type": "integer"},
        "column_types": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}},
        "dropped_redundant": {"type": "array", "items": {"type": "string"}},
        "dropped_high_missing": {"type": "array", "items": {"type": "string"}},
        "special_codes_counts": {"type": "object", "description": "{codigo: {n_celdas, n_columnas}} sobre columnas candidatas", "additionalProperties": {"type": "object"}}
      }
    },
    "leakage_audit": {
      "type": "object",
      "required": ["excluded_by_category", "n_excluded_total", "max_univariate_auc", "max_univariate_auc_feature", "auc_alarm_threshold"],
      "properties": {
        "excluded_by_category": {"type": "object", "additionalProperties": {"type": "object", "required": ["n", "columns"], "properties": {"n": {"type": "integer"}, "columns": {"type": "array", "items": {"type": "string"}}}}},
        "n_excluded_total": {"type": "integer"},
        "max_univariate_auc": {"type": "number"},
        "max_univariate_auc_feature": {"type": "string"},
        "auc_alarm_threshold": {"type": "number"},
        "top_univariate_auc": {"type": "array", "items": {"type": "object", "properties": {"feature": {"type": "string"}, "auc": {"type": "number"}}}}
      }
    },
    "split": {
      "type": "object",
      "required": ["test_size", "n_train", "n_test", "positive_rate_train", "positive_rate_test", "cv_scheme"],
      "properties": {
        "test_size": {"type": "number"}, "n_train": {"type": "integer"}, "n_test": {"type": "integer"},
        "positive_rate_train": {"type": "number"}, "positive_rate_test": {"type": "number"},
        "cv_scheme": {"type": "string", "description": "p. ej. 'StratifiedKFold(n_splits=5, shuffle=True, random_state=42)'"}
      }
    },
    "cv": {
      "type": "object",
      "description": "Clave = model_id. Métricas a umbral 0.5 por fold.",
      "additionalProperties": {
        "type": "object",
        "required": ["params", "folds", "mean", "std", "fit_time_mean_s"],
        "properties": {
          "params": {"type": "object"},
          "folds": {"type": "array", "items": {"$ref": "#/$defs/metric_block"}},
          "mean": {"$ref": "#/$defs/metric_block"},
          "std": {"$ref": "#/$defs/metric_block"},
          "fit_time_mean_s": {"type": "number"},
          "learning_curve": {
            "type": "object",
            "properties": {
              "train_sizes": {"type": "array", "items": {"type": "integer"}},
              "train_f1_macro_mean": {"type": "array", "items": {"type": "number"}},
              "train_f1_macro_std": {"type": "array", "items": {"type": "number"}},
              "val_f1_macro_mean": {"type": "array", "items": {"type": "number"}},
              "val_f1_macro_std": {"type": "array", "items": {"type": "number"}}
            }
          }
        }
      }
    },
    "threshold": {
      "type": "object",
      "description": "Clave = model_id. Umbral elegido sobre predicciones out-of-fold de train.",
      "additionalProperties": {
        "type": "object",
        "required": ["t_star", "oof_f1_macro_at_t_star", "oof_f1_macro_at_0_5"],
        "properties": {"t_star": {"type": "number"}, "oof_f1_macro_at_t_star": {"type": "number"}, "oof_f1_macro_at_0_5": {"type": "number"}}
      }
    },
    "test": {
      "type": "object",
      "description": "Clave = model_id. Evaluación única sobre test, modelos finales (tuned si aplica).",
      "additionalProperties": {
        "type": "object",
        "required": ["at_0_5", "at_t_star", "confusion_at_0_5", "confusion_at_t_star", "predict_time_s"],
        "properties": {
          "at_0_5": {"$ref": "#/$defs/metric_block"},
          "at_t_star": {"$ref": "#/$defs/metric_block"},
          "confusion_at_0_5": {"$ref": "#/$defs/confusion"},
          "confusion_at_t_star": {"$ref": "#/$defs/confusion"},
          "predict_time_s": {"type": "number"},
          "roc_curve_file": {"type": "string", "description": "Ruta a CSV con fpr,tpr,threshold"},
          "pr_curve_file": {"type": "string"}
        }
      }
    },
    "tuning": {
      "type": "object",
      "description": "Clave = model_id tuneado.",
      "additionalProperties": {
        "type": "object",
        "required": ["method", "n_candidates", "cv_folds", "scoring", "best_params", "best_cv_score", "baseline_cv_score", "search_time_s"],
        "properties": {
          "method": {"enum": ["GridSearchCV", "RandomizedSearchCV"]},
          "n_candidates": {"type": "integer"}, "cv_folds": {"type": "integer"}, "scoring": {"type": "string"},
          "best_params": {"type": "object"}, "best_cv_score": {"type": "number"}, "baseline_cv_score": {"type": "number"},
          "search_time_s": {"type": "number"}
        }
      }
    },
    "best_model": {
      "type": "object",
      "required": ["model_id", "selection_criterion", "cv_roc_auc_mean", "cv_f1_macro_mean_at_t_star", "ranking_cv", "ranking_test"],
      "properties": {
        "model_id": {"type": "string"},
        "selection_criterion": {"type": "string"},
        "cv_roc_auc_mean": {"type": "number"},
        "cv_f1_macro_mean_at_t_star": {"type": "number"},
        "ranking_cv": {"type": "array", "items": {"type": "string"}},
        "ranking_test": {"type": "array", "items": {"type": "string"}},
        "hgb_training_curve": {"type": "object", "properties": {"n_iter": {"type": "integer"}, "train_loss": {"type": "array", "items": {"type": "number"}}, "val_loss": {"type": "array", "items": {"type": "number"}}}}
      }
    },
    "feature_importance": {
      "type": "object",
      "required": ["model_id", "method", "items"],
      "properties": {
        "model_id": {"type": "string"},
        "method": {"type": "string"},
        "items": {"type": "array", "items": {"type": "object", "required": ["feature", "importance_mean", "importance_std"], "properties": {"feature": {"type": "string"}, "importance_mean": {"type": "number"}, "importance_std": {"type": "number"}}}},
        "logreg_top_coefficients": {"type": "array", "items": {"type": "object", "properties": {"feature": {"type": "string"}, "coef": {"type": "number"}}}},
        "sensitivity_without_adoptadas": {"type": "object", "properties": {"roc_auc_test": {"type": "number"}, "delta_roc_auc": {"type": "number"}}}
      }
    },
    "figures": {
      "type": "array",
      "items": {"type": "object", "required": ["id", "path", "caption"], "properties": {"id": {"type": "string"}, "path": {"type": "string"}, "caption": {"type": "string"}}}
    }
  }
}
```

**Contrato de interfaz (`reporting.py`):**
```
build_metrics(state: RunState) -> dict            # ensambla el documento
validate_metrics(doc: dict, schema: dict) -> None # falla si no cumple el esquema (validación manual de claves requeridas y rangos si no hay jsonschema)
write_metrics(doc: dict, path=Path("results/metrics.json")) -> None  # UTF-8, indent=2, ensure_ascii=False, NaN prohibido
```

### 5.2 Figuras obligatorias — `results/figures/` (PNG, **300 DPI**, `bbox_inches="tight"`)

Convenciones: títulos y ejes **en español**, leyendas visibles, tamaño base 6,5 × 4,5 in (ancho de columna A4 a 12 pt), paleta apta para daltonismo, misma asignación de color por `model_id` en todas las figuras, sin capturas de pantalla.

| ID | Archivo | Contenido | Criterio de rúbrica que cubre |
|---|---|---|---|
| F01 | `eda_01_target_distribution.png` | Barras de conteo de `VH_DMCS` (0/1) con % muestral y % ponderado anotados | EDA: distribución del objetivo y desbalance |
| F02 | `eda_02_missing_special_codes.png` | Top-30 columnas candidatas por % de `NaN` nativo + % de códigos `85/88/96/99` (barras apiladas horizontales) | EDA: valores faltantes y códigos especiales |
| F03 | `eda_03_correlation_matrix.png` | Matriz de correlación de Spearman entre las 25 variables con mayor \|ρ\| con `y` (+ fila de `y`), heatmap con diverging centrado en 0 | EDA: matriz de correlación |
| F04 | `eda_04_target_association.png` | Top-20 variables por AUC univariado / \|ρ\| con `y` (barras) | EDA: variables significativas |
| F05 | `eda_05_rate_by_region.png` | Tasa de victimización por región (barras ordenadas + línea de tasa nacional) | EDA: relaciones relevantes |
| F06 | `eda_06_rate_by_key_vars.png` | Panel 2×2: tasa de `y` por NSE, tramo de edad, frecuencia de incivilidades (`P_INCIVILIDADES_6`), tenencia de vehículo | EDA: relaciones relevantes |
| F07 | `train_01_learning_curves.png` | Panel 1×5 (o 2×3): F1-macro train vs validación vs tamaño de entrenamiento, banda ± 1 sd | "Gráficos de métricas durante el entrenamiento" |
| F08 | `train_02_hgb_loss_curve.png` | Log-loss de train y validación interna por iteración de HGB, marca de early stopping | "Gráficos de métricas durante el entrenamiento" |
| F09 | `train_03_cv_boxplots.png` | Boxplots por modelo de ROC-AUC y F1-macro en los 5 folds | Benchmarking con evidencia y estabilidad |
| F10 | `train_04_threshold_curves.png` | F1-macro OOF vs umbral por modelo, con `t*` marcado | Desbalance y decisión |
| F11 | `test_01_roc_curves.png` | Curvas ROC de los 5 modelos + diagonal, AUC en leyenda | AUC |
| F12 | `test_02_pr_curves.png` | Curvas Precision-Recall + línea base = prevalencia | Desbalance |
| F13 | `test_03_confusion_matrices.png` | Grilla 2×3 de matrices de confusión a `t*` (conteos + % por fila) | Matriz de confusión |
| F14 | `test_04_metrics_comparison.png` | Barras agrupadas: Accuracy, Precision, Recall, F1-macro, ROC-AUC por modelo (a `t*`), con baseline dummy como línea | Gráficos comparativos |
| F15 | `test_05_metrics_heatmap.png` | Heatmap modelo × métrica con valores anotados (test a `t*`) | Tabla/gráfico comparativo |
| F16 | `tune_01_before_after.png` | ROC-AUC CV base vs tuneado por modelo | Tuning |
| F17 | `interp_01_permutation_importance.png` | Top-20 importancias por permutación del mejor modelo (barras + error) | Análisis del mejor modelo |
| F18 | `interp_02_logreg_coefficients.png` | Top ± 15 coeficientes estandarizados de LR | Interpretación |
| F19 | `bench_01_fit_time.png` | Tiempo de entrenamiento medio por modelo (escala log) | Benchmarking eficiencia |
| F20 *(opc.)* | `test_06_calibration.png` | Curvas de calibración (reliability) | Profundidad del análisis |

### 5.3 Tablas derivadas — `results/tables/` (CSV UTF-8, `.` decimal)

`cv_summary.csv` (modelo × métrica media ± sd), `test_metrics_t05.csv`, `test_metrics_tstar.csv`, `tuning_summary.csv`, `leakage_summary.csv` (categoría, n, regla), `special_codes_summary.csv`, `roc_<model_id>.csv`, `pr_<model_id>.csv`. El Redactor las convierte a tablas LaTeX; nunca transcribe cifras a mano.

---

## 6. Riesgos y limitaciones (insumo para la Conclusión del informe)

1. Semántica de códigos `96` y orden de escalas Likert **no confirmados** con documentación oficial de la base anual (solo se dispone del manual interanual).
2. Causalidad inversa en medidas adoptadas (§2.4) → análisis de sensibilidad.
3. Dependencia espacial no modelada en el split (ADR-05).
4. Métricas no ponderadas → no son estimaciones poblacionales (ADR-04).
5. Techo de señal: el AUC univariado máximo (0,644) sugiere que el problema es intrínsecamente difícil; expectativas razonables de ROC-AUC multivariado deben fijarse **solo tras ejecutar** (prohibido anticipar cifras en el informe).

## 7. Referencias

[1] INE (2025). *Base de datos ENUSC 2025* [CSV]. URL en `docs/Tarea2_2026.pdf`, Referencias [1].
[2] INE (2026). *Manual de usuario y diccionario de variables de base de datos interanual ENUSC 2008–2025*. `docs/manual_enusc_2008_2025.pdf`.
[3] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
