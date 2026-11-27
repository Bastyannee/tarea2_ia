"""Genera las tablas LaTeX (booktabs) del informe a partir de results/metrics.json.

Única fuente numérica: results/metrics.json (+ report/data/eda_rates_f05_f06.csv,
producido por report/scripts/eda_rates.py con el mismo código y semilla del notebook).
Salida: report/tables/*.tex, incluidas con \\input desde sections/.
Formato: 4 decimales con coma decimal; enteros con punto de miles.

Uso (desde la raíz del repositorio):  python report/scripts/make_tables.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["logreg", "tree", "rf", "hgb", "linsvm"]
DUMMIES = ["dummy_majority", "dummy_stratified"]
NAME = {"logreg": "Regresión logística", "tree": "Árbol de decisión", "rf": "Random Forest",
        "hgb": "HGB", "linsvm": "SVM lineal calibrada",
        "dummy_majority": "Dummy (mayoritaria)", "dummy_stratified": "Dummy (estratificada)"}
METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
           ("f1_macro", "F1 macro"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def sgn4(x):
    return ("+" if x >= 0 else "$-$") + f4(abs(x))


def f2(x):
    return f"{x:.2f}".replace(".", ",")


def f1(x):
    return f"{x:.1f}".replace(".", ",")


def pct(x, d=1):
    return f"{100 * x:.{d}f}".replace(".", ",") + r"\,\%"


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def tex(s):
    return s.replace("_", r"\_")


def bold_best(values, fmt=f4, higher=True):
    best = max(values) if higher else min(values)
    return [rf"\textbf{{{fmt(v)}}}" if v == best else fmt(v) for v in values]


def write(name, body):
    (OUT / f"{name}.tex").write_text(body, encoding="utf-8")
    print("escrita", name)


def table(caption, label, colspec, header, rows, note=None, size=r"\small", x=False, sep=None):
    env = "tabularx" if x else "tabular"
    width = r"{\linewidth}" if x else ""
    lines = [r"\begin{table}[H]", r"  \centering", f"  \\caption{{{caption}}}", f"  \\label{{{label}}}",
             f"  {size}"] + ([f"  \\setlength{{\\tabcolsep}}{{{sep}}}"] if sep else []) + [
             f"  \\begin{{{env}}}{width}{{{colspec}}}", r"    \toprule", f"    {header} \\\\",
             r"    \midrule"]
    lines += [f"    {r}" if r.startswith("\\midrule") else f"    {r} \\\\" for r in rows]
    lines += [r"    \bottomrule", f"  \\end{{{env}}}"]
    if note:
        lines += [r"  \par\vspace{0.3em}", f"  \\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"]
    lines += [r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- CV (umbral 0,5)
cv = M["cv"]
rows = []
cols = {k: bold_best([cv[m]["mean"][k] for m in MODELS]) for k, _ in METRICS}
for i, m in enumerate(MODELS):
    rows.append(f"{NAME[m]} & " + " & ".join(cols[k][i] for k, _ in METRICS))
    rows.append(r"\quad{\footnotesize\color{gray}(d.e.)} & " +
                " & ".join(rf"{{\footnotesize\color{{gray}}{f4(cv[m]['std'][k])}}}" for k, _ in METRICS))
rows.append(r"\midrule")
for m in DUMMIES:
    rows.append(f"{NAME[m]} & " + " & ".join(f4(cv[m]["mean"][k]) for k, _ in METRICS))
write("tab_cv", table(
    "Desempeño en validación cruzada estratificada de 5 particiones sobre el entrenamiento "
    r"(\num{44636} viviendas), umbral 0,5: media y desviación estándar (d.e.) entre particiones. "
    "En negrita, el mejor valor entre los cinco modelos.",
    "tab:cv", "@{}l c c c c c c@{}",
    r"\textbf{Modelo} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & "
    r"\textbf{F1 macro} & \textbf{ROC-AUC} & \textbf{PR-AUC}", rows))

# ---------------------------------------------------------------- Tuning
tu = M["tuning"]
PRETTY = {"clf__C": "$C$", "clf__estimator__C": "$C$", "clf__min_samples_leaf": "min\\_samples\\_leaf",
          "clf__max_depth": "max\\_depth", "clf__criterion": "criterion",
          "clf__n_estimators": "n\\_estimators", "clf__max_features": "max\\_features",
          "clf__max_leaf_nodes": "max\\_leaf\\_nodes", "clf__learning_rate": "learning\\_rate",
          "clf__l2_regularization": "l2\\_regularization"}


def pval(v):
    if v is None:
        return "None"
    if isinstance(v, float):
        return f"{v:.4g}".replace(".", ",")
    return str(v)


rows = []
for m in MODELS:
    t = tu[m]
    params = "; ".join(f"{PRETTY.get(k, tex(k))} $=$ {pval(v)}" for k, v in t["best_params"].items())
    meth = "Grid" if t["method"] == "GridSearchCV" else "Random"
    rows.append(f"{NAME[m]} & {meth} ({t['n_candidates']}) & {f4(t['baseline_cv_score'])} & "
                f"{f4(t['best_cv_score'])} & {sgn4(t['best_cv_score'] - t['baseline_cv_score'])} & "
                f"{'Sí' if t['improved'] else 'No'} & {{\\footnotesize {params}}}")
write("tab_tuning", "\n".join([
    r"\begin{table}[H]", r"  \centering",
    r"  \caption{Ajuste de hiperparámetros: ROC-AUC media en validación cruzada interna de 3 particiones "
    r"de la configuración base y de la mejor encontrada (entre paréntesis, número de candidatos evaluados).}",
    r"  \label{tab:tuning}", r"  \footnotesize", r"  \setlength{\tabcolsep}{4pt}",
    r"  \begin{tabularx}{\linewidth}{@{}l l c c c c >{\raggedright\arraybackslash}X@{}}", r"    \toprule",
    r"    \textbf{Modelo} & \textbf{Método} & \textbf{Base} & \textbf{Ajustado} & $\boldsymbol{\Delta}$ & "
    r"\textbf{Adopt.} & \textbf{Mejores hiperparámetros} \\", r"    \midrule"]
    + [f"    {r} \\\\" for r in rows] + [r"    \bottomrule", r"  \end{tabularx}", r"\end{table}", ""]))

# CV de 5 particiones: base vs. ajustado
rows = []
for m in MODELS:
    b, a = cv[m]["base_config"]["mean"], cv[m]["mean"]
    rows.append(f"{NAME[m]} & {f4(b['roc_auc'])} & {f4(a['roc_auc'])} & {sgn4(a['roc_auc'] - b['roc_auc'])} & "
                f"{f4(b['f1_macro'])} & {f4(a['f1_macro'])} & {f4(b['pr_auc'])} & {f4(a['pr_auc'])}")
write("tab_tuning_cv5", table(
    "Efecto del ajuste en la validación cruzada de 5 particiones (umbral 0,5): configuración base "
    "frente a la configuración adoptada, evaluadas sobre las mismas particiones.",
    "tab:tuning_cv5", "@{}l c c c c c c c@{}",
    r"& \multicolumn{3}{c}{\textbf{ROC-AUC}} & \multicolumn{2}{c}{\textbf{F1 macro}} & "
    r"\multicolumn{2}{c}{\textbf{PR-AUC}} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}"
    r"    \textbf{Modelo} & Base & Ajust. & $\Delta$ & Base & Ajust. & Base & Ajust.", rows))

# ---------------------------------------------------------------- Umbral
th = M["threshold"]
rows = []
for m in MODELS:
    folds = pd.Series(cv[m]["f1_macro_folds_at_t_star"])
    rows.append(f"{NAME[m]} & {f2(th[m]['t_star'])} & {f4(th[m]['oof_f1_macro_at_0_5'])} & "
                f"{f4(th[m]['oof_f1_macro_at_t_star'])} & "
                f"{sgn4(th[m]['oof_f1_macro_at_t_star'] - th[m]['oof_f1_macro_at_0_5'])} & "
                f"{f4(folds.mean())} $\\pm$ {f4(folds.std(ddof=0))}")
write("tab_umbral", table(
    r"Umbral óptimo $t^{*}$ elegido sobre las probabilidades \emph{out-of-fold} del entrenamiento, "
    r"F1 macro a $t=0{,}5$ y a $t^{*}$, y F1 macro a $t^{*}$ por partición (media $\pm$ d.e.).",
    "tab:umbral", "@{}l c c c c c@{}",
    r"\textbf{Modelo} & $\boldsymbol{t^{*}}$ & \textbf{F1 OOF (0,5)} & \textbf{F1 OOF ($t^{*}$)} & "
    r"$\boldsymbol{\Delta}$ & \textbf{F1 por partición ($t^{*}$)}", rows))

# ---------------------------------------------------------------- Test
te = M["test"]
for key, lab, cap in [
    ("at_t_star", "tab:test_tstar",
     r"Métricas en el conjunto de prueba (\num{11160} viviendas) con el umbral óptimo $t^{*}$ de cada modelo (Tabla~\ref{tab:umbral}); los clasificadores de referencia usan 0,5. "
     r"ROC-AUC y PR-AUC no dependen del umbral. En negrita, el mejor valor entre los cinco modelos."),
    ("at_0_5", "tab:test_t05",
     r"Métricas en el conjunto de prueba con el umbral por defecto $t=0{,}5$. "
     r"En negrita, el mejor valor entre los cinco modelos.")]:
    rows = []
    cols = {k: bold_best([te[m][key][k] for m in MODELS]) for k, _ in METRICS}
    for i, m in enumerate(MODELS):
        rows.append(f"{NAME[m]} & " + " & ".join(cols[k][i] for k, _ in METRICS))
    rows.append(r"\midrule")
    for m in DUMMIES:
        rows.append(f"{NAME[m]} & " + " & ".join(f4(te[m][key][k]) for k, _ in METRICS))
    write(lab.split(":")[1].replace("test_", "tab_test_"), table(
        cap, lab, "@{}l c c c c c c@{}",
        r"\textbf{Modelo} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & "
        r"\textbf{F1 macro} & \textbf{ROC-AUC} & \textbf{PR-AUC}", rows))

# Matrices de confusión a 0,5 y t*
rows = []
for m in MODELS + ["dummy_majority"]:
    a, b = te[m]["confusion_at_0_5"], te[m]["confusion_at_t_star"]
    tag = f2(th[m]["t_star"])
    rows.append(f"{NAME[m]} & {miles(a['tn'])} & {miles(a['fp'])} & {miles(a['fn'])} & {miles(a['tp'])} & "
                f"{tag} & {miles(b['tn'])} & {miles(b['fp'])} & {miles(b['fn'])} & {miles(b['tp'])}")
write("tab_confusion", table(
    r"Matrices de confusión en el conjunto de prueba (\num{9081} no victimizadas y \num{2079} victimizadas) "
    r"con $t=0{,}5$ y con $t^{*}$: verdaderos negativos (VN), falsos positivos (FP), falsos negativos (FN) "
    r"y verdaderos positivos (VP).",
    "tab:confusion", "@{}l r r r r c r r r r@{}",
    r"& \multicolumn{4}{c}{\textbf{$t=0{,}5$}} & & \multicolumn{4}{c}{\textbf{$t^{*}$}} \\ "
    r"\cmidrule(lr){2-5}\cmidrule(l){7-10}"
    r"    \textbf{Modelo} & VN & FP & FN & VP & $t^{*}$ & VN & FP & FN & VP", rows))

# ---------------------------------------------------------------- Ranking
bm = M["best_model"]
pos_test = {m: i + 1 for i, m in enumerate(bm["ranking_test"])}
rows = []
for i, m in enumerate(bm["ranking_cv"]):
    rows.append(f"{i + 1} & {NAME[m]} & {f4(cv[m]['mean']['roc_auc'])} $\\pm$ {f4(cv[m]['std']['roc_auc'])} & "
                f"{f4(te[m]['at_t_star']['roc_auc'])} & {pos_test[m]} & {f4(te[m]['at_t_star']['f1_macro'])}")
write("tab_ranking", table(
    "Ranking según el criterio de selección (ROC-AUC media $\\pm$ d.e. en validación cruzada de 5 particiones), "
    "fijado antes de evaluar en prueba; ROC-AUC, posición y F1 macro con $t^{*}$ observados en el conjunto de prueba.",
    "tab:ranking", "@{}c l c c c c@{}",
    r"\textbf{Pos.} & \textbf{Modelo} & \textbf{AUC CV} & \textbf{AUC prueba} & "
    r"\textbf{Pos. prueba} & \textbf{F1 ($t^{*}$)}", rows, size=r"\footnotesize"))

# ---------------------------------------------------------------- Tiempos
rows = []
for m in MODELS:
    rows.append(f"{NAME[m]} & {f2(cv[m]['fit_time_mean_s'])} & {f2(te[m]['fit_time_full_train_s'])} & "
                f"{f2(te[m]['predict_time_s'])} & {f1(tu[m]['search_time_s'])}")
write("tab_tiempos", table(
    "Costo computacional (segundos, CPU de 12 hilos): ajuste medio por partición de validación cruzada, "
    "ajuste final sobre todo el entrenamiento, predicción de las \\num{11160} viviendas de prueba y "
    "búsqueda de hiperparámetros.",
    "tab:tiempos", "@{}l c c c c@{}",
    r"\textbf{Modelo} & \textbf{Ajuste CV} & \textbf{Ajuste final} & \textbf{Predicción} & \textbf{Búsqueda}",
    rows))

# ---------------------------------------------------------------- Importancias
fi = M["feature_importance"]
rows = [f"{i + 1} & \\code{{{it['feature']}}} & {f4(it['importance_mean'])} & {f4(it['importance_std'])}"
        for i, it in enumerate(fi["items"][:10])]
write("tab_permutacion", table(
    r"Las 10 variables con mayor importancia por permutación en HGB (caída media de ROC-AUC en prueba al "
    r"permutar la variable original, 5 repeticiones).",
    "tab:permutacion", "@{}c l c c@{}",
    r"\textbf{\#} & \textbf{Variable} & \textbf{Caída de ROC-AUC} & \textbf{d.e.}", rows))

coefs = fi["logreg_top_coefficients"]
pos = sorted([c for c in coefs if c["coef"] > 0], key=lambda c: -c["coef"])[:8]
neg = sorted([c for c in coefs if c["coef"] < 0], key=lambda c: c["coef"])[:8]
rows = []
for a, b in zip(pos, neg):
    rows.append(f"\\code{{{a['feature']}}} & {sgn4(a['coef'])} & \\code{{{b['feature']}}} & {sgn4(b['coef'])}")
write("tab_coeficientes", table(
    "Coeficientes de mayor magnitud de la regresión logística sobre las columnas codificadas "
    r"(numéricas y ordinales estandarizadas; binarias y \emph{one-hot} en escala 0/1; comuna como tasa suavizada entre 0 y 1). "
    r"El prefijo indica el bloque del \code{ColumnTransformer}; en las \emph{one-hot}, el sufijo es la categoría.",
    "tab:coeficientes", r"@{}>{\raggedright\arraybackslash}X r >{\raggedright\arraybackslash}X r@{}",
    r"\multicolumn{2}{c}{\textbf{Aumentan el riesgo}} & \multicolumn{2}{c}{\textbf{Disminuyen el riesgo}}",
    rows, size=r"\footnotesize", x=True))

# ---------------------------------------------------------------- Sensibilidad
s = fi["sensitivity_without_adoptadas"]
base_cv, base_te = cv["hgb"]["mean"]["roc_auc"], te["hgb"]["at_t_star"]
rows = [
    f"Con medidas adoptadas (218 var.) & {f4(base_cv)} & {f4(base_te['roc_auc'])} & "
    f"{f4(base_te['pr_auc'])} & {f2(th['hgb']['t_star'])} & {f4(base_te['f1_macro'])}",
    f"Sin medidas adoptadas ({218 - s['n_removed']} var.) & {f4(s['cv_roc_auc_mean'])} & "
    f"{f4(s['roc_auc_test'])} & {f4(s['pr_auc_test'])} & {f2(s['t_star'])} & {f4(s['f1_macro_test_at_t_star'])}",
    r"\midrule",
    f"$\\Delta$ (sin $-$ con) & {sgn4(s['delta_cv_roc_auc'])} & {sgn4(s['delta_roc_auc'])} & "
    f"{sgn4(s['delta_pr_auc'])} & & {sgn4(s['delta_f1_macro_at_t_star'])}"]
write("tab_sensibilidad", table(
    rf"Análisis de sensibilidad de HGB al excluir las {s['n_removed']} variables \code{{ADOPTADAS_*}} y "
    r"\code{VECINOS_ADOPTADAS_*}, con el mismo protocolo (validación cruzada, $t^{*}$ propio y una "
    r"única evaluación en prueba).",
    "tab:sensibilidad", r"@{}>{\raggedright\arraybackslash}X c c c c c@{}",
    r"\textbf{Configuración de HGB} & \textbf{AUC CV} & \textbf{AUC prueba} & \textbf{PR-AUC prueba} & "
    r"$\boldsymbol{t^{*}}$ & \textbf{F1 ($t^{*}$)}", rows, x=True))

# ---------------------------------------------------------------- EDA F05 / F06
eda = pd.read_csv(ROOT / "report" / "data" / "eda_rates_f05_f06.csv")
g = eda[eda.figura == "global"].iloc[0]
assert abs(g["rate"] - M["split"]["positive_rate_train"]) < 1e-9, "eda_rates no coincide con metrics.json"
assert int(g["n"]) == M["split"]["n_train"]

reg = eda[eda.figura == "F05"].sort_values("rate", ascending=False)
rows = [f"{r.nivel} & {miles(r.n)} & {pct(r.rate)} & [{pct(r.lo)}; {pct(r.hi)}]" for r in reg.itertuples()]
write("tab_eda_region", table(
    r"Tasa de victimización por región en el entrenamiento, con intervalo de confianza al 95\,\% de Wilson "
    r"(datos de la Figura~\ref{fig:eda05}).",
    "tab:eda_region", "@{}l r c c@{}",
    r"\textbf{Región} & \textbf{Viviendas} & \textbf{Tasa} & \textbf{IC 95\,\%}", rows, size=r"\footnotesize"))

LAB = {"rph_nse": "NSE (código)", "rph_edad": "Tramo de edad (código)",
       "P_INCIVILIDADES_6": r"\code{P_INCIVILIDADES_6} (código)", "FILTRO_VEHIC": "Tenencia de vehículo"}
ORDER = {"FILTRO_VEHIC": ["Sin vehículo", "Con vehículo"]}
rows = []
for var in ["rph_nse", "rph_edad", "P_INCIVILIDADES_6", "FILTRO_VEHIC"]:
    sub = eda[(eda.figura == "F06") & (eda.variable == var)].set_index("nivel")
    order = ORDER.get(var) or sorted([k for k in sub.index if k != "NS/NR"], key=int) + \
        (["NS/NR"] if "NS/NR" in sub.index else [])
    rows.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{LAB[var]}}}}}")
    for k in order:
        r = sub.loc[k]
        rows.append(f"\\quad {k} & {miles(r.n)} & {pct(r.rate)} & [{pct(r.lo)}; {pct(r.hi)}]")
write("tab_eda_keyvars", table(
    r"Tasa de victimización según variables clave en el entrenamiento, con intervalo de confianza al 95\,\% "
    r"de Wilson (datos de la Figura~\ref{fig:eda06}).",
    "tab:eda_keyvars", "@{}l r c c@{}",
    r"\textbf{Nivel} & \textbf{Viviendas} & \textbf{Tasa} & \textbf{IC 95\,\%}", rows, size=r"\footnotesize"))
