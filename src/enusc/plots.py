"""Figuras del proyecto a 300 DPI con etiquetas en español (§5.2).

Ninguna cifra se escribe a mano: todas las anotaciones se calculan a partir
de los datos que recibe cada función.
"""
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .config import (COLOR_NEUTRAL, COLOR_PRIMARY, COLOR_SECONDARY, DPI, FIG_DIR,
                     GRID_COLOR, MODEL_COLORS, MODEL_LABELS, REGION_NAMES, SPECIAL_CODES_REPORTED, SURFACE,
                     TEXT_PRIMARY, TEXT_SECONDARY)

# Paleta categórica fija (orden validado para daltonismo en pares adyacentes).
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Divergente azul <-> rojo con punto medio gris neutro (correlaciones centradas en 0).
DIVERGING = LinearSegmentedColormap.from_list("azul_gris_rojo", ["#184f95", "#2a78d6", "#f0efec", "#e34948", "#a32828"])
FIG_SIZE = (6.5, 4.5)


def setup_style():
    """Estilo común: superficie clara, ejes y grilla recesivos, tipografía legible."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID_COLOR, "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans", "text.color": TEXT_PRIMARY,
    })


def fmt_pct(x, decimals=1):
    """Porcentaje con coma decimal (convención en español): 0.1863 -> '18,6 %'."""
    return f"{100 * x:.{decimals}f}".replace(".", ",") + " %"


def fmt_num(x, decimals=0):
    """Número con separador de miles '.' y decimal ',' (convención en español)."""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def _show_in_notebook(fig):
    """Muestra la figura si se ejecuta dentro de Jupyter (salida visible para el equipo docente)."""
    try:
        from IPython import get_ipython
        from IPython.display import display
    except ImportError:
        return
    shell = get_ipython()
    if shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell":
        display(fig)


def save_figure(fig, fig_id, filename, caption, registry, fig_dir=FIG_DIR):
    """Guarda la figura a 300 DPI y la registra (id, ruta relativa, leyenda) para metrics.json."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    _show_in_notebook(fig)
    plt.close(fig)
    registry[:] = [f for f in registry if f["id"] != fig_id]
    registry.append({"id": fig_id, "path": path.as_posix(), "caption": caption})
    return path


def _rate_with_ci(y, groups):
    """Tasa de y=1 por grupo con intervalo de Wilson al 95 % (n, tasa, li, ls)."""
    df = pd.DataFrame({"y": np.asarray(y), "g": np.asarray(groups, dtype=object)})
    agg = df.groupby("g", sort=False)["y"].agg(["size", "mean"]).rename(columns={"size": "n", "mean": "rate"})
    z = 1.96
    n, p = agg["n"], agg["rate"]
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    agg["lo"], agg["hi"] = center - half, center + half
    return agg


# --------------------------------------------------------------------------
# EDA (T07): F01–F06
# --------------------------------------------------------------------------
def plot_target_distribution(y, weights, registry):
    """F01: conteo de VH_DMCS con prevalencia muestral y ponderada por Fact_Hog_Com."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=2)
    rate = counts[1] / counts.sum()
    rate_w = float(np.sum(np.asarray(weights) * y) / np.sum(weights))
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    labels = ["No victimizado (0)", "Victimizado (1)"]
    bars = ax.bar(labels, counts, color=[COLOR_NEUTRAL, COLOR_PRIMARY], width=0.55,
                  edgecolor=SURFACE, linewidth=2)
    for bar, c in zip(bars, counts):
        ax.annotate(f"{fmt_num(c)}\n({fmt_pct(c / counts.sum())})", (bar.get_x() + bar.get_width() / 2, c),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=TEXT_PRIMARY)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("Número de viviendas (informante Kish)")
    ax.set_title("Distribución de la variable objetivo VH_DMCS")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_num(v)))
    ax.text(0.98, 0.97, f"Prevalencia muestral: {fmt_pct(rate)}\n"
            f"Prevalencia ponderada (Fact_Hog_Com): {fmt_pct(rate_w)}\n"
            f"Razón de clases ≈ {fmt_num(counts[0] / counts[1], 1)} : 1",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=TEXT_SECONDARY)
    save_figure(fig, "F01", "eda_01_target_distribution.png",
                "Distribución de VH_DMCS en las viviendas Kish, con prevalencia muestral y ponderada.", registry)
    return {"positive_rate": float(rate), "positive_rate_weighted": rate_w}


def plot_missing_special_codes(code_table, n_rows, registry, top=30):
    """F02: top-30 columnas por % de NaN nativo + códigos 85/88/96/99 (barras apiladas)."""
    parts = ["nan_nativo"] + [c for c in SPECIAL_CODES_REPORTED if c != 77]
    share = code_table[parts] / n_rows
    order = share.sum(axis=1).sort_values(ascending=False).head(top).index[::-1]
    share = share.loc[order]
    labels = {"nan_nativo": "NaN nativo (salto)", 85: "85 · No aplica", 88: "88 · No sabe",
              96: "96 · Sin dato [hip.]", 99: "99 · No responde"}
    fig, ax = plt.subplots(figsize=(6.5, 7.5))
    left = np.zeros(len(share))
    for i, part in enumerate(parts):
        ax.barh(share.index, share[part], left=left, color=CATEGORICAL[i], label=labels[part],
                edgecolor=SURFACE, linewidth=0.8, height=0.75)
        left += share[part].values
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_pct(v, 0)))
    ax.set_xlabel("Porcentaje de viviendas")
    ax.set_title(f"Top-{top} variables candidatas por valores faltantes y códigos especiales", pad=42)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save_figure(fig, "F02", "eda_02_missing_special_codes.png",
                "Porcentaje de NaN nativos y de códigos especiales INE (85, 88, 96, 99) por variable candidata, "
                "antes del mapeo.", registry)


def numeric_view(X, column_types):
    """Vista numérica para correlaciones: num + ord + bin (las nominales no tienen orden)."""
    cols = column_types["num"] + column_types["ord"] + column_types["bin"]
    return X[cols].astype(float)


def spearman_with_target(X_num, y):
    """Correlación de Spearman de cada columna con y (pares completos)."""
    ranks_y = pd.Series(np.asarray(y), index=X_num.index).rank()
    out = {}
    for col in X_num.columns:
        mask = X_num[col].notna()
        if X_num.loc[mask, col].nunique() < 2:
            continue
        out[col] = np.corrcoef(X_num.loc[mask, col].rank(), ranks_y[mask])[0, 1]
    return pd.Series(out).sort_values(key=np.abs, ascending=False)


def plot_correlation_matrix(X_num, y, registry, top=25):
    """F03: matriz de Spearman entre las 25 variables con mayor |ρ| con y (+ y), sobre train."""
    rho_y = spearman_with_target(X_num, y)
    cols = rho_y.head(top).index.tolist()
    data = X_num[cols].copy()
    data.insert(0, "y (VH_DMCS)", np.asarray(y))
    corr = data.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=6.5)
    ax.spines[:].set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("ρ de Spearman")
    ax.set_title(f"Correlación de Spearman: top-{top} variables por |ρ| con el objetivo (train)")
    save_figure(fig, "F03", "eda_03_correlation_matrix.png",
                f"Matriz de correlación de Spearman entre y y las {top} variables con mayor |ρ| con y "
                "(conjunto de entrenamiento).", registry)
    return rho_y


def plot_target_association(auc_table, registry, top=20):
    """F04: top-20 variables por AUC univariado (cota superior por categoría) sobre train."""
    data = auc_table.sort_values("auc", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.barh(data["feature"], data["auc"] - 0.5, left=0.5, color=COLOR_PRIMARY, height=0.7,
            edgecolor=SURFACE, linewidth=0.8)
    for yi, v in enumerate(data["auc"]):
        ax.text(v + 0.002, yi, fmt_num(v, 3), va="center", fontsize=7.5, color=TEXT_SECONDARY)
    ax.set_xlim(0.5, max(0.70, data["auc"].max() + 0.03))
    ax.set_xlabel("AUC univariado (0,5 = sin poder discriminante)")
    ax.set_title(f"Top-{top} variables por asociación univariada con VH_DMCS (train)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=7.5)
    save_figure(fig, "F04", "eda_04_target_association.png",
                "AUC univariado de cada variable (orden por tasa de y por categoría) en el conjunto de "
                "entrenamiento; cota superior del poder discriminante individual.", registry)


def plot_rate_by_region(region, y, registry):
    """F05: tasa de victimización por región con IC 95 % y línea de tasa nacional (train)."""
    agg = _rate_with_ci(y, pd.Series(np.asarray(region)).map(REGION_NAMES)).sort_values("rate")
    overall = float(np.mean(y))
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ypos = np.arange(len(agg))
    ax.barh(ypos, agg["rate"], color=COLOR_PRIMARY, height=0.7, edgecolor=SURFACE, linewidth=0.8)
    ax.errorbar(agg["rate"], ypos, xerr=[agg["rate"] - agg["lo"], agg["hi"] - agg["rate"]],
                fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2)
    ax.axvline(overall, color=COLOR_SECONDARY, linewidth=2, linestyle="--",
               label=f"Tasa nacional (train): {fmt_pct(overall)}")
    ax.set_yticks(ypos, agg.index)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_pct(v, 0)))
    ax.set_xlabel("Viviendas victimizadas por DMCS (IC 95 % de Wilson)")
    ax.set_title("Tasa de victimización VH_DMCS por región (train)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save_figure(fig, "F05", "eda_05_rate_by_region.png",
                "Tasa de victimización del hogar por región con intervalos de confianza al 95 % "
                "(conjunto de entrenamiento).", registry)
    return agg


def plot_rate_by_key_vars(X, y, registry):
    """F06: panel 2×2 de la tasa de y por NSE, tramo de edad, incivilidades y vehículo (train)."""
    panels = [
        ("rph_nse", "NSE del informante (código INE)", None),
        ("rph_edad", "Tramo de edad del informante (código INE)", None),
        ("P_INCIVILIDADES_6", "Frecuencia de incivilidad P_INCIVILIDADES_6 (código INE)", None),
        ("FILTRO_VEHIC", "Tenencia de vehículo en el hogar", {0: "Sin vehículo", 1: "Con vehículo"}),
    ]
    overall = float(np.mean(y))
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.5), sharey=True)
    for ax, (col, label, names) in zip(axes.ravel(), panels):
        raw = pd.Series(X[col].values)
        keys = raw.map(lambda v: "NS/NR" if pd.isna(v) else (names[int(v)] if names else str(int(v))))
        agg = _rate_with_ci(y, keys)
        if names is None:
            numeric = sorted([k for k in agg.index if k != "NS/NR"], key=int)
        else:
            numeric = [v for v in names.values() if v in agg.index]  # orden del código (0, 1)
        order = numeric + (["NS/NR"] if "NS/NR" in agg.index else [])
        agg = agg.loc[order]
        xpos = np.arange(len(agg))
        colors = [COLOR_NEUTRAL if k == "NS/NR" else COLOR_PRIMARY for k in agg.index]
        ax.bar(xpos, agg["rate"], color=colors, width=0.65, edgecolor=SURFACE, linewidth=1.5)
        ax.errorbar(xpos, agg["rate"], yerr=[agg["rate"] - agg["lo"], agg["hi"] - agg["rate"]],
                    fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2)
        ax.axhline(overall, color=COLOR_SECONDARY, linewidth=1.5, linestyle="--")
        ax.set_xticks(xpos, agg.index, fontsize=8)
        ax.set_xlabel(label, fontsize=8.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_pct(v, 0)))
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Tasa de victimización")
    fig.suptitle("Tasa de victimización VH_DMCS según variables clave (train, IC 95 %)",
                 fontsize=11, fontweight="bold")
    fig.legend(handles=[plt.Line2D([], [], color=COLOR_SECONDARY, linestyle="--",
                                   label=f"Tasa global (train): {fmt_pct(overall)}")],
               loc="upper center", bbox_to_anchor=(0.5, 0.95))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_figure(fig, "F06", "eda_06_rate_by_key_vars.png",
                "Tasa de victimización por NSE, tramo de edad, frecuencia de incivilidades y tenencia de "
                "vehículo, con IC 95 % (conjunto de entrenamiento).", registry)


# --------------------------------------------------------------------------
# Entrenamiento, test, tuning e interpretabilidad (T11–T17): F07–F20
# --------------------------------------------------------------------------
def _label(mid):
    return MODEL_LABELS.get(mid, mid)


def plot_learning_curves(curves, registry):
    """F07: F1-macro de train y validación vs. tamaño de entrenamiento, banda ± 1 sd."""
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 6.0), sharey=True)
    for ax, (mid, lc) in zip(axes.ravel(), curves.items()):
        sizes = np.asarray(lc["train_sizes"])
        for key, color, name in [("train", COLOR_SECONDARY, "Entrenamiento"),
                                 ("val", COLOR_PRIMARY, "Validación")]:
            mean = np.asarray(lc[f"{key}_f1_macro_mean"])
            std = np.asarray(lc[f"{key}_f1_macro_std"])
            ax.plot(sizes, mean, color=color, linewidth=2, marker="o", markersize=4, label=name)
            ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
        ax.set_title(_label(mid), fontsize=9.5)
        ax.set_xlabel("Viviendas de entrenamiento", fontsize=8.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_num(v)))
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("F1-macro (umbral 0,5)")
    legend_ax = axes.ravel()[-1]
    legend_ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", title="Curva (media ± 1 sd, CV 3 folds)")
    fig.suptitle("Curvas de aprendizaje: F1-macro en entrenamiento y validación", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "F07", "train_01_learning_curves.png",
                "Curvas de aprendizaje de los cinco modelos (F1-macro, CV estratificada de 3 folds sobre "
                "train, banda ± 1 desviación estándar).", registry)


def plot_hgb_loss(curve, registry):
    """F08: log-loss de train y validación interna por iteración de HGB, con early stopping."""
    train = np.asarray(curve["train_loss"])
    val = np.asarray(curve["val_loss"])
    it = np.arange(len(train))
    best = int(np.argmin(val))
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.plot(it, train, color=COLOR_SECONDARY, linewidth=2, label="Entrenamiento")
    ax.plot(it, val, color=COLOR_PRIMARY, linewidth=2, label="Validación interna (10 %)")
    ax.axvline(best, color=TEXT_SECONDARY, linestyle=":", linewidth=1.5,
               label=f"Mínimo de validación (iteración {best})")
    ax.axvline(curve["n_iter"], color=COLOR_NEUTRAL, linestyle="--", linewidth=1.5,
               label=f"Detención temprana (n_iter_ = {curve['n_iter']})")
    ax.set_xlabel("Iteración de boosting (nº de árboles)")
    ax.set_ylabel("Log-loss ponderada (class_weight)")
    ax.set_title("Curva de pérdida de Gradient Boosting (HGB) durante el entrenamiento")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend()
    save_figure(fig, "F08", "train_02_hgb_loss_curve.png",
                "Log-loss de entrenamiento y de validación interna por iteración del modelo HGB final, "
                "con la iteración de detención temprana.", registry)


def plot_cv_boxplots(cv_results, model_ids, registry, dummy_id="dummy_stratified"):
    """F09: distribución por fold de ROC-AUC y F1-macro (CV 5 folds, umbral 0,5)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.5))
    for ax, metric, name in [(axes[0], "roc_auc", "ROC-AUC"), (axes[1], "f1_macro", "F1-macro (umbral 0,5)")]:
        data = [[f[metric] for f in cv_results[m]["folds"]] for m in model_ids]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": TEXT_PRIMARY})
        for patch, mid in zip(bp["boxes"], model_ids):
            patch.set_facecolor(MODEL_COLORS[mid])
            patch.set_edgecolor(TEXT_SECONDARY)
        for i, vals in enumerate(data, start=1):
            ax.scatter(np.full(len(vals), i), vals, s=12, color=TEXT_PRIMARY, zorder=3)
        if dummy_id in cv_results:
            ax.axhline(cv_results[dummy_id]["mean"][metric], color=COLOR_NEUTRAL, linestyle="--",
                       label=f"{_label(dummy_id)} (media)")
            ax.legend(loc="lower right")
        ax.set_xticks(range(1, len(model_ids) + 1), [_label(m) for m in model_ids], rotation=25,
                      ha="right", fontsize=8)
        ax.set_ylabel(name)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.suptitle("Estabilidad entre folds: validación cruzada estratificada de 5 folds (train)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "F09", "train_03_cv_boxplots.png",
                "Distribución de ROC-AUC y F1-macro en los 5 folds de validación cruzada para cada modelo.",
                registry)


def plot_threshold_curves(thresholds, model_ids, registry):
    """F10: F1-macro OOF vs. umbral para cada modelo, con t* marcado."""
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for mid in model_ids:
        th = thresholds[mid]
        ax.plot(th["curve_thresholds"], th["curve_f1_macro"], color=MODEL_COLORS[mid], linewidth=2,
                label=f"{_label(mid)} (t* = {fmt_num(th['t_star'], 2)})")
        ax.scatter([th["t_star"]], [th["oof_f1_macro_at_t_star"]], s=50, color=MODEL_COLORS[mid],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.axvline(0.5, color=COLOR_NEUTRAL, linestyle="--", linewidth=1.2, label="Umbral estándar 0,5")
    ax.set_xlabel("Umbral de decisión t")
    ax.set_ylabel("F1-macro (predicciones out-of-fold)")
    ax.set_title("Selección del umbral: F1-macro OOF en train según el umbral")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5)
    save_figure(fig, "F10", "train_04_threshold_curves.png",
                "F1-macro de las predicciones out-of-fold de train en función del umbral; el punto marca "
                "el umbral óptimo t* de cada modelo.", registry)


def plot_roc_curves(roc_tables, test_results, model_ids, registry):
    """F11: curvas ROC en test con el AUC en la leyenda."""
    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    for mid in model_ids:
        roc = roc_tables[mid]
        ax.plot(roc["fpr"], roc["tpr"], color=MODEL_COLORS[mid], linewidth=2,
                label=f"{_label(mid)} (AUC = {fmt_num(test_results[mid]['at_0_5']['roc_auc'], 3)})")
    ax.plot([0, 1], [0, 1], color=COLOR_NEUTRAL, linestyle="--", linewidth=1.2, label="Azar (AUC = 0,5)")
    ax.set_xlabel("Tasa de falsos positivos (1 − especificidad)")
    ax.set_ylabel("Tasa de verdaderos positivos (sensibilidad)")
    ax.set_title("Curvas ROC en el conjunto de test")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=7.5)
    save_figure(fig, "F11", "test_01_roc_curves.png",
                "Curvas ROC de los cinco modelos en el conjunto de test, con su área bajo la curva.", registry)


def plot_pr_curves(pr_tables, test_results, model_ids, prevalence, registry):
    """F12: curvas Precision-Recall en test con la prevalencia como línea base."""
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for mid in model_ids:
        pr = pr_tables[mid]
        ax.plot(pr["recall"], pr["precision"], color=MODEL_COLORS[mid], linewidth=2,
                label=f"{_label(mid)} (AP = {fmt_num(test_results[mid]['at_0_5']['pr_auc'], 3)})")
    ax.axhline(prevalence, color=COLOR_NEUTRAL, linestyle="--", linewidth=1.2,
               label=f"Línea base = prevalencia ({fmt_pct(prevalence)})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall (sensibilidad, clase victimizada)")
    ax.set_ylabel("Precision (clase victimizada)")
    ax.set_title("Curvas Precision-Recall en el conjunto de test")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=7.5)
    save_figure(fig, "F12", "test_02_pr_curves.png",
                "Curvas Precision-Recall en test; la línea discontinua es la precisión de un clasificador "
                "aleatorio (prevalencia).", registry)


def plot_confusion_matrices(test_results, thresholds, model_ids, registry):
    """F13: grilla 2×3 de matrices de confusión en test a t* (conteos + % por fila)."""
    cmap = LinearSegmentedColormap.from_list("azul", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 6.2))
    for ax, mid in zip(axes.ravel(), model_ids):
        c = test_results[mid]["confusion_at_t_star"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        share = mat / mat.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{fmt_num(mat[i, j])}\n({fmt_pct(share[i, j])})", ha="center", va="center",
                        fontsize=8.5, color="white" if share[i, j] > 0.55 else TEXT_PRIMARY)
        ax.set_xticks([0, 1], ["No vict. (0)", "Vict. (1)"], fontsize=8)
        ax.set_yticks([0, 1], ["No vict. (0)", "Vict. (1)"], fontsize=8)
        ax.set_xlabel("Predicción", fontsize=8.5)
        ax.set_ylabel("Real", fontsize=8.5)
        t = thresholds[mid]["t_star"]
        ax.set_title(f"{_label(mid)}\n(t* = {fmt_num(t, 2)})", fontsize=9)
        ax.spines[:].set_visible(False)
    for ax in axes.ravel()[len(model_ids):]:
        ax.axis("off")
    fig.suptitle("Matrices de confusión en test con el umbral óptimo t* (conteo y % por fila real)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "F13", "test_03_confusion_matrices.png",
                "Matrices de confusión en test al umbral t* elegido en train; los porcentajes son por fila "
                "(clase real).", registry)


TEST_METRICS_SHOWN = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                      ("f1_macro", "F1-macro"), ("roc_auc", "ROC-AUC")]


def plot_metrics_comparison(test_results, model_ids, registry, dummy_id="dummy_stratified"):
    """F14: barras agrupadas de 5 métricas en test (a t*) con el baseline dummy como referencia."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    n = len(model_ids)
    width = 0.8 / n
    x = np.arange(len(TEST_METRICS_SHOWN))
    for i, mid in enumerate(model_ids):
        vals = [test_results[mid]["at_t_star"][k] for k, _ in TEST_METRICS_SHOWN]
        ax.bar(x - 0.4 + width * (i + 0.5), vals, width=width, color=MODEL_COLORS[mid],
               edgecolor=SURFACE, linewidth=1, label=_label(mid))
    if dummy_id in test_results:
        for xi, (k, _) in zip(x, TEST_METRICS_SHOWN):
            ax.hlines(test_results[dummy_id]["at_t_star"][k], xi - 0.42, xi + 0.42, color=TEXT_PRIMARY,
                      linestyle="--", linewidth=1.3)
        ax.plot([], [], color=TEXT_PRIMARY, linestyle="--", label=_label(dummy_id))
    ax.set_xticks(x, [name for _, name in TEST_METRICS_SHOWN])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Valor en test (umbral t*)")
    ax.set_title("Comparación de métricas en test con umbral óptimo t*")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    save_figure(fig, "F14", "test_04_metrics_comparison.png",
                "Accuracy, Precision y Recall (clase victimizada), F1-macro y ROC-AUC de cada modelo en test "
                "a su umbral t*; la línea discontinua es el clasificador dummy estratificado.", registry)


def plot_metrics_heatmap(test_results, model_ids, registry):
    """F15: tabla de calor modelo × métrica (test a t*) con valores anotados."""
    metrics = TEST_METRICS_SHOWN + [("pr_auc", "PR-AUC"), ("balanced_accuracy", "Bal. accuracy")]
    mat = np.array([[test_results[m]["at_t_star"][k] for k, _ in metrics] for m in model_ids])
    cmap = LinearSegmentedColormap.from_list("azul_seq", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(model_ids) + 1.6))
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, fmt_num(mat[i, j], 3), ha="center", va="center", fontsize=8.5,
                    color="white" if mat[i, j] > 0.6 else TEXT_PRIMARY)
    ax.set_xticks(range(len(metrics)), [name for _, name in metrics], fontsize=8.5)
    ax.set_yticks(range(len(model_ids)), [_label(m) for m in model_ids], fontsize=8.5)
    ax.spines[:].set_visible(False)
    ax.set_title("Métricas en test con umbral óptimo t* (modelo × métrica)")
    save_figure(fig, "F15", "test_05_metrics_heatmap.png",
                "Resumen de métricas en test a umbral t* para todos los modelos, incluidos los baselines.",
                registry)


def plot_tuning(tuning, model_ids, registry):
    """F16: ROC-AUC (CV 3 folds) de la configuración base vs. la mejor tuneada."""
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    x = np.arange(len(model_ids))
    base = [tuning[m]["baseline_cv_score"] for m in model_ids]
    best = [tuning[m]["best_cv_score"] for m in model_ids]
    ax.bar(x - 0.2, base, width=0.4, color=COLOR_NEUTRAL, edgecolor=SURFACE, label="Base (ADR-07)")
    ax.bar(x + 0.2, best, width=0.4, color=COLOR_PRIMARY, edgecolor=SURFACE, label="Mejor candidato")
    for xi, b, t in zip(x, base, best):
        ax.text(xi + 0.2, t + 0.003, ("+" if t >= b else "") + fmt_num(t - b, 3), ha="center",
                va="bottom", fontsize=7.5, color=TEXT_SECONDARY)
    low = min(base + best)
    ax.set_ylim(max(0.5, low - 0.03), max(base + best) + 0.02)
    ax.set_xticks(x, [_label(m) for m in model_ids], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("ROC-AUC media (CV 3 folds, train)")
    ax.set_title("Tuning de hiperparámetros: configuración base vs. mejor candidato")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save_figure(fig, "F16", "tune_01_before_after.png",
                "ROC-AUC de validación cruzada (3 folds) antes y después del tuning; el número indica la "
                "diferencia.", registry)


def plot_permutation_importance(table, model_id, registry, top=20):
    """F17: top-20 importancias por permutación (caída de ROC-AUC en test)."""
    data = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.barh(data["feature"], data["importance_mean"], xerr=data["importance_std"], color=COLOR_PRIMARY,
            edgecolor=SURFACE, height=0.7, error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 2})
    ax.set_xlabel("Caída media de ROC-AUC al permutar la variable (± 1 sd)")
    ax.set_title(f"Importancia por permutación — {_label(model_id)} (test)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=7.5)
    save_figure(fig, "F17", "interp_01_permutation_importance.png",
                f"Top-{top} variables originales por importancia de permutación del mejor modelo "
                f"({_label(model_id)}) en test.", registry)


def plot_logreg_coefficients(table, registry):
    """F18: top ± 15 coeficientes de la regresión logística (rojo aumenta, azul reduce el riesgo)."""
    data = table.iloc[::-1]
    colors = ["#e34948" if c > 0 else "#2a78d6" for c in data["coef"]]
    fig, ax = plt.subplots(figsize=(6.5, 7.0))
    ax.barh(data["feature"], data["coef"], color=colors, edgecolor=SURFACE, height=0.7)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_xlabel("Coeficiente (log-odds; numéricas y ordinales estandarizadas)")
    ax.set_title("Regresión logística: coeficientes de mayor magnitud")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.legend(handles=[matplotlib.patches.Patch(color="#e34948", label="Aumenta la probabilidad de y = 1"),
                       matplotlib.patches.Patch(color="#2a78d6", label="Reduce la probabilidad de y = 1")],
              loc="lower right", fontsize=7.5)
    save_figure(fig, "F18", "interp_02_logreg_coefficients.png",
                "Los 15 coeficientes más positivos y los 15 más negativos de la regresión logística sobre las "
                "variables codificadas.", registry)


def plot_fit_time(cv_results, model_ids, registry):
    """F19: tiempo medio de entrenamiento por fold (escala logarítmica)."""
    times = [cv_results[m]["fit_time_mean_s"] for m in model_ids]
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    x = np.arange(len(model_ids))
    ax.bar(x, times, color=[MODEL_COLORS[m] for m in model_ids], edgecolor=SURFACE, width=0.6)
    for xi, t in zip(x, times):
        ax.text(xi, t * 1.08, f"{fmt_num(t, 1)} s", ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yscale("log")
    ax.set_xticks(x, [_label(m) for m in model_ids], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Segundos por ajuste (escala log)")
    ax.set_title("Costo computacional: tiempo medio de entrenamiento por fold (CV 5 folds)")
    ax.yaxis.grid(True, which="major")
    ax.set_axisbelow(True)
    save_figure(fig, "F19", "bench_01_fit_time.png",
                "Tiempo medio de ajuste por fold (incluye el preprocesamiento) de cada modelo; un núcleo por "
                "ajuste en paralelo.", registry)


def plot_calibration(probas, y_test, model_ids, registry, bins=10):
    """F20 (opcional): curvas de calibración (fiabilidad) en test."""
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    for mid in model_ids:
        frac, mean_pred = calibration_curve(y_test, probas[mid], n_bins=bins, strategy="quantile")
        ax.plot(mean_pred, frac, color=MODEL_COLORS[mid], linewidth=2, marker="o", markersize=4,
                label=_label(mid))
    ax.plot([0, 1], [0, 1], color=COLOR_NEUTRAL, linestyle="--", label="Calibración perfecta")
    ax.set_xlabel("Probabilidad media predicha (decil)")
    ax.set_ylabel("Fracción observada de victimizados")
    ax.set_title("Curvas de calibración en test")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5)
    save_figure(fig, "F20", "test_06_calibration.png",
                "Curvas de calibración en test (deciles de probabilidad predicha); class_weight='balanced' "
                "desplaza las probabilidades hacia arriba.", registry)
