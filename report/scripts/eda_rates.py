"""Exporta las tasas exactas (con IC 95 % de Wilson) detrás de las figuras F05 y F06.

Reproduce, con el mismo código de src/enusc y la misma semilla, la carga, la
recodificación INE y la partición estratificada del notebook, y aplica la misma
función `_rate_with_ci` que dibuja F05/F06 sobre el conjunto de entrenamiento.
No modifica results/: escribe report/data/eda_rates_f05_f06.csv.

Uso (desde la raíz del repositorio):  python report/scripts/eda_rates.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from enusc.cleaning import *      # noqa: E402,F401,F403
from enusc.config import *        # noqa: E402,F401,F403
from enusc.evaluation import *    # noqa: E402,F401,F403
from enusc.features import *      # noqa: E402,F401,F403
from enusc.io import *            # noqa: E402,F401,F403
from enusc.leakage import *       # noqa: E402,F401,F403
from enusc.preprocessing import stratified_split  # noqa: E402
from enusc.plots import REGION_NAMES, _rate_with_ci  # noqa: E402

data_path = resolve_data_path(allow_download=False)
header = read_header(data_path)
keep, _ = split_leakage(header)
df_kish, _ = load_enusc(data_path, keep)
assert_target(df_kish)
X_raw, y = build_xy(df_kish, keep + ["hh_n_personas", "hh_n_menores15"])
X_clean, _ = drop_redundant(X_raw)
X_mapped = map_ine_codes(X_clean, assign_types(X_clean.columns))
X_train, X_test, y_train, y_test = stratified_split(X_mapped, y)
assert len(X_train) == 44636 and len(X_test) == 11160, "La partición no coincide con metrics.json"

rows = []
reg = _rate_with_ci(y_train, pd.Series(np.asarray(X_train["enc_region"])).map(REGION_NAMES))
for k, r in reg.sort_values("rate", ascending=False).iterrows():
    rows.append({"figura": "F05", "variable": "enc_region", "nivel": k, **r.to_dict()})
for col, names in [("rph_nse", None), ("rph_edad", None), ("P_INCIVILIDADES_6", None),
                   ("FILTRO_VEHIC", {0: "Sin vehículo", 1: "Con vehículo"})]:
    raw = pd.Series(X_train[col].values)
    keys = raw.map(lambda v: "NS/NR" if pd.isna(v) else (names[int(v)] if names else str(int(v))))
    for k, r in _rate_with_ci(y_train, keys).iterrows():
        rows.append({"figura": "F06", "variable": col, "nivel": k, **r.to_dict()})
rows.append({"figura": "global", "variable": "train", "nivel": "total", "n": len(y_train),
             "rate": float(np.mean(y_train)), "lo": np.nan, "hi": np.nan})

out = ROOT / "report" / "data" / "eda_rates_f05_f06.csv"
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).to_string())
