"""Resolución de la ruta del CSV, carga, agregados de hogar y filtro Kish (T03, ADR-02)."""
import os
import time
import tracemalloc
import urllib.request
import warnings
from pathlib import Path

import pandas as pd

from .config import (AUX_COLUMNS, CSV_SEP, DATA_ENV_VAR, DATA_FILENAME, DATA_RAW_PATH,
                     DATA_URL, DMCS_COMPONENTS, EXPECTED_N_KISH, EXPECTED_RAW_SHAPE,
                     TARGET, WEIGHT_COLUMN)
from .features import household_aggregates


def download_dataset(dest, url=DATA_URL, timeout=300):
    """Descarga el CSV público del INE a `dest` (archivo temporal + renombrado atómico).

    Solo se descarga un dato público; no se envía información del proyecto.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (python-urllib)"})
    print(f"Descargando ENUSC 2025 desde el INE -> {dest} ...")
    with urllib.request.urlopen(request, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    # Verificación mínima: la primera línea debe ser una cabecera separada por ';'.
    with open(tmp, encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
    if header.count(CSV_SEP) < 100:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("El archivo descargado no parece el CSV de la ENUSC (cabecera inesperada). "
                           f"Descárguelo manualmente desde {url}")
    tmp.replace(dest)
    return dest


def resolve_data_path(allow_download=True):
    """Ubica el CSV evaluando, en orden (ADR-02):

    1. la variable de entorno ENUSC_CSV;
    2. data/raw/enusc_2025.csv relativo al directorio de trabajo (el del notebook);
    3. enusc_2025.csv en el directorio de trabajo;
    4. si allow_download, descarga desde la URL oficial del INE hacia data/raw/.
    Si todo falla, el error indica dónde colocar el archivo y la URL.
    """
    candidates = []
    if os.environ.get(DATA_ENV_VAR):
        candidates.append(Path(os.environ[DATA_ENV_VAR]))
    candidates += [DATA_RAW_PATH, Path(DATA_FILENAME)]
    for path in candidates:
        if path.is_file():
            return path
    if allow_download:
        try:
            return download_dataset(DATA_RAW_PATH)
        except Exception as exc:  # red caída, URL movida, etc.
            raise FileNotFoundError(
                f"No se encontró el CSV y la descarga falló ({exc}). Coloque el archivo en "
                f"'{DATA_RAW_PATH}' (relativo al notebook) o defina {DATA_ENV_VAR}. URL: {DATA_URL}"
            ) from exc
    raise FileNotFoundError(
        f"No se encontró el CSV. Rutas probadas: {[str(p) for p in candidates]}. Coloque el archivo "
        f"en '{DATA_RAW_PATH}' (relativo al notebook), defina {DATA_ENV_VAR} o active "
        f"ALLOW_DOWNLOAD. URL oficial del INE: {DATA_URL}"
    )


def read_header(path):
    """Lee solo la cabecera del CSV (lista de nombres de columna)."""
    return pd.read_csv(path, sep=CSV_SEP, nrows=0).columns.tolist()


def load_enusc(path, candidate_columns):
    """Carga el CSV con `usecols` restringido, agrega por hogar y filtra Kish == 1.

    Se leen solo: candidatas + objetivo + 7 DMCS (para la aserción de
    reconstrucción) + auxiliares (idhogar, Kish, rph_edad, Fact_Hog_Com).
    Devuelve (df_kish, raw_info), donde raw_info registra dimensiones brutas,
    tiempo y pico de memoria de la carga.
    """
    header = read_header(path)
    wanted = list(dict.fromkeys(list(candidate_columns) + [TARGET] + DMCS_COMPONENTS + AUX_COLUMNS))
    missing = [c for c in wanted if c not in header]
    if missing:
        raise KeyError(f"El CSV no contiene columnas requeridas: {missing}")

    t0 = time.perf_counter()
    tracemalloc.start()
    df_all = pd.read_csv(path, sep=CSV_SEP, usecols=wanted, low_memory=False)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    load_seconds = time.perf_counter() - t0

    raw_info = {
        "n_rows_raw": int(len(df_all)),
        "n_cols_raw": int(len(header)),
        "n_cols_read": int(len(wanted)),
        "load_seconds": float(load_seconds),
        "load_peak_ram_gb": float(peak_bytes / 1024**3),
    }
    if (raw_info["n_rows_raw"], raw_info["n_cols_raw"]) != EXPECTED_RAW_SHAPE:
        warnings.warn(f"Dimensiones brutas {(raw_info['n_rows_raw'], raw_info['n_cols_raw'])} "
                      f"difieren de las verificadas {EXPECTED_RAW_SHAPE}.")

    # Agregados de hogar ANTES del filtro: usan a todos los integrantes, no solo al Kish.
    hh = household_aggregates(df_all)

    df_kish = df_all[df_all["Kish"] == 1].copy()
    if not df_kish["idhogar"].is_unique:
        raise AssertionError("Hay más de un informante Kish por idhogar.")
    df_kish = df_kish.join(hh, on="idhogar")
    # Factor de expansión: texto con coma decimal; solo se usa en el EDA descriptivo (ADR-04).
    df_kish[WEIGHT_COLUMN] = pd.to_numeric(
        df_kish[WEIGHT_COLUMN].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    df_kish = df_kish.reset_index(drop=True)

    raw_info["n_rows_kish"] = int(len(df_kish))
    raw_info["n_households_all"] = int(df_all["idhogar"].nunique())
    if raw_info["n_rows_kish"] != EXPECTED_N_KISH:
        warnings.warn(f"Filas Kish = {raw_info['n_rows_kish']} difiere de {EXPECTED_N_KISH}.")
    del df_all
    return df_kish, raw_info
