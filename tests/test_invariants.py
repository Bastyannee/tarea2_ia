"""Pruebas rápidas de invariantes (leakage, objetivo, códigos INE, partición)."""
import numpy as np
import pandas as pd
import pytest

from enusc import cleaning, config, features, io, leakage, preprocessing


def test_target_coding_rejects_errata_10():
    df = pd.DataFrame({config.TARGET: [0, 1, 10]})
    with pytest.raises(ValueError, match="solo los valores"):
        leakage.assert_target(df)


def test_target_rejects_nan():
    df = pd.DataFrame({config.TARGET: [0, 1, np.nan]})
    with pytest.raises(ValueError):
        leakage.assert_target(df)


def test_sentinel_mapping_by_type():
    X = pd.DataFrame({"P_INSEG_LUGARES_1": [1, 85, 88, 96, 99, 3],     # ordinal
                      "P_MOD_ACTIVIDADES_1": [1, 85, 88, 96, 99, 77],   # nominal
                      "MEDIDAS_PERRO": [0, 1, 96, 0, 1, 0],             # binaria
                      "enc_rpc": [1101, 13101, 5101, 8101, 9101, 16101]})
    types = features.assign_types(X.columns)
    out = cleaning.map_ine_codes(X, types)
    assert out["P_INSEG_LUGARES_1"].isna().tolist() == [False, True, True, True, True, False]
    assert out["P_INSEG_LUGARES_1__na85"].tolist() == [0, 1, 0, 0, 0, 0]
    nom = out["P_MOD_ACTIVIDADES_1"].tolist()
    assert nom[0] == "1" and nom[1] == config.NO_APLICA_LABEL and nom[5] == "77"
    assert all(pd.isna(v) for v in nom[2:5])
    assert out["MEDIDAS_PERRO"].isna().sum() == 1
    assert out["enc_rpc"].equals(X["enc_rpc"])          # NO_SENTINEL_MAP intacta


def test_untyped_column_raises():
    with pytest.raises(ValueError, match="sin tipo"):
        features.assign_types(["columna_inventada"])


def test_leakage_rules_by_name():
    assert leakage.leakage_category("RVI") == "A1"
    assert leakage.leakage_category("SCREEN_ROB_RVI") == "B"
    assert leakage.leakage_category("SCREEN_PROP_VEHICULO") is None
    assert leakage.leakage_category("SCREEN_USO_VEHICULO__1") is None
    assert leakage.leakage_category("DEN_DMCS") == "C"
    assert leakage.leakage_category("Fact_Hog_Com") == "G"


@pytest.fixture(scope="module")
def real_data():
    try:
        path = io.resolve_data_path(allow_download=False)
    except FileNotFoundError:
        pytest.skip("CSV real no disponible")
    keep, excluded = leakage.split_leakage(io.read_header(path))
    df, info = io.load_enusc(path, keep)
    return df, keep, excluded, info


def test_reconstruction_and_counts(real_data):
    df, keep, excluded, info = real_data
    assert leakage.assert_reconstruction(df) == 1.0
    assert {k: len(v) for k, v in excluded.items()} == config.EXPECTED_LEAKAGE_COUNTS
    assert len(keep) == 207 and len(df) == 55796 and df["idhogar"].is_unique


def test_no_leakage_columns(real_data):
    df, keep, _, _ = real_data
    X, _ = leakage.build_xy(df, keep)
    leakage.assert_no_leakage(X.columns)
    assert {"SCREEN_PROP_VEHICULO", "SCREEN_P_VEHI_DETA__1", "SCREEN_USO_VEHICULO__1"} <= set(X.columns)


def test_split_stratified(real_data):
    df, keep, _, _ = real_data
    X, y = leakage.build_xy(df, keep)
    _, _, y_tr, y_te = preprocessing.stratified_split(X, y)
    assert len(y_tr) == 44636 and len(y_te) == 11160
    assert abs(y_tr.mean() - y_te.mean()) <= 0.002


def test_no_neural_nets():
    from enusc import models
    types = {"num": ["IH_residencia_habitual"], "ord": [], "bin": [], "nom": [], "rpc": []}
    catalog = models.get_models(types)
    assert [m for m in catalog if m in models.MODEL_IDS] == models.MODEL_IDS
    for pipe in catalog.values():
        assert "neural_network" not in type(pipe.named_steps["clf"]).__module__
