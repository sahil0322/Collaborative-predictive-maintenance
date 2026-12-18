import numpy as np, pandas as pd, pytest
from src.data.loader import load_subset, DataValidationError, COLUMNS, validation_report
from src.data.preprocessing import add_rul
from tests.conftest import RAW


def test_fd001_dimensions(data):
    sd = data["FD001"]
    assert sd.train["engine_id"].nunique() == 100 and sd.test["engine_id"].nunique() == 100
    assert len(COLUMNS) == 26 and len(sd.test_rul) == 100
    assert "FD001" in validation_report(sd)


def test_fd002_dimensions(data):
    assert data["FD002"].train["engine_id"].nunique() == 260 and data["FD002"].test["engine_id"].nunique() == 259


def test_no_missing_and_unique_ids(data):
    for sd in data.values():
        assert not sd.train.isna().any().any() and not sd.test.isna().any().any()
        assert set(sd.train["engine_id"]).isdisjoint(set(sd.test["engine_id"]))


def test_cycles_strictly_increasing(data):
    for sd in data.values():
        for df in (sd.train, sd.test):
            d = df.groupby("engine_id")["cycle"].diff().dropna()
            assert (d == 1).all()


def test_rul_is_last_cycle_minus_current(data):
    t = add_rul(data["FD001"].train, cap=125)
    last = t.groupby("engine_id")["cycle"].transform("max")
    assert (t["rul"] == last - t["cycle"]).all()
    assert (t["rul_capped"] <= 125).all() and t["rul_capped"].max() == 125


def test_malformed_file_raises_clear_error(tmp_path):
    for n in ("train", "test"):
        (tmp_path / f"{n}_FD001.txt").write_text("1 1 0.1 0.2\n1 2 0.1 0.2\n")
    (tmp_path / "RUL_FD001.txt").write_text("10\n")
    with pytest.raises(DataValidationError, match="columns"):
        load_subset(tmp_path, "FD001")
    with pytest.raises(DataValidationError, match="Missing file"):
        load_subset(tmp_path / "nowhere", "FD001")
