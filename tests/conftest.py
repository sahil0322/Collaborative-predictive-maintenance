import copy, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.data.loader import load_all  # noqa: E402
from src.data.fleet import catalog_from_data, build_fleet  # noqa: E402

RAW = ROOT / "data" / "raw"


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def data():
    if not (RAW / "train_FD001.txt").exists():
        pytest.skip("C-MAPSS raw data not present in data/raw")
    return load_all(RAW, ["FD001", "FD002"])


@pytest.fixture(scope="session")
def catalog(data):
    return catalog_from_data(data)


@pytest.fixture(scope="session")
def fleet_h1(cfg, catalog):
    return build_fleet(cfg, catalog, "H1", 0)
