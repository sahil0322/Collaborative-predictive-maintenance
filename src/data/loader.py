"""FR01: load and validate NASA C-MAPSS files."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

OPS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + OPS + SENSORS  # 26 columns


class DataValidationError(ValueError):
    """Raised with a message naming the file and column/engine that is wrong."""


@dataclass
class SubsetData:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series  # official RUL at last observed cycle, indexed by engine_id


def _read_table(path: Path, ncols: int) -> pd.DataFrame:
    if not path.exists():
        raise DataValidationError(f"Missing file: {path}")
    try:
        df = pd.read_csv(path, sep=r"\s+", header=None)
    except Exception as exc:  # noqa: BLE001
        raise DataValidationError(f"Could not parse {path.name}: {exc}") from exc
    if df.shape[1] != ncols:
        raise DataValidationError(f"{path.name} has {df.shape[1]} columns, expected {ncols}")
    return df


def validate_frame(df: pd.DataFrame, name: str) -> None:
    if df.isna().any().any():
        col = df.columns[df.isna().any()][0]
        raise DataValidationError(f"{name}: missing values in column '{col}'")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise DataValidationError(f"{name}: infinite values present")
    for eng, g in df.groupby("unit"):
        c = g["cycle"].to_numpy()
        if c[0] != 1 or (np.diff(c) != 1).any():
            raise DataValidationError(f"{name}: cycles for engine {eng} are not 1..n strictly increasing")


def load_subset(raw_dir: str | Path, subset: str) -> SubsetData:
    raw = Path(raw_dir)
    frames = {}
    for kind in ("train", "test"):
        df = _read_table(raw / f"{kind}_{subset}.txt", len(COLUMNS))
        df.columns = COLUMNS
        df["unit"] = df["unit"].astype(int)
        df["cycle"] = df["cycle"].astype(int)
        validate_frame(df, f"{kind}_{subset}")
        df.insert(0, "subset", subset)
        # test engines get a distinct prefix: train and test files both number engines from 1
        tag = "" if kind == "train" else "T"
        df.insert(0, "engine_id", [f"{subset}_{tag}{u:03d}" for u in df["unit"]])
        frames[kind] = df
    rul = _read_table(raw / f"RUL_{subset}.txt", 1).iloc[:, 0].astype(float)
    units = sorted(frames["test"]["unit"].unique())
    if len(rul) != len(units):
        raise DataValidationError(f"RUL_{subset}.txt has {len(rul)} rows but test file has {len(units)} engines")
    rul.index = [f"{subset}_T{u:03d}" for u in units]
    return SubsetData(subset, frames["train"], frames["test"], rul)


def load_all(raw_dir: str | Path, subsets: list[str]) -> dict[str, SubsetData]:
    return {s: load_subset(raw_dir, s) for s in subsets}


def validation_report(sd: SubsetData) -> str:
    lines = [f"== {sd.name} =="]
    for kind, df in (("train", sd.train), ("test", sd.test)):
        n = df["engine_id"].nunique()
        L = df.groupby("engine_id")["cycle"].max()
        lines.append(f"{kind}: {n} engines, {len(df)} rows, {df.shape[1] - 2} data cols (+ids), "
                     f"cycles/engine min {L.min()} mean {L.mean():.1f} max {L.max()}")
    const = [c for c in SENSORS if sd.train[c].std() < 1e-8]
    lines.append(f"constant sensors (raw): {const}")
    lines.append(f"official test RUL: min {sd.test_rul.min():.0f} mean {sd.test_rul.mean():.1f} max {sd.test_rul.max():.0f}")
    return "\n".join(lines)
