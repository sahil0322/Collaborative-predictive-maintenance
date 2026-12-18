"""FR03 / PRD Section 6: simulated site fleets with heterogeneity levels and data scarcity.

A *site* is a group of engines that share a data owner. The fleet definition depends only on engine IDs,
the seed and the config, so the same seed always reproduces the same fleet.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

LEVEL_CODE = {"H0": 0, "H1": 1, "H2": 2}


def catalog_from_data(data: dict) -> dict:
    """engine IDs and lengths per subset (no sensor values needed to build a fleet)."""
    cat = {}
    for sub, sd in data.items():
        lens = sd.train.groupby("engine_id")["cycle"].max()
        cat[sub] = {"train": sorted(lens.index.tolist()), "train_len": lens.to_dict(),
                    "test": sorted(sd.test["engine_id"].unique().tolist())}
    return cat


def _largest_remainder(total: int, shares: np.ndarray) -> np.ndarray:
    raw = total * shares / shares.sum()
    base = np.floor(raw).astype(int)
    rem = total - base.sum()
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:rem]] += 1
    return base


@dataclass
class Fleet:
    level: str
    seed: int
    n_sites: int
    subsets: list
    site_train: list          # per site: engine IDs in a seeded order (scarcity keeps a prefix)
    site_val: list
    site_test: list
    targets: list
    min_engines: int
    val_cuts: dict = field(default_factory=dict)   # engine_id -> list of cut cycles
    site_subset_counts: list = field(default_factory=list)

    def kept(self, frac: float) -> list:
        """Training engines kept per site; scarcity applies to target sites only (nested prefixes)."""
        out = []
        for s, eng in enumerate(self.site_train):
            if s in self.targets and frac < 1.0:
                n = max(self.min_engines, int(np.floor(len(eng) * frac + 0.5)))
                out.append(list(eng[:min(n, len(eng))]))
            else:
                out.append(list(eng))
        return out

    def engine_site(self) -> dict:
        m = {}
        for kind in (self.site_train, self.site_val, self.site_test):
            for s, eng in enumerate(kind):
                for e in eng:
                    m[e] = s
        return m

    def to_json(self) -> dict:
        return {"level": self.level, "seed": self.seed, "n_sites": self.n_sites, "subsets": self.subsets,
                "targets": self.targets, "site_train": self.site_train, "site_val": self.site_val,
                "site_test": self.site_test, "val_cuts": {k: [int(c) for c in v] for k, v in self.val_cuts.items()},
                "site_subset_counts": self.site_subset_counts}

    def save(self, directory: str | Path) -> Path:
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        f = p / f"fleet_{self.level}_seed{self.seed}.json"
        f.write_text(json.dumps(self.to_json()))
        return f


def _site_counts(cfg_f: dict, level: str) -> list:
    sizes, K = cfg_f["site_sizes"], cfg_f["n_sites"]
    if len(sizes) != K:
        raise ValueError("site_sizes must have n_sites entries")
    counts = []
    for s, n in enumerate(sizes):
        if level == "H0":
            counts.append({"FD001": n})
        elif level == "H1":
            n2 = int(np.floor(n * cfg_f["h1_fd002_share"][s] + 0.5))
            counts.append({"FD001": n - n2, "FD002": n2})
        elif level == "H2":
            counts.append({cfg_f["h2_site_subset"][s]: n})
        else:
            raise ValueError(f"Unknown heterogeneity level {level}")
    return counts


def build_fleet(cfg: dict, catalog: dict, level: str, seed: int) -> Fleet:
    f = cfg["fleet"]
    rng = np.random.default_rng([seed, LEVEL_CODE[level]])
    counts = _site_counts(f, level)
    subsets = sorted({sub for c in counts for sub, n in c.items() if n > 0})
    K = f["n_sites"]
    site_train = [[] for _ in range(K)]
    site_val = [[] for _ in range(K)]
    site_test = [[] for _ in range(K)]
    for sub in subsets:
        ids = list(catalog[sub]["train"])
        rng.shuffle(ids)
        n_val = int(np.floor(len(ids) * f["val_fraction"] + 0.5))
        val_pool, train_pool = ids[:n_val], ids[n_val:]
        need = sum(c.get(sub, 0) for c in counts)
        if need > len(train_pool):
            raise ValueError(f"Level {level}: {need} {sub} training engines requested, only {len(train_pool)} available")
        pos = 0
        for s in range(K):
            n = counts[s].get(sub, 0)
            site_train[s] += train_pool[pos:pos + n]
            pos += n
        test_pool = list(catalog[sub]["test"])
        rng.shuffle(test_pool)
        share = np.array([counts[s].get(sub, 0) for s in range(K)], dtype=float)
        for pool, dest in ((val_pool, site_val), (test_pool, site_test)):
            alloc = _largest_remainder(len(pool), share)
            p = 0
            for s in range(K):
                dest[s] += pool[p:p + alloc[s]]
                p += alloc[s]
    for s in range(K):
        site_train[s] = [site_train[s][i] for i in rng.permutation(len(site_train[s]))]
    lens = {}
    for sub in subsets:
        lens.update(catalog[sub]["train_len"])
    cuts = {}
    for eng in sorted(e for s in site_val for e in s):
        T = lens[eng]
        lo = min(f["min_cut_cycle"], T - 1)
        pool = np.arange(lo, T)
        cuts[eng] = sorted(rng.choice(pool, size=min(f["val_cuts_per_engine"], len(pool)), replace=False).tolist())
    return Fleet(level, seed, K, subsets, site_train, site_val, site_test, list(f["target_sites"]),
                 f["min_engines"], cuts, counts)
