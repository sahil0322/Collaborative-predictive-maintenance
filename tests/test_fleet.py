import numpy as np
from src.data.fleet import build_fleet


def test_same_seed_same_fleet(cfg, catalog):
    a, b = build_fleet(cfg, catalog, "H1", 3), build_fleet(cfg, catalog, "H1", 3)
    assert a.to_json() == b.to_json()
    assert a.to_json() != build_fleet(cfg, catalog, "H1", 4).to_json()


def test_no_overlap_between_sites_or_roles(cfg, catalog):
    for lv in ("H0", "H1", "H2"):
        f = build_fleet(cfg, catalog, lv, 2)
        tr = [e for s in f.site_train for e in s]
        va = [e for s in f.site_val for e in s]
        te = [e for s in f.site_test for e in s]
        assert len(tr) == len(set(tr)) and len(va) == len(set(va)) and len(te) == len(set(te))
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        assert [len(s) for s in f.site_train] == cfg["fleet"]["site_sizes"]


def test_heterogeneity_levels_composition(cfg, catalog):
    h0, h2 = build_fleet(cfg, catalog, "H0", 0), build_fleet(cfg, catalog, "H2", 0)
    assert all(e.startswith("FD001") for s in h0.site_train for e in s)
    for s, sub in enumerate(cfg["fleet"]["h2_site_subset"]):
        assert all(e.startswith(sub) for e in h2.site_train[s])
        assert all(e.startswith(sub) for e in h2.site_test[s] + h2.site_val[s] + [])


def test_scarcity_keeps_at_least_two_and_is_nested(cfg, catalog):
    f = build_fleet(cfg, catalog, "H1", 0)
    prev = None
    for frac in (1.0, 0.5, 0.25, 0.1):
        k = f.kept(frac)
        for s in range(f.n_sites):
            assert len(k[s]) >= 2
            if s not in f.targets:
                assert k[s] == f.site_train[s]
        if prev:
            assert all(set(k[s]) <= set(prev[s]) for s in range(f.n_sites))
        prev = k
    assert f.kept(0.1)[f.targets[0]].__len__() == 2


def test_validation_fraction_and_cuts(cfg, catalog):
    f = build_fleet(cfg, catalog, "H1", 0)
    nval = sum(len(s) for s in f.site_val)
    assert abs(nval - 0.2 * (100 + 260)) <= 2
    for e, cuts in f.val_cuts.items():
        T = catalog["FD001" if e.startswith("FD001") else "FD002"]["train_len"][e]
        assert all(cfg["fleet"]["min_cut_cycle"] <= c < T for c in cuts)
