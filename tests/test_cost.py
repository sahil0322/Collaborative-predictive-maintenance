import numpy as np
from src.maintenance.cost_model import (CostParams, outcome_cost, predictive_trigger, predictive, perfect_knowledge,
                                        run_to_failure, fixed_schedule)
from src.maintenance.decision_engine import priority_level, maintenance_window

P = CostParams()


def test_costs_non_negative_and_failure_dearer():
    for T in (130, 200):
        for rc in (None, 10, T - 1, T):
            c, _ = outcome_cost(T, rc, P)
            assert c >= 0
    assert run_to_failure(150, P)[0] > perfect_knowledge(150, P)[0]


def test_perfect_predictions_match_perfect_knowledge_reference():
    for T in (128, 200, 300):
        true_rul = np.arange(T - 1, -1, -1, dtype=float)     # prediction at cycle t is exactly T - t
        assert predictive(true_rul, T, h=1, p=P, persistence=1) == perfect_knowledge(T, P)


def test_trigger_uses_persistence_and_only_history():
    pred = np.array([100, 5, 100, 5, 5, 5, 100.0])
    assert predictive_trigger(pred, 10, 1) == 2
    assert predictive_trigger(pred, 10, 3) == 6        # first time three consecutive cycles are <= h
    assert predictive_trigger(np.full(5, 50.0), 10, 1) is None


def test_fixed_schedule_and_failure_outcomes():
    assert fixed_schedule(100, 80, P)[1] == "preventive" and fixed_schedule(100, 120, P)[1] == "failure"


def test_priority_levels_and_windows():
    assert [priority_level(x) for x in (0, 20, 21, 50, 51, 100, 101)] == ["Critical", "Critical", "High", "High", "Medium", "Medium", "Low"]
    assert maintenance_window(10) == (0, 10) and maintenance_window(60, 15) == (45, 60)
