import numpy as np
import pandas as pd
import pytest

from retailiq_planning.optimize import best_uniform_policy, choose_policies, optimize_portfolios


def test_budget_solver_selects_an_optimal_mixed_policy():
    candidates = pd.DataFrame(
        [
            ("A", "fixed_mean", 0, 2, 12),
            ("A", "fixed_mean", 7, 6, 1),
            ("B", "fixed_mean", 0, 2, 12),
            ("B", "fixed_mean", 7, 5, 3),
        ],
        columns=["sku", "method", "safety_days", "average_on_hand_value", "scenario_cost"],
    )

    chosen, gap = choose_policies(candidates, 7)
    assert chosen.set_index("sku").safety_days.to_dict() == {"A": 0, "B": 7}
    assert chosen.average_on_hand_value.sum() == 7
    assert chosen.scenario_cost.sum() == 15
    assert gap == pytest.approx(0)
    assert best_uniform_policy(candidates, 7).scenario_cost.sum() == 24
    assert choose_policies(candidates, 3) == (None, None)


def test_holdout_demand_cannot_change_policy_selection():
    panel = pd.DataFrame(
        {"product_id": [1, 2], "sku": ["A", "B"], "lead_time_days": [3, 5], "cost_unit_price": [4, 10]}
    )
    start, split, days = 91, 182, 273
    day = np.arange(days)
    demand = pd.DataFrame({1: 2 + day % 7, 2: (day % 4) * 2})
    changed = demand.copy()
    changed.iloc[split:] *= 3

    original_run = optimize_portfolios(panel, demand, start, split)
    changed_run = optimize_portfolios(panel, changed, start, split)
    for original, rerun in zip(original_run[:3], changed_run[:3]):
        pd.testing.assert_frame_equal(original, rerun)
    assert original_run[4] == changed_run[4]

    holdout = original_run[3]
    changed_holdout = changed_run[3]
    baseline = holdout.loc[holdout.scenario.eq("base"), "demand_units"]
    increased = changed_holdout.loc[changed_holdout.scenario.eq("base"), "demand_units"]
    assert (increased == 3 * baseline).all()
    assert (holdout.skus == len(panel)).all()
    assert (holdout.demand_units == holdout.filled_units + holdout.lost_units).all()
