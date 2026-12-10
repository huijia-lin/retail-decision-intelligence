import pandas as pd
import pytest

from retailiq_planning.rolling import WINDOW, compare_folds, holdout_starts, summarize_folds


def test_holdouts_are_aligned_backwards_from_the_latest_start():
    earliest = pd.Timestamp("2017-01-01")
    latest = pd.Timestamp("2019-09-30")
    starts = holdout_starts(earliest, latest)

    assert len(starts) == 10
    assert starts[0] - 2 * WINDOW == pd.Timestamp("2017-01-02")
    assert starts[-1] == latest
    assert (starts[1:] - starts[:-1] == WINDOW).all()
    with pytest.raises(ValueError, match="insufficient"):
        holdout_starts(latest - WINDOW, latest)


def test_summary_retains_infeasible_folds_and_uses_paired_differences():
    calibration = pd.DataFrame(
        {"holdout_from": ["2019-04-01", "2019-07-01", "2019-09-30"], "budget_pct": [80, 80, 80]}
    )
    results = pd.DataFrame(
        [
            ("2019-04-01", 80, "base", "milp", 100, 80, 80, 80, 25, True),
            ("2019-04-01", 80, "base", "uniform", 100, 75, 75, 100, 20, False),
            ("2019-07-01", 80, "base", "milp", 300, 240, 80, 350, 25, False),
            ("2019-07-01", 80, "base", "uniform", 300, 255, 85, 300, 20, False),
            ("2019-09-30", 80, "base", "milp", 100, 99, 99, 10, 15, False),
        ],
        columns=[
            "holdout_from", "budget_pct", "scenario", "portfolio", "demand_units", "filled_units",
            "fill_rate_pct", "scenario_cost", "average_on_hand_value", "over_calibration_budget",
        ],
    )

    summary = summarize_folds(compare_folds(calibration, results))
    base = summary.loc[summary.scenario.eq("base")].iloc[0]
    assert base.total_folds == 3
    assert base.paired_folds == 2
    assert base.lower_cost_and_higher_fill_folds == 1
    assert base.mean_fill_change_pp == 0
    assert base.mean_cost_change_pct == pytest.approx((-20 + 100 * 50 / 300) / 2)
    assert base.pooled_cost_change_pct == 7.5
    assert base.pooled_fill_change_pp == -2.5
    assert base.mean_on_hand_value_change_pct == 25
    assert base.milp_over_cap_folds == 1
    assert base.uniform_over_cap_folds == 0

    results.loc[results.portfolio.eq("uniform"), "demand_units"] = 95
    with pytest.raises(ValueError, match="same demand"):
        compare_folds(calibration, results)
