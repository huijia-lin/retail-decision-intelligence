"""Evaluate the budget optimization on successive, non-overlapping holdouts."""

import pandas as pd

from .data import prepare_panel
from .inventory import SCENARIOS
from .optimize import optimize_portfolios


WINDOW_WEEKS = 13
WINDOW = pd.Timedelta(weeks=WINDOW_WEEKS)
DAY = pd.Timedelta(days=1)
FOLD_BUDGET = ["holdout_from", "budget_pct"]
COMPARISON_KEY = [*FOLD_BUDGET, "scenario"]


def holdout_starts(earliest_training_date, latest_holdout):
    """Anchor complete 13-week windows to the latest published holdout."""
    if latest_holdout.weekday() != 0:
        raise ValueError("The latest holdout must start on a Monday.")
    max_offset = (latest_holdout - earliest_training_date) // WINDOW - 2
    if max_offset < 0:
        raise ValueError("There is insufficient pre-holdout history.")
    return pd.date_range(end=latest_holdout, periods=max_offset + 1, freq=f"{WINDOW_WEEKS}W-MON")


def compare_folds(calibration, results):
    """Pair methods within the same observed demand, budget, and scenario."""
    scenarios = pd.DataFrame({"scenario": [scenario.name for scenario in SCENARIOS]})
    paired = calibration[FOLD_BUDGET].drop_duplicates().merge(scenarios, how="cross")
    measures = ["demand_units", "filled_units", "fill_rate_pct", "scenario_cost",
                "average_on_hand_value", "over_calibration_budget"]
    for portfolio in ("milp", "uniform"):
        data = results.loc[results.portfolio.eq(portfolio), [*COMPARISON_KEY, *measures]]
        paired = paired.merge(data.rename(columns={name: f"{portfolio}_{name}" for name in measures}),
                              on=COMPARISON_KEY, how="left", validate="one_to_one")

    both = paired.milp_demand_units.notna() & paired.uniform_demand_units.notna()
    if not paired.loc[both, "milp_demand_units"].eq(paired.loc[both, "uniform_demand_units"]).all():
        raise ValueError("Paired portfolios must be evaluated against the same demand.")
    paired["valid_pair"] = both
    paired["filled_change_units"] = paired.milp_filled_units - paired.uniform_filled_units
    paired["fill_change_pp"] = paired.milp_fill_rate_pct - paired.uniform_fill_rate_pct
    paired["cost_change"] = paired.milp_scenario_cost - paired.uniform_scenario_cost
    baseline_cost = paired.uniform_scenario_cost
    paired["cost_change_pct"] = 100 * paired.cost_change / baseline_cost.where(baseline_cost.gt(0))
    baseline_value = paired.uniform_average_on_hand_value
    paired["on_hand_value_change_pct"] = 100 * (
        paired.milp_average_on_hand_value - baseline_value
    ) / baseline_value.where(baseline_value.gt(0))
    paired["lower_cost"] = paired.cost_change.lt(-1e-8) & both
    paired["higher_fill"] = paired.fill_change_pp.gt(1e-8) & both
    paired["lower_cost_and_higher_fill"] = paired.lower_cost & paired.higher_fill
    return paired


def summarize_folds(paired):
    keys = ["budget_pct", "scenario"]
    summary = paired.groupby(keys, sort=False, as_index=False).agg(
        total_folds=("holdout_from", "size"),
        paired_folds=("valid_pair", "sum"),
        lower_cost_folds=("lower_cost", "sum"),
        higher_fill_folds=("higher_fill", "sum"),
        lower_cost_and_higher_fill_folds=("lower_cost_and_higher_fill", "sum"),
        mean_cost_change_pct=("cost_change_pct", "mean"),
        mean_fill_change_pp=("fill_change_pp", "mean"),
        min_fill_change_pp=("fill_change_pp", "min"),
        max_fill_change_pp=("fill_change_pp", "max"),
        mean_on_hand_value_change_pct=("on_hand_value_change_pct", "mean"),
        milp_over_cap_folds=("milp_over_calibration_budget", "sum"),
        uniform_over_cap_folds=("uniform_over_calibration_budget", "sum"),
    )

    totals = paired.loc[paired.valid_pair].groupby(keys, sort=False, as_index=False).agg(
        filled_change_units=("filled_change_units", "sum"), demand_units=("uniform_demand_units", "sum"),
        cost_change=("cost_change", "sum"), uniform_cost=("uniform_scenario_cost", "sum"),
    )
    totals["pooled_fill_change_pp"] = 100 * totals.filled_change_units / totals.demand_units.where(
        totals.demand_units.gt(0)
    )
    totals["pooled_cost_change_pct"] = 100 * totals.cost_change / totals.uniform_cost.where(totals.uniform_cost.gt(0))
    return summary.merge(totals[[*keys, "pooled_fill_change_pp", "pooled_cost_change_pct"]],
                         on=keys, how="left", validate="one_to_one")


def build_rolling_experiment(tables, sku_count, earliest_training_date, latest_holdout):
    windows, calibration_frames, assignment_frames, result_frames = [], [], [], []
    for holdout in holdout_starts(earliest_training_date, latest_holdout):
        start = holdout - 2 * WINDOW
        end = holdout + WINDOW - DAY
        fold = holdout.date().isoformat()
        panel, demand, stores, eligible = prepare_panel(tables, start, holdout, end, sku_count)
        _, budgets, assignments, results, reference = optimize_portfolios(panel, demand, WINDOW.days, 2 * WINDOW.days)
        windows.append({
            "train_from": start.date().isoformat(), "calibration_from": (holdout - WINDOW).date().isoformat(),
            "holdout_from": fold, "holdout_through": end.date().isoformat(), "physical_stores": stores,
            "eligible_skus": eligible, "selected_skus": len(panel), "reference_budget_value": reference,
        })
        for frames, frame in ((calibration_frames, budgets), (assignment_frames, assignments),
                              (result_frames, results)):
            frames.append(frame.assign(holdout_from=fold))

    calibration = pd.concat(calibration_frames, ignore_index=True)
    results = pd.concat(result_frames, ignore_index=True)
    paired = compare_folds(calibration, results)
    return {
        "folds": pd.DataFrame(windows),
        "budget_calibration": calibration,
        "policy_assignments": pd.concat(assignment_frames, ignore_index=True),
        "holdout_comparison": results,
        "paired_comparison": paired,
        "robustness_summary": summarize_folds(paired),
    }
