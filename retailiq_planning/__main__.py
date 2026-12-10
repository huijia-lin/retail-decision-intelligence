"""Run the pooled-SKU forecast backtest or budget-constrained inventory experiment."""

import argparse
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from RetailIQ_Analysis import load_tables
from .data import prepare_panel
from .forecast import BUFFER_QUANTILE, METHODS, REVIEW_DAYS, calibrate_buffers, predict
from .inventory import HOLDING_RATE, SHORTAGE_PENALTY, SCENARIOS, scale_demand, simulate
from .optimize import BUDGET_MULTIPLIERS, REFERENCE_POLICY, SAFETY_DAYS, optimize_portfolios
from .purchasing import BUDGET_TIERS, SAFETY_DAYS as PURCHASE_SAFETY_DAYS, build_purchase_experiment
from .rolling import WINDOW_WEEKS, build_rolling_experiment


START = pd.Timestamp("2019-04-01")
SPLIT = pd.Timestamp("2019-09-30")
END = pd.Timestamp("2019-12-29")
CALIBRATION_START = pd.Timestamp("2019-07-01")
EARLIEST_TRAINING_DATE = pd.Timestamp("2017-01-02")


def build_experiment(panel, demand):
    split = (SPLIT - START).days
    first_calibration = (CALIBRATION_START - START).days
    forecast_rows, inventory_rows, selection_rows = [], [], []
    for row in panel.itertuples(index=False):
        series = demand[row.product_id].to_numpy()
        lead_days = int(row.lead_time_days)
        horizon = lead_days + REVIEW_DAYS
        fixed = float(series[:split].mean())
        buffers, calibration_count = calibrate_buffers(series, split, horizon, first_calibration)
        initial_stock = ceil(fixed * horizon + buffers["fixed_mean"])
        selection_rows.append({
            "sku": row.sku, "train_sales_units": row.train_units, "active_train_weeks": row.active_weeks,
            "lead_time_days": lead_days, "protection_days": horizon,
            "calibration_windows": calibration_count, "initial_on_hand_units": initial_stock,
            "unit_cost_proxy": row.cost_unit_price,
            **{f"buffer_{method}": buffers[method] for method in METHODS},
        })
        reviews = {method: {} for method in METHODS}
        for origin in range(split, len(series), REVIEW_DAYS):
            predictions = predict(series, origin, horizon, fixed)
            for method, value in predictions.items():
                reviews[method][origin - split] = value
            if origin + horizon <= len(series):
                forecast_rows.append({
                    "sku": row.sku, "review_date": demand.index[origin].date(),
                    "window_end": demand.index[origin + horizon - 1].date(),
                    "protection_days": horizon, "actual": int(series[origin:origin + horizon].sum()),
                    **predictions,
                })
        for scenario in SCENARIOS:
            test = scale_demand(series[split:], scenario.demand_multiplier)
            for buffer_mode in ("calibrated", "common"):
                for method, forecast in reviews.items():
                    buffer = buffers[method if buffer_mode == "calibrated" else "fixed_mean"]
                    targets = {day: value + buffer for day, value in forecast.items()}
                    measures = simulate(test, targets, initial_stock,
                                        lead_days + scenario.extra_lead_days, row.cost_unit_price)
                    inventory_rows.append({"scenario": scenario.name, "buffer_mode": buffer_mode,
                                           "method": method, "sku": row.sku, **measures})
    return pd.DataFrame(selection_rows), pd.DataFrame(forecast_rows), pd.DataFrame(inventory_rows)


def forecast_scores(predictions):
    total = predictions.actual.sum()
    scores = []
    for method in METHODS:
        error = predictions[method] - predictions.actual
        scores.append({
            "method": method, "windows": len(predictions), "mae_units": error.abs().mean(),
            "wape_pct": 100 * error.abs().sum() / total, "bias_pct": 100 * error.sum() / total,
        })
    return pd.DataFrame(scores).sort_values("mae_units", ignore_index=True)


def inventory_scores(inventory, days):
    totals = inventory.drop(columns="sku").groupby(["scenario", "buffer_mode", "method"], sort=False, as_index=False).sum()
    totals["fill_rate_pct"] = 100 * totals.filled_units / totals.demand_units
    totals["mean_portfolio_on_hand_units"] = totals.on_hand_unit_days / days
    return totals


def load_inputs(data, out, manifest_path):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if out.is_relative_to(data.resolve()):
        raise ValueError("Output must be outside the source data directory.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_tables, hashes = load_tables(data)
    if hashes != manifest["sha256"]:
        raise ValueError("Input hashes do not match the pinned retail dataset.")
    metadata = {
        "source": manifest["source"], "revision": manifest["revision"], "input_sha256": hashes,
        "sales_channel": "in_store", "selection_minimum_active_weeks": 20,
        "review_days": REVIEW_DAYS,
        "annual_holding_cost_as_share_of_unit_cost": HOLDING_RATE,
        "shortage_penalty_as_share_of_unit_cost": SHORTAGE_PENALTY,
        "initial_in_transit": 0,
        "scenario_semantics": "Pooled stock per SKU. Observed gross unit sales drive baseline demand. "
        "Forecasts use the same observed history across scenarios. Delays are unannounced and unmet units are lost.",
        "scenarios": [asdict(scenario) for scenario in SCENARIOS],
    }
    return out, data_tables, metadata


def load_experiment(data, out, sku_count, manifest_path):
    out, data_tables, metadata = load_inputs(data, out, manifest_path)
    panel, demand, physical_stores, eligible_skus = prepare_panel(data_tables, START, SPLIT, END, sku_count)
    metadata.update(
        selected_skus=len(panel), eligible_skus=eligible_skus, physical_stores=physical_stores,
        train_from=str(START.date()), calibration_from=str(CALIBRATION_START.date()),
        holdout_from=str(SPLIT.date()), holdout_through=str(END.date()),
    )
    return out, panel, demand, metadata


def write_results(out, frames, metadata):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".planning-", dir=out.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        for filename, frame in frames.items():
            frame.to_csv(stage / f"{filename}.csv", index=False, float_format="%.6f")
        (stage / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)


def run(data, out, sku_count, manifest_path):
    out, panel, demand, metadata = load_experiment(data, out, sku_count, manifest_path)
    selection, predictions, inventory = build_experiment(panel, demand)
    scores = forecast_scores(predictions)
    scenarios = inventory_scores(inventory, (END - SPLIT).days + 1)
    metadata.update(
        residual_buffer_quantile=BUFFER_QUANTILE,
        buffer_modes={"calibrated": "Each method uses its own residual quantile per SKU.",
                      "common": "All methods use the fixed mean residual buffer per SKU."},
        initial_on_hand="Common to all policies per SKU: fixed mean forecast plus its calibrated buffer.",
    )
    write_results(out, {
        "selected_skus": selection, "forecast_predictions": predictions, "forecast_metrics": scores,
        "inventory_by_sku": inventory, "inventory_scenarios": scenarios,
    }, metadata)
    return scores, scenarios


def optimization_metadata():
    return dict(
        safety_days_candidates=list(SAFETY_DAYS), budget_multipliers=list(BUDGET_MULTIPLIERS),
        budget_reference={"method": REFERENCE_POLICY[0], "safety_days": REFERENCE_POLICY[1]},
        solver="SciPy MILP (HiGHS)", objective="Minimize calibration holding and shortage cost.",
        budget_definition="Sum of average end-of-day on-hand units times catalog unit cost on calibration dates.",
        selection_constraints="One policy per SKU and calibration inventory value within the budget.",
        holdout_budget_check="Compares realized average on-hand value to the calibration cap. "
                             "Weekly orders have no portfolio-level budget constraint.",
        initial_on_hand="Each period begins with the prior mean sales over its protection window, rounded up.",
    )


def run_optimization(data, out, sku_count, manifest_path):
    out, panel, demand, metadata = load_experiment(data, out, sku_count, manifest_path)
    calibration, budgets, assignments, comparisons, reference_value = optimize_portfolios(
        panel, demand, (CALIBRATION_START - START).days, (SPLIT - START).days,
    )
    metadata.update(optimization_metadata(), mode="inventory_budget_optimization",
                    reference_budget_value=reference_value)
    write_results(out, {
        "calibration_candidates": calibration, "budget_calibration": budgets,
        "policy_assignments": assignments, "holdout_comparison": comparisons,
    }, metadata)
    return budgets, comparisons


def run_rolling_optimization(data, out, sku_count, manifest_path):
    out, data_tables, metadata = load_inputs(data, out, manifest_path)
    frames = build_rolling_experiment(data_tables, sku_count, EARLIEST_TRAINING_DATE, SPLIT)
    metadata.update(
        optimization_metadata(), mode="rolling_inventory_budget_optimization",
        selection_weeks=2 * WINDOW_WEEKS, calibration_weeks=WINDOW_WEEKS, holdout_weeks=WINDOW_WEEKS,
        selected_skus_per_fold=sku_count, folds=len(frames["folds"]),
        aggregation="Equal weight per paired holdout. Changes are MILP minus uniform. "
                    "Pooled changes use total demand units and total uniform cost across paired holdouts. "
                    "Percentage changes require a positive uniform value. "
                    "Cap crossing counts include each evaluated portfolio.",
    )
    write_results(out, frames, metadata)
    return frames["robustness_summary"]


def run_purchase_budgets(data, out, sku_count, manifest_path):
    out, tables, metadata = load_inputs(data, out, manifest_path)
    frames = build_purchase_experiment(tables, sku_count, EARLIEST_TRAINING_DATE, SPLIT)
    metadata.update(
        mode="weekly_purchase_budget", selected_skus_per_fold=sku_count,
        selection_weeks=2 * WINDOW_WEEKS, calibration_weeks=WINDOW_WEEKS, holdout_weeks=WINDOW_WEEKS,
        budget_tiers_pct=list(BUDGET_TIERS), safety_days=PURCHASE_SAFETY_DAYS,
        forecast="Repeat the seven observed days before each review.",
        budget_definition="Weekly purchase value capped at each tier of the mean uncapped calibration spend. "
                          "Catalog unit prices rounded to cents. Caps rounded down. No carryover.",
        initial_on_hand="Prior mean units per day times the nominal review plus lead window, rounded up.",
        priority_rule="Fund forecast shortages after nominal receipt in increasing unit-cost order. "
                      "Distribute any remaining budget proportionally to remaining requests.",
        aggregation="Fold means are equally weighted. Pooled changes use total units and costs. "
                    "Changes are shortage priority minus proportional allocation.",
    )
    write_results(out, frames, metadata)
    return frames["allocation_summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="Pinned Maycee data directory or ZIP")
    parser.add_argument("--manifest", type=Path, default=Path("data-source.json"))
    parser.add_argument("--out", type=Path, help="Destination for the experiment outputs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--optimize", action="store_true", help="Compare budget-constrained SKU policy selection")
    modes.add_argument("--rolling-optimize", action="store_true", help="Repeat the comparison on rolling holdouts")
    modes.add_argument("--weekly-budget", action="store_true", help="Simulate a shared cap on weekly purchases")
    parser.add_argument("--sku-count", type=int, choices=range(20, 31), metavar="20-30", default=30)
    args = parser.parse_args()
    if args.weekly_budget:
        out = args.out or Path("artifacts/planning-weekly-budget")
        summary = run_purchase_budgets(args.data, out, args.sku_count, args.manifest)
        columns = ["budget_pct", "scenario", "folds", "joint_win_folds", "mean_fill_change_pp",
                   "mean_cost_change_pct", "pooled_fill_change_pp", "pooled_cost_change_pct"]
        print(summary[columns].round(2).to_string(index=False))
        print(f"\nWrote results to {out.resolve()}")
        return

    if args.rolling_optimize:
        out = args.out or Path("artifacts/planning-rolling")
        summary = run_rolling_optimization(args.data, out, args.sku_count, args.manifest)
        columns = ["budget_pct", "scenario", "paired_folds", "lower_cost_and_higher_fill_folds",
                   "mean_fill_change_pp", "mean_cost_change_pct", "pooled_cost_change_pct"]
        print(summary[columns].round(2).to_string(index=False))
        print(f"\nWrote results to {out.resolve()}")
        return

    if args.optimize:
        out = args.out or Path("artifacts/planning-optimization")
        budgets, comparisons = run_optimization(args.data, out, args.sku_count, args.manifest)
        print("Calibration budget and policy selection")
        print(budgets.round(2).to_string(index=False))
        print("\nHoldout scenario results")
        columns = ["budget_pct", "portfolio", "scenario", "fill_rate_pct", "average_on_hand_value",
                   "scenario_cost", "over_calibration_budget"]
        print(comparisons[columns].round(2).to_string(index=False))
        print(f"\nWrote results to {out.resolve()}")
        return

    out = args.out or Path("artifacts/planning")
    scores, scenarios = run(args.data, out, args.sku_count, args.manifest)
    print("Forecast backtest")
    print(scores.round(2).to_string(index=False))
    print("\nSimulated inventory scenarios with method-specific buffers")
    columns = ["scenario", "method", "fill_rate_pct", "lost_units", "mean_portfolio_on_hand_units", "scenario_cost"]
    print(scenarios.loc[scenarios.buffer_mode.eq("calibrated"), columns].round(2).to_string(index=False))
    print("\nBase scenario with the same buffer for every method")
    print(scenarios.loc[scenarios.buffer_mode.eq("common") & scenarios.scenario.eq("base"), columns]
          .round(2).to_string(index=False))
    print(f"\nWrote results to {out.resolve()}")


if __name__ == "__main__":
    main()
