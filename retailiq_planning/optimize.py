"""Select one replenishment policy per SKU under a calibration inventory budget."""

from math import ceil

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .forecast import REVIEW_DAYS, predict
from .inventory import SCENARIOS, scale_demand, simulate


SAFETY_DAYS = (0, 7, 14, 21)
BUDGET_MULTIPLIERS = (.8, 1.0, 1.2)
REFERENCE_POLICY = ("weekday_naive", 7)
POLICY_KEYS = ["sku", "method", "safety_days"]


def simulate_choices(panel, demand, start, stop, scenarios):
    """Estimate cost and capital for the same candidate rules in one time block."""
    days = stop - start
    rows = []
    for row in panel.itertuples(index=False):
        series = demand[row.product_id].to_numpy()
        lead = int(row.lead_time_days)
        horizon = lead + REVIEW_DAYS
        anchor = float(series[:start].mean())
        initial_stock = ceil(anchor * horizon)
        reviews = {}
        for origin in range(start, stop, REVIEW_DAYS):
            for method, forecast in predict(series, origin, horizon, anchor).items():
                reviews.setdefault(method, {})[origin - start] = forecast
        for scenario in scenarios:
            requested = scale_demand(series[start:stop], scenario.demand_multiplier)
            for method, forecasts in reviews.items():
                for safety in SAFETY_DAYS:
                    targets = {day: forecast + safety * anchor for day, forecast in forecasts.items()}
                    measures = simulate(requested, targets, initial_stock,
                                        lead + scenario.extra_lead_days, row.cost_unit_price)
                    rows.append({
                        "scenario": scenario.name, "sku": row.sku, "method": method, "safety_days": safety,
                        "average_on_hand_value": measures["on_hand_unit_days"] * row.cost_unit_price / days,
                        **measures,
                    })
    return pd.DataFrame(rows)


def choose_policies(candidates, budget):
    """Solve the binary selection and verify budget and per-SKU constraints."""
    if candidates.empty or candidates[POLICY_KEYS].isna().any().any() or candidates.duplicated(POLICY_KEYS).any():
        raise ValueError("Require a nonempty set of unique SKU policy candidates.")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("The inventory budget must be finite and nonnegative.")
    costs = candidates.scenario_cost.to_numpy(dtype=float)
    capital = candidates.average_on_hand_value.to_numpy(dtype=float)
    if not (np.isfinite(costs).all() and np.isfinite(capital).all()
            and (costs >= 0).all() and (capital >= 0).all()):
        raise ValueError("Candidate costs and inventory values must be finite and nonnegative.")

    sku_codes, skus = pd.factorize(candidates.sku)
    rows = coo_matrix((np.ones(len(candidates)), (sku_codes, np.arange(len(candidates)))),
                      shape=(len(skus), len(candidates))).tocsc()
    result = milp(
        costs, integrality=np.ones(len(candidates), dtype=int), bounds=Bounds(0, 1),
        constraints=[LinearConstraint(rows, 1, 1), LinearConstraint(capital, -np.inf, budget)],
        options={"time_limit": 30.0, "mip_rel_gap": 1e-6},
    )
    if result.status == 2:
        return None, None
    if not result.success:
        raise RuntimeError(f"Inventory policy solver failed: {result.message}")
    if not np.allclose(result.x, np.round(result.x), atol=1e-5, rtol=0):
        raise RuntimeError("Solver returned a non-integer policy assignment.")
    chosen = candidates.iloc[np.flatnonzero(result.x > .5)].copy()
    tolerance = max(1e-6, abs(budget) * 1e-10)
    if len(chosen) != len(skus) or not chosen.sku.is_unique or chosen.average_on_hand_value.sum() > budget + tolerance:
        raise RuntimeError("Solver returned an assignment outside the planning constraints.")
    return chosen, float(result.mip_gap)


def best_uniform_policy(candidates, budget):
    options = candidates.groupby(["method", "safety_days"], as_index=False).agg(
        sku_count=("sku", "size"), capital=("average_on_hand_value", "sum"), cost=("scenario_cost", "sum"),
    )
    feasible = options.loc[options.sku_count.eq(candidates.sku.nunique()) & options.capital.le(budget + 1e-6)]
    if feasible.empty:
        return None
    first = feasible.sort_values(["cost", "capital", "method", "safety_days"]).iloc[0]
    return candidates.loc[candidates.method.eq(first.method) & candidates.safety_days.eq(first.safety_days)].copy()


def select_portfolios(calibration):
    """Freeze each portfolio using only base-scenario calibration results."""
    method, safety = REFERENCE_POLICY
    reference = calibration.loc[calibration.method.eq(method) & calibration.safety_days.eq(safety)]
    anchor = reference.average_on_hand_value.sum()
    if len(reference) != calibration.sku.nunique() or anchor <= 0:
        raise ValueError("The reference portfolio must cover all SKUs and have positive inventory.")

    budgets, assignments = [], []
    for multiplier in BUDGET_MULTIPLIERS:
        budget = anchor * multiplier
        optimized, gap = choose_policies(calibration, budget)
        uniform = best_uniform_policy(calibration, budget)
        for name, rows, optimum_gap in (("milp", optimized, gap), ("uniform", uniform, None)):
            summary = {"budget_pct": int(100 * multiplier), "budget_value": budget,
                       "portfolio": name, "status": "selected" if rows is not None else "infeasible"}
            if rows is not None:
                summary.update(
                    calibration_on_hand_value=rows.average_on_hand_value.sum(),
                    calibration_cost=rows.scenario_cost.sum(),
                    calibration_fill_rate_pct=100 * rows.filled_units.sum() / rows.demand_units.sum(),
                    mip_gap=optimum_gap,
                )
                assignments.append(rows[POLICY_KEYS].assign(budget_pct=summary["budget_pct"], portfolio=name))
            budgets.append(summary)
    return pd.DataFrame(budgets), pd.concat(assignments, ignore_index=True), float(anchor)


def evaluate_portfolios(assignments, budget_report, options):
    if (assignments.duplicated(["budget_pct", "portfolio", "sku"]).any()
            or options.duplicated(["scenario", *POLICY_KEYS]).any()):
        raise ValueError("Assignments and holdout scenario results must be unique.")
    selected = assignments.merge(options, on=POLICY_KEYS, validate="many_to_many")
    expected = len(assignments) * len(SCENARIOS)
    if len(selected) != expected or set(selected.scenario) != {scenario.name for scenario in SCENARIOS}:
        raise ValueError("Each selected SKU policy requires a result in every holdout scenario.")
    key = ["budget_pct", "portfolio", "scenario"]
    totals = selected.groupby(key, sort=False, as_index=False).agg(
        skus=("sku", "nunique"), demand_units=("demand_units", "sum"), filled_units=("filled_units", "sum"),
        lost_units=("lost_units", "sum"), average_on_hand_value=("average_on_hand_value", "sum"),
        holding_cost=("holding_cost", "sum"), shortage_cost=("shortage_cost", "sum"),
        scenario_cost=("scenario_cost", "sum"),
    )
    totals = totals.merge(budget_report[["budget_pct", "portfolio", "budget_value"]],
                          on=["budget_pct", "portfolio"], validate="many_to_one")
    totals["fill_rate_pct"] = 100 * totals.filled_units / totals.demand_units
    totals["over_calibration_budget"] = totals.average_on_hand_value > totals.budget_value + 1e-6
    return totals


def optimize_portfolios(panel, demand, calibration_start, holdout_start):
    calibration = simulate_choices(panel, demand, calibration_start, holdout_start, SCENARIOS[:1])
    budgets, assignments, reference_value = select_portfolios(calibration)
    holdout = simulate_choices(panel, demand, holdout_start, len(demand), SCENARIOS)
    comparisons = evaluate_portfolios(assignments, budgets, holdout)
    return calibration, budgets, assignments, comparisons, reference_value
