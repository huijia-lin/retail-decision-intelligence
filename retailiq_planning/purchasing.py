"""Simulate shared weekly purchase budgets across a pooled SKU portfolio."""

from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

from .data import prepare_panel
from .forecast import REVIEW_DAYS
from .inventory import HOLDING_RATE, SCENARIOS, SHORTAGE_PENALTY, scale_demand
from .rolling import DAY, WINDOW, holdout_starts


BUDGET_TIERS = (80, 100, 120)
SAFETY_DAYS = 7
ALLOCATORS = ("proportional", "shortage_priority")


def price_in_cents(price):
    return int((Decimal(str(price)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def spend_in_order(request, prices, cap, ranking):
    orders = [0] * len(request)
    for sku in ranking:
        quantity = min(request[sku], cap // prices[sku])
        orders[sku] = quantity
        cap -= quantity * prices[sku]
    return orders, cap


def proportional_orders(request, prices, cap):
    """Allocate proportionally to requested units and redistribute rounding residuals."""
    full_spend = sum(q * p for q, p in zip(request, prices))
    if full_spend <= cap:
        return list(request)
    shares = [divmod(q * cap, full_spend) for q in request]
    orders = [units for units, _ in shares]
    remaining = cap - sum(q * p for q, p in zip(orders, prices))
    ranking = sorted(range(len(request)), key=lambda sku: -shares[sku][1])
    for sku in ranking:
        if orders[sku] < request[sku] and prices[sku] <= remaining:
            orders[sku] += 1
            remaining -= prices[sku]
    extra, _ = spend_in_order([want - given for want, given in zip(request, orders)], prices, remaining, ranking)
    return [given + more for given, more in zip(orders, extra)]


def allocate_orders(request, prices, cap, avoidable_shortage=None):
    if avoidable_shortage is None:
        return proportional_orders(request, prices, cap)
    useful = [min(want, shortage) for want, shortage in zip(request, avoidable_shortage)]
    ranking = sorted(range(len(request)), key=prices.__getitem__)
    priority, remaining = spend_in_order(useful, prices, cap, ranking)
    residual = proportional_orders([want - given for want, given in zip(request, priority)], prices, remaining)
    return [given + more for given, more in zip(priority, residual)]


def projected_shortage(forecast, initial_stock, outstanding, receipt_lag):
    """Project unmet units after a new purchase could first arrive."""
    stock = initial_stock
    shortage = 0
    for day, demand in enumerate(forecast):
        stock += outstanding.get(day, 0)
        unmet = max(0, int(demand) - stock)
        if day >= receipt_lag:
            shortage += unmet
        stock = max(0, stock - int(demand))
    return shortage


def simulate_purchase_period(history, lead, prices, start, stop, scenario, weekly_cap=None, prioritize=False):
    """Use sales known at review time and keep orders within the shared weekly cap in cents."""
    if not REVIEW_DAYS <= start < stop <= len(history):
        raise ValueError("A simulation period needs a preceding week of sales.")
    days = stop - start
    n_skus = history.shape[1]
    if n_skus == 0 or n_skus != len(lead) or n_skus != len(prices) or min(lead) < 1:
        raise ValueError("Every SKU needs a unit price and a positive lead time.")
    if weekly_cap is not None and weekly_cap < 0:
        raise ValueError("The weekly purchase budget cannot be negative.")
    if any(price <= 0 for price in prices):
        raise ValueError("Unit prices must round to at least one cent.")
    actual_lead = np.asarray(lead) + scenario.extra_lead_days
    # A pending order keeps its original due date until it is actually received.
    pending = [[] for _ in range(n_skus)]
    initial_rate = history[:start].mean(axis=0)
    safety = SAFETY_DAYS * initial_rate
    initial_stock = np.ceil(initial_rate * (np.asarray(lead) + REVIEW_DAYS)).astype(np.int64)
    on_hand = initial_stock.copy()
    demand = np.column_stack([
        scale_demand(series, scenario.demand_multiplier) for series in history[start:stop].T
    ])
    receipts = np.zeros_like(on_hand)
    bought = np.zeros_like(on_hand)
    filled = np.zeros_like(on_hand)
    inventory_days = np.zeros_like(on_hand)
    weekly = []

    for day in range(days):
        for sku, orders in enumerate(pending):
            pending[sku] = []
            for due, actual, quantity in orders:
                if actual == day:
                    on_hand[sku] += quantity
                    receipts[sku] += quantity
                else:
                    pending[sku].append((due, actual, quantity))

        if day % REVIEW_DAYS == 0:
            origin = start + day
            forecast = [
                np.resize(history[origin - REVIEW_DAYS:origin, sku], lead[sku] + REVIEW_DAYS)
                for sku in range(n_skus)
            ]
            requests, shortage = [], []
            for sku, daily in enumerate(forecast):
                position = int(on_hand[sku]) + sum(quantity for _, _, quantity in pending[sku])
                requests.append(max(0, int(np.ceil(daily.sum() + safety[sku])) - position))
                if prioritize:
                    known_arrivals = {}
                    for due, _, quantity in pending[sku]:
                        offset = max(1, due - day)
                        known_arrivals[offset] = known_arrivals.get(offset, 0) + quantity
                    shortage.append(projected_shortage(daily, int(on_hand[sku]), known_arrivals, lead[sku]))
            ordered = requests if weekly_cap is None else allocate_orders(
                requests, prices, weekly_cap, shortage if prioritize else None,
            )
            spend = sum(q * p for q, p in zip(ordered, prices))
            if weekly_cap is not None and spend > weekly_cap:
                raise RuntimeError("The weekly purchase budget was exceeded.")
            for sku, units in enumerate(ordered):
                if units:
                    pending[sku].append((day + lead[sku], day + actual_lead[sku], units))
                    bought[sku] += units
            weekly.append({
                "review_day": day, "cap_cents": weekly_cap, "purchase_cents": spend,
                "requested_cents": sum(q * p for q, p in zip(requests, prices)),
                "requested_units": sum(requests), "ordered_units": sum(ordered),
            })
        sales = np.minimum(demand[day], on_hand)
        on_hand -= sales
        filled += sales
        inventory_days += on_hand

    in_transit = np.array([sum(quantity for _, _, quantity in orders) for orders in pending])
    if not (np.array_equal(initial_stock + receipts, filled + on_hand)
            and np.array_equal(bought, receipts + in_transit)):
        raise RuntimeError("Inventory or purchase quantities did not reconcile.")
    costs = np.asarray(prices) / 100
    demand_units = int(demand.sum())
    filled_units = int(filled.sum())
    holding = inventory_days @ costs * HOLDING_RATE / 365
    shortage_cost = (demand.sum(axis=0) - filled) @ costs * SHORTAGE_PENALTY
    return {
        "demand_units": demand_units, "filled_units": filled_units,
        "fill_rate_pct": 100 * filled_units / demand_units if demand_units else np.nan,
        "average_on_hand_value": inventory_days @ costs / days,
        "holding_cost": holding, "shortage_cost": shortage_cost, "scenario_cost": holding + shortage_cost,
        "purchase_cents": sum(row["purchase_cents"] for row in weekly),
        "ending_in_transit_units": int(in_transit.sum()),
        "constrained_weeks": sum(row["requested_cents"] > weekly_cap for row in weekly) if weekly_cap is not None else 0,
    }, weekly


def summarize_purchases(results):
    keys = ["budget_pct", "scenario"]
    comparison_keys = ["holdout_from", *keys]
    proportional = results.loc[results.allocator.eq("proportional")]
    priority = results.loc[results.allocator.eq("shortage_priority")]
    paired = proportional.merge(priority, on=comparison_keys, suffixes=("_proportional", "_priority"),
                                validate="one_to_one")
    if len(paired) != len(proportional) or len(paired) != len(priority):
        raise ValueError("Each holdout must contain both allocation policies.")
    common_demand = paired.demand_units_proportional.eq(paired.demand_units_priority)
    common_cap = paired.cap_cents_proportional.eq(paired.cap_cents_priority)
    if not (common_demand & common_cap).all():
        raise ValueError("Allocation policies must face identical demand and caps within each comparison.")
    paired["fill_change_pp"] = paired.fill_rate_pct_priority - paired.fill_rate_pct_proportional
    paired["cost_change"] = paired.scenario_cost_priority - paired.scenario_cost_proportional
    paired["cost_change_pct"] = 100 * paired.cost_change / paired.scenario_cost_proportional.where(
        paired.scenario_cost_proportional.gt(0)
    )
    paired["purchase_change_cents"] = paired.purchase_cents_priority - paired.purchase_cents_proportional
    paired["filled_change_units"] = paired.filled_units_priority - paired.filled_units_proportional
    paired["higher_fill"] = paired.filled_change_units.gt(0)
    paired["joint_win"] = paired.higher_fill & paired.cost_change.lt(-1e-8)
    summary = paired.groupby(keys, sort=False, as_index=False).agg(
        folds=("holdout_from", "size"), higher_fill_folds=("higher_fill", "sum"),
        joint_win_folds=("joint_win", "sum"),
        mean_fill_change_pp=("fill_change_pp", "mean"),
        mean_cost_change_pct=("cost_change_pct", "mean"),
        mean_purchase_change_cents=("purchase_change_cents", "mean"),
        total_filled_change=("filled_change_units", "sum"), total_demand=("demand_units_proportional", "sum"),
        total_cost_change=("cost_change", "sum"), total_cost=("scenario_cost_proportional", "sum"),
    )
    demand = summary.pop("total_demand")
    cost = summary.pop("total_cost")
    summary["pooled_fill_change_pp"] = 100 * summary.pop("total_filled_change") / demand.where(demand.gt(0))
    summary["pooled_cost_change_pct"] = 100 * summary.pop("total_cost_change") / cost.where(cost.gt(0))
    return summary


def build_purchase_experiment(tables, sku_count, earliest_training_date, latest_holdout):
    calibration, comparisons, order_log = [], [], []
    for holdout in holdout_starts(earliest_training_date, latest_holdout):
        start = holdout - 2 * WINDOW
        panel, demand, _, _ = prepare_panel(tables, start, holdout, holdout + WINDOW - DAY, sku_count)
        history = demand.to_numpy()
        lead = [int(days) for days in panel.lead_time_days]
        prices = [price_in_cents(price) for price in panel.cost_unit_price]
        anchor, reviews = simulate_purchase_period(history, lead, prices, WINDOW.days, 2 * WINDOW.days, SCENARIOS[0])
        for tier in BUDGET_TIERS:
            cap = anchor["purchase_cents"] * tier // (100 * len(reviews))
            keys = {"holdout_from": holdout.date().isoformat(), "budget_pct": tier, "cap_cents": cap}
            calibration.append({**keys, "calibration_through": (holdout - DAY).date().isoformat(),
                                "calibration_purchase_cents": anchor["purchase_cents"], "calibration_reviews": len(reviews)})
            for scenario in SCENARIOS:
                for allocator in ALLOCATORS:
                    result, weekly = simulate_purchase_period(
                        history, lead, prices, 2 * WINDOW.days, len(history), scenario,
                        weekly_cap=cap, prioritize=allocator == "shortage_priority",
                    )
                    run = {**keys, "scenario": scenario.name, "allocator": allocator}
                    comparisons.append({**run, **result})
                    for review in weekly:
                        review_date = holdout + review["review_day"] * DAY
                        order_log.append({**run, **review, "review_date": review_date.date().isoformat()})

    results = pd.DataFrame(comparisons)
    return {
        "budget_calibration": pd.DataFrame(calibration),
        "holdout_comparison": results,
        "weekly_orders": pd.DataFrame(order_log),
        "allocation_summary": summarize_purchases(results),
    }
