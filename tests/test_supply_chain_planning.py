"""Regression checks for as-of forecasting and inventory flow."""

import numpy as np
import pandas as pd

from retailiq_planning.data import prepare_panel
from retailiq_planning.forecast import calibrate_buffers, predict, weekday_estimate
from retailiq_planning.inventory import scale_demand, simulate


def test_rolling_forecast_and_buffer_do_not_use_future_sales():
    sales = np.tile(np.arange(1, 8), 32)
    origin, horizon = 182, 20
    changed = sales.copy()
    changed[origin:] = 10_000
    initial = float(sales[:origin].mean())
    assert predict(sales, origin, horizon, initial) == predict(changed, origin, horizon, initial)
    assert calibrate_buffers(sales, origin, horizon, 91) == calibrate_buffers(changed, origin, horizon, 91)
    assert weekday_estimate(sales[:origin], 9, 1) == 31.0


def test_orders_arrive_before_sales_on_the_scheduled_day():
    demand = [0, 3, 5, 0, 0, 0, 0, 0, 0, 0]
    results = simulate(demand, {0: 5, 7: 3}, initial_stock=1, lead_days=2, unit_cost=10)
    assert results["demand_units"] == 8
    assert results["filled_units"] == 5 and results["lost_units"] == 3
    assert results["ordered_units"] == results["received_units"] == 7
    assert results["ending_on_hand_units"] == 3 and results["ending_in_transit_units"] == 0
    assert results["on_hand_unit_days"] == 4


def test_inventory_position_counts_pending_orders_between_reviews():
    result = simulate([0] * 8, {0: 10, 7: 10}, initial_stock=0, lead_days=10, unit_cost=10)
    assert result["ordered_units"] == result["ending_in_transit_units"] == 10
    assert result["received_units"] == result["ending_on_hand_units"] == 0


def test_demand_stress_preserves_zero_sales_days_and_scales_total():
    demand = np.array([1, 0, 1, 1, 0, 1, 1])
    stressed = scale_demand(demand, 1.2)
    assert (stressed[demand == 0] == 0).all()
    assert stressed.sum() == 6


def test_panel_uses_training_sales_and_filters_fulfilment_centres():
    start = pd.Timestamp("2019-04-01")
    split = pd.Timestamp("2019-09-30")
    end = pd.Timestamp("2019-12-29")
    columns = ["transaction_id", "transaction_date", "store_id", "channel"]
    history = pd.date_range(start, periods=20, freq="W-MON")
    tx = [[f"train{n}", day.isoformat(), "s", "in_store"] for n, day in enumerate(history)]
    tx += [
        ["future", split.isoformat(), "s", "in_store"],
        ["center", start.isoformat(), "fc", "in_store"],
        ["online", start.isoformat(), "s", "online"],
    ]
    lines = [[f"train{n}", sku, units] for n in range(20) for sku, units in [("p1", 2), ("p2", 1)]]
    lines += [["future", "p2", 10_000], ["center", "p1", 1_000], ["online", "p1", 1_000]]
    tables = {
        "stores": pd.DataFrame([["s", "Supermarket", "2018-01-01"],
                                ["fc", "Online Fulfilment Centre", "2018-01-01"]],
                               columns=["store_id", "store_type", "opened_at"]),
        "products": pd.DataFrame([["p1", "SKU-1", "sup", "2018-01-01", 2],
                                  ["p2", "SKU-2", "sup", "2018-01-01", 3]],
                                 columns=["product_id", "sku", "supplier_id", "launched_at", "cost_unit_price"]),
        "suppliers": pd.DataFrame([["sup", 5]], columns=["supplier_id", "lead_time_days"]),
        "transactions": pd.DataFrame(tx, columns=columns),
        "items": pd.DataFrame(lines, columns=["transaction_id", "product_id", "quantity"]),
    }
    panel, demand, stores, eligible = prepare_panel(tables, start, split, end, count=1)
    assert stores == 1 and eligible == 2
    assert panel.sku.tolist() == ["SKU-1"] and panel.train_units.tolist() == [40]
    assert demand.p1.sum() == 40
