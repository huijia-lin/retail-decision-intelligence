"""Build the pooled SKU panel from eligible physical-store sales."""

import pandas as pd


def prepare_panel(tables, start, split, end, count):
    stores = tables["stores"]
    opening = pd.to_datetime(stores.opened_at, format="mixed", errors="raise").dt.normalize()
    physical = stores.loc[stores.store_type.ne("Online Fulfilment Centre") & opening.le(start), "store_id"]
    products = tables["products"].loc[:, ["product_id", "sku", "supplier_id", "launched_at", "cost_unit_price"]]
    launch = pd.to_datetime(products.launched_at, format="mixed", errors="raise").dt.normalize()
    products = products.loc[launch.le(start)].copy()
    suppliers = tables["suppliers"][["supplier_id", "lead_time_days"]]
    products = products.merge(suppliers, on="supplier_id", how="left", validate="many_to_one")

    orders = tables["transactions"][["transaction_id", "transaction_date", "store_id", "channel"]].copy()
    orders = orders.loc[orders.channel.eq("in_store") & orders.store_id.isin(physical)].copy()
    orders["date"] = pd.to_datetime(orders.transaction_date, format="mixed", errors="raise").dt.normalize()
    orders = orders.loc[orders.date.between(start, end), ["transaction_id", "date"]]
    items = tables["items"][["transaction_id", "product_id", "quantity"]]
    lines = items.merge(orders, on="transaction_id", validate="many_to_one")
    lines = lines.loc[lines.product_id.isin(products.product_id)].copy()
    quantity = lines["quantity"]
    if not (quantity.notna() & quantity.gt(0) & quantity.eq(quantity.round())).all():
        raise ValueError("The selected sale lines must have positive integer quantities.")

    history = lines.loc[lines.date.lt(split)].copy()
    history["week"] = history.date.dt.to_period("W-SUN")
    volume = history.groupby("product_id").agg(train_units=("quantity", "sum"), active_weeks=("week", "nunique"))
    eligible = volume.loc[volume.active_weeks.ge(20)].reset_index()
    panel = products.merge(eligible, on="product_id", validate="one_to_one")
    panel = panel.sort_values(["train_units", "sku"], ascending=[False, True]).head(count)
    if len(panel) < count:
        raise ValueError(f"Only {len(panel)} SKUs met the training coverage rule. Requested {count}.")
    if panel.sku.isna().any() or not panel.sku.is_unique:
        raise ValueError("Selected SKU codes must be present and unique.")
    lead = panel.lead_time_days
    if not (lead.notna() & lead.gt(0) & lead.lt(float("inf")) & lead.eq(lead.round())).all():
        raise ValueError("Selected supplier lead times must be positive, finite integers.")
    cost = panel.cost_unit_price
    if not (cost.notna() & cost.gt(0) & cost.lt(float("inf"))).all():
        raise ValueError("Selected catalog unit costs must be positive and finite.")
    calendar = pd.date_range(start, end, freq="D")
    demand = (
        lines.loc[lines.product_id.isin(panel.product_id)]
        .groupby(["date", "product_id"]).quantity.sum().unstack(fill_value=0)
        .reindex(index=calendar, columns=panel.product_id, fill_value=0)
        .astype("int64")
    )
    return panel, demand, len(physical), len(eligible)
