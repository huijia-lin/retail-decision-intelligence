"""Apply late or corrected refund events to a local Delta Lake snapshot."""

import json
from pathlib import Path
import re
from shutil import copytree
from tempfile import TemporaryDirectory

from delta.tables import DeltaTable
from pyspark.sql import functions as F

from .delta_io import PathTables, read_delta, require_no_rows
from .gold import DAILY_SEGMENT_KEYS, GOLD_MODEL_LINEAGE, build_gold_models, daily_department_region, sale_fact
from .pipeline import (
    add_refunds,
    aggregate_days,
    checked_refunds,
    read_shards,
    reconcile_orders,
    verify_source,
)


def merge_rows(spark, path, updates, *keys):
    target = DeltaTable.forPath(spark, str(path))
    match = F.lit(True)
    for key in keys:
        match = match & (F.col(f"current.{key}") == F.col(f"incoming.{key}"))
    changed = F.lit(False)
    for name in updates.columns:
        if name not in keys:
            changed = changed | ~F.col(f"current.`{name}`").eqNullSafe(F.col(f"incoming.`{name}`"))
    (
        target.alias("current")
        .merge(updates.alias("incoming"), match)
        .whenMatchedUpdateAll(condition=changed)
        .whenNotMatchedInsertAll()
        .execute()
    )


def merge_returns(spark, base, stage, batch, has_gold_models):
    bronze_returns = Path("bronze/returns")
    silver_items = Path("silver/sale_items")
    silver_orders = Path("silver/orders")
    gold_daily = Path("gold/daily_retail_kpis")

    base_items = read_delta(spark, base / silver_items)
    if dict(read_delta(spark, base / bronze_returns).dtypes) != dict(batch.dtypes):
        raise ValueError("returns: batch schema differs from Bronze returns")
    require_no_rows(batch.where(F.col("item_id").isNull()), "returns: batch contains a null item key")
    checked_refunds(batch, base_items)

    # A correction can move a return event to another item and another original sale date.
    previous = read_delta(spark, base / bronze_returns).join(batch.select("return_id"), "return_id", "left_semi")
    affected_items = previous.select("item_id").union(batch.select("item_id")).distinct()
    item_rows = base_items.join(affected_items, "item_id", "left_semi")
    affected_orders = item_rows.select("transaction_id").distinct()
    affected_days = item_rows.select("sale_date").distinct()

    merge_rows(spark, stage / bronze_returns, batch, "return_id")
    events = read_delta(spark, stage / bronze_returns).join(affected_items, "item_id", "left_semi")
    facts = item_rows.drop("returned_units", "refunds", "over_return", "net_sales")
    item_updates = add_refunds(facts, checked_refunds(events, facts))
    merge_rows(spark, stage / silver_items, item_updates, "item_id")

    # Reconcile every line in an affected order, including its unchanged items.
    order_items = read_delta(spark, stage / silver_items).join(affected_orders, "transaction_id", "left_semi")
    orders = read_delta(spark, base / silver_orders).join(affected_orders, "transaction_id", "left_semi")
    orders = orders.drop("gross_profit", "refunds", "over_return_lines", "net_sales")
    merge_rows(spark, stage / silver_orders, reconcile_orders(orders, order_items), "transaction_id")

    daily_orders = read_delta(spark, stage / silver_orders).join(affected_days, "sale_date", "left_semi")
    merge_rows(spark, stage / gold_daily, aggregate_days(daily_orders), "sale_date")
    if has_gold_models:
        refresh_gold_models(spark, stage, affected_items, affected_days)
    else:
        # Snapshots from the previous release have only the order-level daily Gold table.
        bronze, silver, gold = (PathTables(spark, stage / layer) for layer in ("bronze", "silver", "gold"))
        build_gold_models(bronze, silver, gold)


def refresh_gold_models(spark, stage, affected_items, affected_days):
    gold = stage / "gold"
    items = read_delta(spark, stage / "silver/sale_items").join(affected_items, "item_id", "left_semi")
    orders = read_delta(spark, stage / "silver/orders")
    products = read_delta(spark, gold / "dim_product")
    stores = read_delta(spark, gold / "dim_store")
    merge_rows(spark, gold / "fact_sale_items", sale_fact(items, orders, products, stores), "item_id")

    updated_facts = read_delta(spark, gold / "fact_sale_items").join(affected_days, "sale_date", "left_semi")
    updates = daily_department_region(updated_facts, products, stores)
    merge_rows(spark, gold / "daily_department_region_kpis", updates, *DAILY_SEGMENT_KEYS)


def read_lineage(path):
    return json.loads((path / "lineage.json").read_text(encoding="utf-8"))


def apply_return_batch(spark, base, data, manifest_path, output):
    """Publish a new snapshot after a refund batch, or reuse an identical committed snapshot."""
    base = base.resolve()
    output = output.resolve()
    if output.is_relative_to(base) or output.is_relative_to(data.resolve()):
        raise ValueError("Output must be outside the base snapshot and input data")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    batch_id = manifest.get("batch_id")
    if not isinstance(batch_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", batch_id):
        raise ValueError("Return batch manifest requires a valid batch_id")
    files = verify_source(data, manifest, tables=("returns",))
    record = {"batch_id": batch_id, "sha256": manifest["sha256"]}

    lineage = read_lineage(base)
    history = lineage.setdefault("return_batches", [])
    for committed in history:
        if committed["batch_id"] == batch_id:
            if committed != record:
                raise ValueError(f"Return batch ID already used for different input: {batch_id}")
            return base
    history.append(record)
    has_gold_models = GOLD_MODEL_LINEAGE.keys() <= lineage["gold"].keys()
    lineage["gold"].update(GOLD_MODEL_LINEAGE)

    if output.exists():
        if (output / "lineage.json").is_file() and read_lineage(output) == lineage:
            return output
        raise FileExistsError(f"Choose a new output directory: {output}")

    batch = read_shards(spark, "returns", files["returns"])
    if batch.isEmpty():
        raise ValueError("Return batch contains no events")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".retailiq-", dir=output.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        for layer in ("bronze", "silver", "gold"):
            copytree(base / layer, stage / layer)
        merge_returns(spark, base, stage, batch, has_gold_models)
        (stage / "lineage.json").write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(output)
        except OSError:
            if not (output / "lineage.json").is_file() or read_lineage(output) != lineage:
                raise
    return output
