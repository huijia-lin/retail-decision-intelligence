"""Build a local Delta Lake snapshot from the pinned Maycee Parquet release."""

from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType

from .delta_io import PathTables, require_no_rows
from .gold import GOLD_MODEL_LINEAGE, build_gold_models


PRIMARY_KEYS = {
    "brands": "brand_id",
    "categories": "category_id",
    "customers": "customer_id",
    "date_dim": "date_id",
    "districts": "district_id",
    "items": "item_id",
    "products": "product_id",
    "promotions": "promotion_id",
    "regions": "region_id",
    "returns": "return_id",
    "stores": "store_id",
    "suppliers": "supplier_id",
    "transactions": "transaction_id",
}

# Spark's physical types for the fields consumed after Bronze.
REQUIRED_COLUMNS = {
    "categories": {"name": "string", "parent_category_id": "string"},
    "date_dim": {"date": "string"},
    "districts": {"name": "string", "region_id": "string"},
    "items": {
        "transaction_id": "string", "product_id": "string", "partition_date": "string",
        "quantity": "bigint", "unit_price": "double", "cost_unit_price": "double",
        "discount_amount": "double", "line_total": "double", "gross_profit": "double",
    },
    "returns": {
        "item_id": "string", "transaction_id": "string", "return_date": "string",
        "quantity_returned": "bigint", "refund_amount": "double",
    },
    "products": {"name": "string", "category_id": "string"},
    "regions": {"name": "string"},
    "stores": {"name": "string", "store_type": "string", "district_id": "string"},
    "transactions": {
        "customer_id": "string", "store_id": "string", "date_id": "string",
        "partition_date": "string", "transaction_date": "string", "total_amount": "double",
    },
}

MONEY = DecimalType(18, 2)
ANONYMOUS_CUSTOMER = "00000000-0000-0000-0000-000000000000"


def verify_source(data, manifest, tables=PRIMARY_KEYS):
    """Resolve and verify every listed Parquet shard before starting Spark writes."""
    files = {name: [] for name in tables}
    data = data.resolve()
    for name, digest in sorted(manifest["sha256"].items()):
        relative = Path(name)
        if len(relative.parts) != 2 or relative.parts[0] not in files or relative.suffix != ".parquet":
            raise ValueError(f"Unexpected input in source manifest: {name}")
        path = data / "data" / relative
        if not path.resolve().is_relative_to(data):
            raise ValueError(f"Input path leaves the data directory: {name}")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Input checksum mismatch: {name}")
        files[relative.parts[0]].append(path)
    if missing := [name for name, paths in files.items() if not paths]:
        raise ValueError(f"Source manifest omits tables: {', '.join(missing)}")
    return files


def validate_schema(name, frame):
    required = {PRIMARY_KEYS[name]: "string", **REQUIRED_COLUMNS.get(name, {})}
    available = dict(frame.dtypes)
    mismatches = [f"{field} must be {kind}, got {available.get(field, 'missing')}"
                  for field, kind in required.items() if available.get(field) != kind]
    if mismatches:
        raise ValueError(f"{name}: {'; '.join(mismatches)}")


def read_shards(spark, name, paths):
    frames = [spark.read.parquet(str(path)) for path in paths]
    schema = dict(frames[0].dtypes)
    for frame in frames:
        validate_schema(name, frame)
        if dict(frame.dtypes) != schema:
            raise ValueError(f"{name}: Parquet shards have different schemas")
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.unionByName(frame)
    key = PRIMARY_KEYS[name]
    require_no_rows(
        merged.groupBy(key).count().where(F.col(key).isNull() | (F.col("count") != 1)),
        f"{name}: primary key {key} contains nulls or duplicates",
    )
    return merged


def is_bad_money(column):
    return column.isNull() | F.isnan(column) | column.try_cast(MONEY).isNull()


def day(column):
    return F.substring(column, 1, 10).try_cast("date")


def build_silver(bronze, silver):
    """Validate financial grains, aggregate refunds and derive order and item facts."""
    calendar = bronze.read("date_dim").select("date_id", F.col("date").try_cast("date").alias("sale_date"))
    require_no_rows(
        calendar.groupBy("sale_date").count().where("sale_date IS NULL OR count <> 1"),
        "date_dim: calendar day must be valid and unique",
    )
    orders = bronze.read("transactions").select(
        "transaction_id", "store_id", "date_id", "partition_date",
        day("transaction_date").alias("sale_date"),
        F.col("total_amount"),
        (F.col("customer_id") != ANONYMOUS_CUSTOMER).alias("identified_customer"),
    ).join(calendar.withColumnRenamed("sale_date", "calendar_date"), "date_id", "left")
    require_no_rows(
        orders.where(
            F.col("sale_date").isNull()
            | ~F.col("sale_date").eqNullSafe(F.col("calendar_date"))
            | ~F.col("partition_date").eqNullSafe(F.col("sale_date").cast("string"))
            | F.col("identified_customer").isNull()
            | is_bad_money(F.col("total_amount"))
        ),
        "transactions: invalid dates, customer key, or sale amount",
    )
    orders = orders.select(
        "transaction_id", "sale_date", "store_id", "identified_customer",
        F.col("total_amount").cast(MONEY).alias("recorded_sales"),
    )
    items = bronze.read("items").select("item_id", *REQUIRED_COLUMNS["items"])
    invalid_amounts = (
        is_bad_money(F.col("unit_price")) | is_bad_money(F.col("cost_unit_price"))
        | is_bad_money(F.col("discount_amount")) | is_bad_money(F.col("line_total"))
        | is_bad_money(F.col("gross_profit"))
    )
    require_no_rows(
        items.where(
            invalid_amounts | F.col("quantity").isNull() | (F.col("quantity") <= 0)
            | (F.col("discount_amount") < 0)
            | (F.abs(F.col("quantity") * (F.col("unit_price") - F.col("discount_amount"))
                     - F.col("line_total")) > 0.011)
            | (F.abs(F.col("line_total") - F.col("quantity") * F.col("cost_unit_price")
                     - F.col("gross_profit")) > 0.011)
        ),
        "items: invalid quantities or line sales and gross profit do not reconcile",
    )
    items = items.select(
        "item_id", "transaction_id", "product_id", "quantity", "partition_date",
        F.col("line_total").cast(MONEY).alias("recorded_sales"),
        F.col("gross_profit").cast(MONEY).alias("gross_profit"),
    ).join(orders.select("transaction_id", "sale_date"), "transaction_id", "left")
    require_no_rows(
        items.where(F.col("sale_date").isNull()
                    | ~F.col("partition_date").eqNullSafe(F.col("sale_date").cast("string"))),
        "items: unknown order or item date differs from order date",
    )

    item_fact = add_refunds(items.drop("partition_date"), checked_refunds(bronze.read("returns"), items))
    silver.write("sale_items", item_fact)
    order_fact = reconcile_orders(orders, silver.read("sale_items"))
    silver.write("orders", order_fact)
    return calendar


def checked_refunds(events, items):
    refund_events = events.select(
        "item_id", F.col("transaction_id").alias("return_order_id"), "quantity_returned",
        "refund_amount", day("return_date").alias("return_day"),
    ).join(items.select("item_id", "transaction_id", "sale_date", "quantity", "recorded_sales"),
           "item_id", "left")
    require_no_rows(
        refund_events.where(
            F.col("transaction_id").isNull()
            | ~F.col("return_order_id").eqNullSafe(F.col("transaction_id"))
            | F.col("return_day").isNull() | (F.col("return_day") < F.col("sale_date"))
            | F.col("quantity_returned").isNull() | (F.col("quantity_returned") <= 0)
            | is_bad_money(F.col("refund_amount"))
            | (F.abs(F.col("refund_amount") - F.col("quantity_returned")
                     * F.col("recorded_sales").cast("double") / F.col("quantity")) > 0.011)
        ),
        "returns: invalid quantity, date, refund amount, or linked sale",
    )
    return refund_events


def add_refunds(items, refund_events):
    refunds_by_item = refund_events.groupBy("item_id").agg(
        F.sum("quantity_returned").alias("returned_units"),
        F.sum(F.col("refund_amount").cast(MONEY)).alias("refunds"),
    )
    return items.join(refunds_by_item, "item_id", "left").fillna(
        {"refunds": 0, "returned_units": 0}
    ).withColumns({
        "over_return": F.col("returned_units") > F.col("quantity"),
        "net_sales": F.col("recorded_sales") - F.col("refunds"),
    })


def reconcile_orders(orders, items):
    lines_by_order = items.groupBy("transaction_id").agg(
        F.sum("recorded_sales").alias("item_sales"),
        F.sum("gross_profit").alias("gross_profit"),
        F.sum("refunds").alias("refunds"),
        F.sum(F.col("over_return").cast("long")).alias("over_return_lines"),
    )
    order_fact = orders.join(lines_by_order, "transaction_id", "left")
    require_no_rows(
        order_fact.where(F.col("item_sales").isNull()
                         | (F.abs(F.col("item_sales") - F.col("recorded_sales")) > 0.01)),
        "transactions: order sales do not reconcile to item sales",
    )
    return order_fact.drop("item_sales").withColumn(
        "net_sales", F.col("recorded_sales") - F.col("refunds")
    )


def aggregate_days(orders):
    return orders.groupBy("sale_date").agg(
        F.count("*").alias("orders"),
        *(F.sum(name).alias(name) for name in (
            "recorded_sales", "refunds", "net_sales", "gross_profit", "over_return_lines"
        )),
    )


def build_gold(orders, calendar):
    daily = aggregate_days(orders)
    # The existing analysis includes missing days between the first and last order.
    bounds = daily.agg(F.min("sale_date").alias("first_day"), F.max("sale_date").alias("last_day"))
    return calendar.crossJoin(bounds).where(F.col("sale_date").between(F.col("first_day"), F.col("last_day"))).select(
        "sale_date"
    ).join(daily, "sale_date", "left").fillna(0)


def build_layers(spark, files, bronze, silver, gold):
    for name, paths in files.items():
        bronze.write(name, read_shards(spark, name, paths))
    calendar = build_silver(bronze, silver)
    gold.write("daily_retail_kpis", build_gold(silver.read("orders"), calendar))
    build_gold_models(bronze, silver, gold)


def snapshot_lineage(manifest, files):
    return {
        "source": {"url": manifest["source"], "revision": manifest["revision"], "sha256": manifest["sha256"]},
        "bronze": {f"bronze/{name}": [f"{name}/{path.name}" for path in paths]
                   for name, paths in files.items()},
        "silver": {
            "silver/sale_items": ["bronze/items", "bronze/returns", "bronze/transactions", "bronze/date_dim"],
            "silver/orders": ["bronze/transactions", "bronze/date_dim", "silver/sale_items"],
        },
        "gold": {"gold/daily_retail_kpis": ["silver/orders", "bronze/date_dim"], **GOLD_MODEL_LINEAGE},
    }


def build_snapshot(spark, data, manifest_path, output):
    """Publish a complete new directory after all validations and Delta writes succeed."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if output.is_relative_to(data.resolve()):
        raise ValueError("Output must be outside the input data directory")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = verify_source(data, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".retailiq-", dir=output.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        bronze, silver, gold = (PathTables(spark, stage / layer) for layer in ("bronze", "silver", "gold"))
        build_layers(spark, files, bronze, silver, gold)
        lineage = snapshot_lineage(manifest, files)
        (stage / "lineage.json").write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
