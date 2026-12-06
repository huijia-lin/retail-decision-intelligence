"""Build dimensional data and commercial KPIs at a sale-line grain."""

from pyspark.sql import functions as F

from .delta_io import require_no_rows


DAILY_SEGMENT_KEYS = ("sale_date", "department_id", "region_id")
GOLD_MODEL_LINEAGE = {
    "gold/dim_date": ["bronze/date_dim"],
    "gold/dim_product": ["bronze/products", "bronze/categories"],
    "gold/dim_store": ["bronze/stores", "bronze/districts", "bronze/regions"],
    "gold/fact_sale_items": ["silver/sale_items", "silver/orders", "gold/dim_product", "gold/dim_store"],
    "gold/daily_department_region_kpis": ["gold/fact_sale_items", "gold/dim_product", "gold/dim_store"],
}


def date_dimension(calendar):
    return calendar.select("date_id", F.col("date").try_cast("date").alias("sale_date")).withColumns({
        "calendar_year": F.year("sale_date"),
        "calendar_quarter": F.quarter("sale_date"),
        "calendar_month": F.month("sale_date"),
        "iso_weekday": F.weekday("sale_date") + 1,
    })


def category_departments(categories):
    """Resolve the small source taxonomy to its root department."""
    rows = categories.select("category_id", "name", "parent_category_id").collect()
    by_id = {row.category_id: row for row in rows}
    routes = []
    for row in rows:
        cursor = row
        visited = set()
        while cursor.parent_category_id is not None:
            if cursor.category_id in visited:
                raise ValueError("categories: cycle in the department hierarchy")
            visited.add(cursor.category_id)
            if cursor.parent_category_id not in by_id:
                raise ValueError("categories: unknown parent in the department hierarchy")
            cursor = by_id[cursor.parent_category_id]
        if row.name is None or cursor.name is None:
            raise ValueError("categories: missing name in the department hierarchy")
        routes.append((row.category_id, row.name, cursor.category_id, cursor.name))
    return categories.sparkSession.createDataFrame(
        routes, "category_id string, category string, department_id string, department string"
    )


def product_dimension(products, departments):
    result = products.select("product_id", F.col("name").alias("product"), "category_id").join(
        departments, "category_id", "left"
    )
    require_no_rows(result.where("department_id IS NULL"), "products: unknown or missing category")
    return result


def store_dimension(stores, districts, regions):
    result = (
        stores.select("store_id", F.col("name").alias("store"), "store_type", "district_id")
        .join(districts.select("district_id", F.col("name").alias("district"), "region_id"), "district_id", "left")
        .join(regions.select(F.col("region_id").alias("known_region"), F.col("name").alias("region")),
              F.col("region_id") == F.col("known_region"), "left")
    )
    require_no_rows(result.where("known_region IS NULL"), "stores: unknown district or region")
    return result.drop("known_region")


def sale_fact(items, orders, products, stores):
    result = (
        items.join(orders.select("transaction_id", "store_id"), "transaction_id", "left")
        .join(products.select("product_id", "department_id"), "product_id", "left")
        .join(stores.select("store_id", "region_id"), "store_id", "left")
    )
    require_no_rows(
        result.where("department_id IS NULL OR region_id IS NULL"),
        "sale items: unknown product or store",
    )
    return result


def daily_department_region(facts, products, stores):
    totals = facts.groupBy(*DAILY_SEGMENT_KEYS).agg(
        F.count("*").alias("sale_lines"),
        F.countDistinct("transaction_id").alias("orders_with_sales"),
        F.sum("quantity").alias("units"),
        F.sum("returned_units").alias("returned_units"),
        F.sum(F.col("over_return").cast("long")).alias("over_return_lines"),
        *(F.sum(name).alias(name) for name in ("recorded_sales", "refunds", "net_sales", "gross_profit")),
    )
    return (
        totals.join(products.select("department_id", "department").distinct(), "department_id")
        .join(stores.select("region_id", "region").distinct(), "region_id")
        .withColumn("gross_margin", F.try_divide(F.col("gross_profit"), F.col("recorded_sales")))
    )


def build_gold_models(bronze, silver, gold):
    dates = date_dimension(bronze.read("date_dim"))
    products = product_dimension(
        bronze.read("products"), category_departments(bronze.read("categories"))
    )
    stores = store_dimension(
        bronze.read("stores"), bronze.read("districts"), bronze.read("regions"),
    )
    gold.write("dim_date", dates)
    gold.write("dim_product", products)
    gold.write("dim_store", stores)

    products = gold.read("dim_product")
    stores = gold.read("dim_store")
    fact = sale_fact(silver.read("sale_items"), silver.read("orders"), products, stores)
    gold.write("fact_sale_items", fact)
    gold.write("daily_department_region_kpis", daily_department_region(gold.read("fact_sale_items"), products, stores))
