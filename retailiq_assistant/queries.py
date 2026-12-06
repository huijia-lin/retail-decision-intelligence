"""Read only aggregate data from the Gold layer using parameterized queries."""

from datetime import date
from decimal import Decimal
import json
from pathlib import Path

from deltalake import DeltaTable
import duckdb


TABLES = ("daily_retail_kpis", "fact_sale_items", "dim_product", "dim_store", "daily_department_region_kpis")
METRICS = {
    "orders": "Orders", "recorded_sales": "Recorded sales", "refunds": "Refunds",
    "net_sales": "Net sales", "gross_profit": "Pre-return gross profit", "gross_margin": "Gross margin",
}
AMOUNTS = ("recorded_sales", "refunds", "net_sales", "gross_profit")
REGIONS = {
    "Queensland": "QLD", "昆士兰州": "QLD", "昆士兰": "QLD", "Victoria": "VIC", "维多利亚州": "VIC",
    "New South Wales": "NSW", "新南威尔士州": "NSW", "Western Australia": "WA", "西澳大利亚州": "WA",
    "South Australia": "SA", "南澳大利亚州": "SA", "Tasmania": "TAS", "塔斯马尼亚州": "TAS",
    "Australian Capital Territory": "ACT", "Northern Territory": "NT",
}


class QueryError(ValueError):
    """An unsupported or invalid question parameter."""


class GoldSnapshot:
    def __init__(self, path):
        path = Path(path)
        self.lineage = json.loads((path / "lineage.json").read_text(encoding="utf-8"))
        self.tables = {table: DeltaTable(str(path / "gold" / table)) for table in TABLES}

    def register(self, db, *tables, prefix=""):
        for table in tables:
            db.register(prefix + table, self.tables[table].to_pyarrow_dataset())

    def sources(self, label, *tables):
        return [
            {"table": f"gold/{table}", "version": self.tables[table].version(), "snapshot": label}
            for table in tables
        ]


def json_row(cursor):
    names = [field[0] for field in cursor.description]
    return [
        {
            name: str(value) if isinstance(value, (Decimal, date)) else value
            for name, value in zip(names, row)
        }
        for row in cursor.fetchall()
    ]


def period_filter(start, end, department, region):
    return [start, end, department, department, region, region]


FILTER = "sale_date BETWEEN ? AND ? AND (? IS NULL OR department = ?) AND (? IS NULL OR region = ?)"


class GoldQueries:
    def __init__(self, base_path, comparison_path=None):
        self.base = GoldSnapshot(base_path)
        self.comparison = GoldSnapshot(comparison_path) if comparison_path else None
        self.batch_ids = []
        if self.comparison:
            original = self.base.lineage
            updated = self.comparison.lineage
            history = original.get("return_batches", [])
            later = updated.get("return_batches", [])
            if original["source"] != updated["source"] or later[:len(history)] != history or len(later) <= len(history):
                raise ValueError("Comparison must be a descendant with a new return batch from the same source")
            self.batch_ids = [record["batch_id"] for record in later[len(history):]]
        with duckdb.connect(config={"threads": 2}) as db:
            self.base.register(db, "daily_retail_kpis", "dim_product", "dim_store")
            self.first, self.last = db.sql("SELECT MIN(sale_date), MAX(sale_date) FROM daily_retail_kpis").fetchone()
            if self.first is None:
                raise ValueError("The Gold snapshot has no sales days")
            self.departments = [row[0] for row in db.sql("SELECT DISTINCT department FROM dim_product ORDER BY 1").fetchall()]
            self.regions = [row[0] for row in db.sql("SELECT DISTINCT region FROM dim_store ORDER BY 1").fetchall()]

    def parameters(self, start, end, department, region):
        try:
            if not all(isinstance(value, str) for value in (start, end)):
                raise ValueError
            first, last = date.fromisoformat(start), date.fromisoformat(end)
            if start != first.isoformat() or end != last.isoformat():
                raise ValueError
        except ValueError:
            raise QueryError("Use dates in YYYY-MM-DD format.") from None
        if first > last:
            raise QueryError("The start date must be on or before the end date.")
        if first < self.first or last > self.last:
            raise QueryError(f"The synthetic snapshot covers {self.first} through {self.last}. Choose a period inside that range.")

        def resolve(value, choices, name):
            if value is None:
                return None
            if not isinstance(value, str):
                raise QueryError(f"{name} must be one of: {', '.join(choices)}.")
            canonical = {choice.casefold(): choice for choice in choices}
            if value.strip().casefold() not in canonical:
                raise QueryError(f"Unknown {name}. Available values: {', '.join(choices)}.")
            return canonical[value.strip().casefold()]

        if isinstance(region, str):
            aliases = {name.casefold(): code for name, code in REGIONS.items()}
            region = aliases.get(region.strip().casefold(), region)
        return first, last, resolve(department, self.departments, "department"), resolve(region, self.regions, "region")

    @staticmethod
    def result(start, end, department, region, columns, rows, sources, **extra):
        return {
            "period": {"start": start.isoformat(), "end": end.isoformat()},
            "filters": {"department": department, "region": region},
            "columns": columns, "rows": rows, "sources": sources, **extra,
        }

    @staticmethod
    def sales_sql(db):
        db.execute("""
            CREATE TEMP VIEW sales AS
            SELECT fact.*, product.department, store.region
            FROM fact_sale_items AS fact
            JOIN dim_product AS product USING (product_id)
            JOIN dim_store AS store USING (store_id)
        """)

    def sales_kpis(self, start, end, department=None, region=None):
        first, last, department, region = self.parameters(start, end, department, region)
        with duckdb.connect(config={"threads": 2}) as db:
            amounts = ", ".join(f"COALESCE(SUM({name}), 0) AS {name}" for name in AMOUNTS)
            if department or region:
                tables = ("fact_sale_items", "dim_product", "dim_store")
                self.base.register(db, *tables)
                self.sales_sql(db)
                rows = json_row(db.execute(
                    f"SELECT COUNT(DISTINCT transaction_id) AS orders, {amounts} FROM sales WHERE {FILTER}",
                    period_filter(first, last, department, region),
                ))
            else:
                tables = ("daily_retail_kpis",)
                self.base.register(db, *tables)
                rows = json_row(db.execute(
                    f"SELECT COALESCE(SUM(orders), 0) AS orders, {amounts} FROM daily_retail_kpis "
                    "WHERE sale_date BETWEEN ? AND ?", [first, last]
                ))
        columns = {name: METRICS[name] for name in ("orders", *AMOUNTS)}
        return self.result(first, last, department, region, columns, rows, self.base.sources("baseline", *tables))

    def compare_segments(self, start, end, group_by, metric, department=None, region=None):
        first, last, department, region = self.parameters(start, end, department, region)
        if group_by not in ("department", "region"):
            raise QueryError("Group by department or region.")
        if not isinstance(metric, str) or metric not in METRICS:
            raise QueryError(f"Choose one of these metrics: {', '.join(METRICS)}.")
        with duckdb.connect(config={"threads": 2}) as db:
            if metric == "orders":
                tables = ("fact_sale_items", "dim_product", "dim_store")
                self.base.register(db, *tables)
                self.sales_sql(db)
                relation, value = "sales", "COUNT(DISTINCT transaction_id)"
            else:
                tables = ("daily_department_region_kpis",)
                self.base.register(db, *tables)
                relation = "daily_department_region_kpis"
                if metric == "gross_margin":
                    value = "SUM(gross_profit) / NULLIF(SUM(recorded_sales), 0)"
                else:
                    value = f"SUM({metric})"
            rows = json_row(db.execute(
                f"SELECT {group_by} AS segment, {value} AS value FROM {relation} WHERE {FILTER} "
                "GROUP BY segment ORDER BY value DESC NULLS LAST, segment",
                period_filter(first, last, department, region),
            ))
        return self.result(
            first, last, department, region, {"segment": group_by.title(), "value": METRICS[metric]}, rows,
            self.base.sources("baseline", *tables), metric=metric,
            note="Orders are distinct within each group. An order can appear in more than one department."
                 if metric == "orders" else None,
        )

    def refund_impact(self, start, end, department=None, region=None):
        first, last, department, region = self.parameters(start, end, department, region)
        if not self.comparison:
            raise QueryError("Load a comparison snapshot to replay a refund batch.")
        table = "daily_department_region_kpis"
        with duckdb.connect(config={"threads": 2}) as db:
            self.base.register(db, table, prefix="before_")
            self.comparison.register(db, table, prefix="after_")
            rows = json_row(db.execute(f"""
                WITH changes AS (
                    SELECT after.sale_date, after.department, after.region,
                           before.refunds AS refunds_before, after.refunds AS refunds_after,
                           after.refunds - before.refunds AS refund_delta,
                           after.net_sales - before.net_sales AS net_sales_delta,
                           after.returned_units - before.returned_units AS returned_units_delta,
                           after.over_return_lines - before.over_return_lines AS over_return_lines_delta
                    FROM after_{table} AS after
                    JOIN before_{table} AS before USING (sale_date, department_id, region_id)
                    WHERE after.refunds <> before.refunds OR after.returned_units <> before.returned_units
                          OR after.over_return_lines <> before.over_return_lines
                )
                SELECT *, COUNT(*) OVER () AS total_groups,
                       SUM(refund_delta) OVER () AS total_refund_delta,
                       SUM(net_sales_delta) OVER () AS total_net_sales_delta
                FROM changes WHERE {FILTER}
                ORDER BY ABS(refund_delta) DESC, sale_date, department, region
                LIMIT 12
            """, period_filter(first, last, department, region)))
        summary = {name: rows[0][name] if rows else default for name, default in (
            ("total_groups", 0), ("total_refund_delta", "0.00"), ("total_net_sales_delta", "0.00"),
        )}
        columns = {
            "sale_date": "Original sale date", "department": "Department", "region": "Region",
            "refunds_before": "Refunds before", "refunds_after": "Refunds after",
            "refund_delta": "Refund change", "net_sales_delta": "Net sales change",
            "returned_units_delta": "Returned units change", "over_return_lines_delta": "Excess-return line change",
        }
        return self.result(
            first, last, department, region, columns, [{name: row[name] for name in columns} for row in rows],
            self.base.sources("baseline", table) + self.comparison.sources("comparison", table),
            summary=summary, batch_ids=self.batch_ids,
            note="Refunds are attributed to the original sale date. Up to 12 affected groups are shown.",
        )

    def run(self, name, arguments):
        handlers = {
            "sales_kpis": self.sales_kpis, "compare_segments": self.compare_segments, "refund_impact": self.refund_impact,
        }
        if name not in handlers:
            raise QueryError("Unknown tool.")
        if not isinstance(arguments, dict):
            raise QueryError("Tool arguments must be an object.")
        try:
            return {"tool": name, **handlers[name](**arguments)}
        except TypeError as error:
            raise QueryError("Invalid tool arguments.") from error
