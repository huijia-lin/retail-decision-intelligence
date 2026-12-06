# Local Delta Lake runbook

RetailIQ reads the same pinned Maycee data as the analysis notebook. The local Spark pipeline writes a complete snapshot of three Delta layers.

| Layer | Tables | Grain and checks |
| --- | --- | --- |
| Bronze | 13 source tables | Parquet columns as supplied. Validate input SHA-256, primary-key types and uniqueness, and the types used downstream. |
| Silver | `sale_items`, `orders` | One row per sale line and one per transaction. Validate item arithmetic, order totals, dates and refund ownership. Sum multiple refund events before joining. Keep excess returns flagged and retain all recorded refunds. |
| Gold | `daily_retail_kpis`, `dim_date`, `dim_product`, `dim_store`, `fact_sale_items`, `daily_department_region_kpis` | Overall daily KPIs, a dimensional model, and daily KPIs by department and store region. Refunds are attributed to the original sale day. |

## Run

Use Python 3.12 and JDK 21. Complete the data download in the [README](../README.md) and install both requirements files in an activated environment.

```sh
python -m pip install -r requirements.txt -r requirements-lakehouse.txt
python -m retailiq_lakehouse --output artifacts/lakehouse
python -m pytest -q
```

The first run downloads Delta JVM dependencies from Maven. Set `JAVA_HOME` to a JDK 21 installation if Java cannot start. If Spark has trouble resolving the local hostname, set `SPARK_LOCAL_IP=127.0.0.1` before running. CI uses temporary synthetic fixtures for the lakehouse tests. The existing analysis integration tests run when the public release has been downloaded.

The default input is `data/raw/data/<table>/<shard>.parquet`. Supply `--data` to point at another directory with that layout and `--manifest` to point at its checksum manifest. Set `--ivy-cache` to share downloaded JARs across runs. Spark uses two local workers by default.

## Outputs and recovery

All three layers use local Delta paths. Keep snapshots under ignored `artifacts/` because Bronze preserves the original synthetic contact fields. Silver retains product, order, and store keys alongside a Boolean for identified orders. `lineage.json` maps source shard checksums and downstream table dependencies.

If a run fails a validation, correct the source copy and retry with the same output path. The pipeline stages the snapshot beside the requested destination and publishes it after all tables finish. Use a fresh output directory for a new snapshot. The CLI refuses to overwrite an existing snapshot.

## Gold tables and metrics

| Table | Grain and joins |
| --- | --- |
| `dim_date` | One row per `sale_date` in the source calendar, with year, quarter, month, and ISO weekday (Monday = 1). |
| `dim_product` | One row per `product_id`, with the leaf category and the root department. The pipeline checks the category hierarchy for missing parents and cycles. |
| `dim_store` | One row per `store_id`, with its district and region. Region describes the store geography. |
| `fact_sale_items` | One row per `item_id`. Join dates by `sale_date`, products by `product_id`, and stores by `store_id`. The fact also carries the resolved `department_id` and `region_id`. |
| `daily_retail_kpis` | One row per day between the first and last order, with zeros for days without orders. Recorded sales use order totals. |
| `daily_department_region_kpis` | One row per observed `sale_date`, `department_id`, and `region_id`. Recorded sales and gross profit use sale-line amounts. Days and combinations with no sale lines are absent. |

| KPI field | Meaning |
| --- | --- |
| `sale_date` | Calendar date of the original order. |
| `orders` | Number of orders recorded on that date, including anonymous orders. |
| `orders_with_sales` | Distinct orders with sale lines in the department and region. An order spanning departments counts in each department. Use `daily_retail_kpis.orders` for the overall count. |
| `sale_lines`, `units`, `returned_units` | Count of original sale lines, units sold, and observed units returned. |
| `recorded_sales` | Sum of recorded order totals or stored item sales at the table’s grain. |
| `refunds` | Sum of observed refunds on items sold on that date. |
| `net_sales` | Recorded sales less observed refunds. |
| `gross_profit` | Gross profit before returns. |
| `over_return_lines` | Sale lines with more total units returned than sold. |
| `gross_margin` | Pre-return gross profit divided by recorded sales within the segment. Compute it again from summed amounts when combining segments. |

## Apply a return batch

Place one or more return shards under `data/returns/` inside the batch directory. Each shard uses the same columns and Parquet types as the base Bronze returns table. A batch carries full rows for new or corrected return events. Corrections reuse the original `return_id`. The last successfully applied update to that ID supplies its values. Batch inputs can include late refund events for items sold in the base snapshot.

Create a JSON manifest with a unique `batch_id` and the SHA-256 of every shard, using paths relative to the batch's `data/` directory. For example, for a local file at `data/returns-batch/data/returns/late.parquet`:

```sh
python - <<'PY'
import hashlib
import json
from pathlib import Path

batch = Path("data/returns-batch")
shards = sorted((batch / "data" / "returns").glob("*.parquet"))
assert shards, "Add the return shards before creating a manifest"
hashes = {}
for shard in shards:
    with shard.open("rb") as stream:
        hashes[f"returns/{shard.name}"] = hashlib.file_digest(stream, "sha256").hexdigest()
(batch / "batch.json").write_text(json.dumps({"batch_id": "refunds-001", "sha256": hashes}))
PY

python -m retailiq_lakehouse \
  --base artifacts/lakehouse \
  --data data/returns-batch \
  --manifest data/returns-batch/batch.json \
  --output artifacts/lakehouse-refunds-001
```

The pipeline merges on `return_id`, recomputes refunds on the affected sale lines and orders, and merges the sale-line fact plus both Gold aggregates. A correction that moves a refund between items refreshes both original sale dates. To apply another batch, use the latest successful snapshot as `--base` and choose a new output path. If the base predates the dimensional tables, the next new refund batch builds them from its updated Bronze and Silver layers.

Re-running the same command reuses the existing output when its lineage matches. If the base already contains the batch with matching checksums, the CLI returns that base path. Reusing a batch ID with different checksums is an error. Failed runs leave previous snapshots usable. Local publication copies the three layer directories to a staging area, so allow disk space for a second snapshot even for a small batch. Keep the base snapshots read-only during the run.

This local incremental path handles return inserts and corrections. The [Databricks runbook](databricks.md) covers the separate full snapshot job for Unity Catalog managed tables.
