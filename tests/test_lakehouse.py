"""Exercise the local Delta pipeline against small synthetic Parquet inputs."""

from argparse import ArgumentTypeError
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("delta")
import pyarrow as pa
import pyarrow.parquet as pq
from delta.tables import DeltaTable

from retailiq_lakehouse.__main__ import spark_session
from retailiq_lakehouse.delta_io import read_delta
from retailiq_lakehouse.gold import GOLD_MODEL_LINEAGE, category_departments
from retailiq_lakehouse.incremental import apply_return_batch
from retailiq_lakehouse.pipeline import PRIMARY_KEYS, build_snapshot
from retailiq_lakehouse import unity_catalog
from retailiq_lakehouse.unity_catalog import publish_managed_snapshot, volume_root


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    cache = os.environ.get("RETAILIQ_SPARK_IVY")
    session = spark_session(
        "local[2]", Path(cache) if cache else tmp_path_factory.mktemp("ivy"),
        warehouse_dir=tmp_path_factory.mktemp("warehouse"),
    )
    yield session
    session.stop()


@pytest.fixture
def source(tmp_path):
    tables = {name: {key: [f"{name}-1"]} for name, key in PRIMARY_KEYS.items()}
    tables.update({
        "categories": {
            "category_id": ["electronics", "audio", "headphones", "clothing"],
            "name": ["Electronics", "Audio", "Headphones", "Clothing"],
            "parent_category_id": [None, "electronics", "audio", None],
        },
        "date_dim": {
            "date_id": ["d1", "d2", "d3"],
            "date": ["2019-01-01", "2019-01-02", "2019-01-03"],
        },
        "districts": {
            "district_id": ["districts-1", "districts-2"],
            "name": ["Brisbane", "Hobart"],
            "region_id": ["qld", "tas"],
        },
        "products": {
            "product_id": ["products-1", "products-2"],
            "name": ["Wireless headphones", "Blue shirt"],
            "category_id": ["headphones", "clothing"],
        },
        "regions": {"region_id": ["qld", "tas"], "name": ["QLD", "TAS"]},
        "stores": {
            "store_id": ["stores-1", "stores-2"],
            "name": ["Shop 1", "Shop 2"],
            "store_type": ["Urban", "Urban"],
            "district_id": ["districts-1", "districts-2"],
        },
        "transactions": {
            "transaction_id": ["t1", "t2"],
            "store_id": ["stores-1", "stores-2"],
            "customer_id": ["customers-1", "00000000-0000-0000-0000-000000000000"],
            "date_id": ["d1", "d3"],
            "partition_date": ["2019-01-01", "2019-01-03"],
            "transaction_date": ["2019-01-01 00:15:00", "2019-01-03 00:30:00"],
            "total_amount": [20.0, 15.0],
        },
        "items": {
            "item_id": ["i1", "i2"],
            "transaction_id": ["t1", "t2"],
            "product_id": ["products-1", "products-2"],
            "partition_date": ["2019-01-01", "2019-01-03"],
            "quantity": [2, 1],
            "unit_price": [12.0, 15.0],
            "cost_unit_price": [3.0, 7.0],
            "discount_amount": [2.0, 0.0],
            "line_total": [20.0, 15.0],
            "gross_profit": [14.0, 8.0],
        },
        "returns": {
            "return_id": ["r1", "r2"],
            "transaction_id": ["t1", "t1"],
            "item_id": ["i1", "i1"],
            "return_date": ["2019-01-02", "2019-01-03"],
            "quantity_returned": [1, 2],
            "refund_amount": [10.0, 20.0],
        },
    })
    data = tmp_path / "raw"
    manifest = tmp_path / "manifest.json"
    hashes = {}
    for name, columns in tables.items():
        path = data / "data" / name / "sample.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(pa.table(columns), path)
        hashes[str(path.relative_to(data / "data"))] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"source": "test fixture", "revision": "test", "sha256": hashes}))
    return data, manifest


def test_delta_snapshot(spark, source, tmp_path):
    data, manifest = source
    output = tmp_path / "lakehouse"
    build_snapshot(spark, data, manifest, output)

    assert {p.name for p in (output / "bronze").iterdir()} == set(PRIMARY_KEYS)
    tables = [*(output / "bronze").iterdir(), *(output / "silver").iterdir(),
              output / "gold" / "daily_retail_kpis"]
    assert all((p / "_delta_log").is_dir() for p in tables)
    result = read_delta(spark, output / "silver" / "orders")
    assert "customer_id" not in result.columns
    assert [row.identified_customer for row in result.orderBy("sale_date").collect()] == [True, False]

    rows = read_delta(spark, output / "gold" / "daily_retail_kpis").orderBy("sale_date").collect()
    assert [row.sale_date for row in rows] == [date(2019, 1, day) for day in (1, 2, 3)]
    assert [row.orders for row in rows] == [1, 0, 1]
    assert [row.recorded_sales for row in rows] == [Decimal("20"), Decimal("0"), Decimal("15")]
    assert [row.refunds for row in rows] == [Decimal("30"), Decimal("0"), Decimal("0")]
    assert [row.net_sales for row in rows] == [Decimal("-10"), Decimal("0"), Decimal("15")]
    assert [row.gross_profit for row in rows] == [Decimal("14"), Decimal("0"), Decimal("8")]
    assert [row.over_return_lines for row in rows] == [1, 0, 0]

    dates = read_delta(spark, output / "gold/dim_date").orderBy("sale_date").collect()
    assert [row.iso_weekday for row in dates] == [2, 3, 4]
    product = read_delta(spark, output / "gold/dim_product").where("product_id = 'products-1'").first()
    assert (product.category, product.department) == ("Headphones", "Electronics")
    store = read_delta(spark, output / "gold/dim_store").where("store_id = 'stores-2'").first()
    assert (store.district, store.region_id, store.region) == ("Hobart", "tas", "TAS")
    fact = read_delta(spark, output / "gold/fact_sale_items").orderBy("sale_date").collect()
    assert [(row.item_id, row.product_id, row.store_id) for row in fact] == [
        ("i1", "products-1", "stores-1"), ("i2", "products-2", "stores-2"),
    ]
    segments = read_delta(spark, output / "gold/daily_department_region_kpis").orderBy("sale_date").collect()
    assert [(row.department, row.region, row.orders_with_sales) for row in segments] == [
        ("Electronics", "QLD", 1), ("Clothing", "TAS", 1),
    ]
    assert [row.refunds for row in segments] == [Decimal("30"), Decimal("0")]
    assert float(segments[0].gross_margin) == pytest.approx(0.7)

    lineage = json.loads((output / "lineage.json").read_text())
    assert len(lineage["source"]["sha256"]) == 13
    assert "silver/orders" in lineage["gold"]["gold/daily_retail_kpis"]
    assert GOLD_MODEL_LINEAGE.keys() <= lineage["gold"].keys()
    with pytest.raises(FileExistsError, match="Choose a new output directory"):
        build_snapshot(spark, data, manifest, output)


def test_checksum_mismatch_leaves_no_snapshot(source, tmp_path):
    data, manifest = source
    (data / "data" / "items" / "sample.parquet").write_bytes(b"corrupted")
    output = tmp_path / "lakehouse"
    with pytest.raises(ValueError, match="checksum mismatch: items/"):
        build_snapshot(None, data, manifest, output)
    assert not output.exists()


def test_duplicate_key_leaves_no_partial_snapshot(spark, source, tmp_path):
    data, manifest = source
    file = data / "data" / "categories" / "sample.parquet"
    pq.write_table(pa.table({
        "category_id": ["duplicate", "duplicate"], "name": ["First", "Second"],
        "parent_category_id": pa.array([None, None], type=pa.string()),
    }), file)
    updated = json.loads(manifest.read_text())
    updated["sha256"]["categories/sample.parquet"] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(updated))

    output = tmp_path / "lakehouse"
    with pytest.raises(ValueError, match="categories: primary key"):
        build_snapshot(spark, data, manifest, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".retailiq-*"))


@pytest.mark.parametrize(("parents", "message"), [
    (("b", "a"), "cycle"),
    (("unknown", None), "unknown parent"),
])
def test_category_departments_reject_invalid_hierarchy(spark, parents, message):
    categories = spark.createDataFrame(
        [("a", "A", parents[0]), ("b", "B", parents[1])],
        "category_id string, name string, parent_category_id string",
    )
    with pytest.raises(ValueError, match=message):
        category_departments(categories)


def test_managed_snapshot_uses_catalog_tables_and_publishes_marker_last(spark, source, monkeypatch):
    data, manifest = source
    target_manifest = data / "data-source.json"
    target_manifest.write_bytes(manifest.read_bytes())
    catalog = "spark_catalog"
    aborted_id = "retailiq_aborted"
    broken = json.loads(manifest.read_text())
    broken["sha256"]["items/sample.parquet"] = "0" * 64
    target_manifest.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="Input checksum mismatch: items/"):
        publish_managed_snapshot(spark, data, catalog, aborted_id)
    assert not spark.catalog.databaseExists(f"{catalog}.{aborted_id}_bronze")

    target_manifest.write_bytes(manifest.read_bytes())
    snapshot = "retailiq_catalog_test"
    marker = publish_managed_snapshot(spark, data, catalog, snapshot)
    result = spark.table(marker).first()
    assert result.snapshot_id == snapshot and result.published_at
    assert json.loads(result.lineage_json)["source"]["sha256"] == json.loads(manifest.read_text())["sha256"]
    assert spark.table(f"{catalog}.{snapshot}_bronze.transactions").count() == 2
    rows = spark.table(f"{catalog}.{snapshot}_gold.daily_retail_kpis").orderBy("sale_date").collect()
    assert [row.refunds for row in rows] == [Decimal("30"), Decimal("0"), Decimal("0")]
    assert spark.catalog.getTable(f"{catalog}.{snapshot}_gold.fact_sale_items").tableType == "MANAGED"
    with pytest.raises(FileExistsError, match="Snapshot namespace already exists"):
        publish_managed_snapshot(spark, data, catalog, snapshot)

    def fail_during_build(spark, files, bronze, silver, gold):
        raise RuntimeError("simulated data table failure")

    monkeypatch.setattr(unity_catalog, "build_layers", fail_during_build)
    partial = "retailiq_partial"
    with pytest.raises(RuntimeError, match="simulated data table failure"):
        publish_managed_snapshot(spark, data, catalog, partial)
    assert spark.catalog.databaseExists(f"{catalog}.{partial}_gold")
    assert not spark.catalog.tableExists(f"{catalog}.{partial}_gold.snapshot_manifest")


def test_managed_entry_point_accepts_only_complete_volume_paths():
    assert volume_root("/Volumes/demo/raw/maycee/data-copy") == Path("/Volumes/demo/raw/maycee/data-copy")
    for value in ("data/raw", "/Volumes/demo/raw", "/Volumes/demo/raw/../maycee"):
        with pytest.raises(ArgumentTypeError, match="Expected /Volumes/"):
            volume_root(value)


@pytest.fixture
def return_batch(tmp_path):
    data = tmp_path / "refunds"
    file = data / "data" / "returns" / "batch.parquet"
    file.parent.mkdir(parents=True)
    manifest = data / "batch.json"

    def write_batch(second_item="i2"):
        events = {
            "return_id": ["r3", "r2"],
            "transaction_id": ["t1", "t2"],
            "item_id": ["i1", second_item],
            "return_date": ["2019-01-05", "2019-01-05"],
            "quantity_returned": [1, 1],
            "refund_amount": [10.0, 15.0],
        }
        pq.write_table(pa.table(events), file)
        manifest.write_text(json.dumps({
            "batch_id": "late-2019-01-05",
            "sha256": {"returns/batch.parquet": sha256(file.read_bytes()).hexdigest()},
        }))
        return data, manifest

    return write_batch


def test_incremental_returns_move_refund_and_can_be_replayed(spark, source, return_batch, tmp_path):
    base = tmp_path / "base"
    build_snapshot(spark, *source, base)
    output = tmp_path / "with-refunds"
    data, manifest = return_batch(second_item="missing")
    with pytest.raises(ValueError, match="invalid quantity, date, refund amount, or linked sale"):
        apply_return_batch(spark, base, data, manifest, output)
    assert not output.exists()

    data, manifest = return_batch()
    assert apply_return_batch(spark, base, data, manifest, output) == output

    gold = "gold/daily_retail_kpis"
    original = read_delta(spark, base / gold).orderBy("sale_date").collect()
    updated = read_delta(spark, output / gold).orderBy("sale_date").collect()
    assert [row.refunds for row in original] == [Decimal("30"), Decimal("0"), Decimal("0")]
    assert [row.refunds for row in updated] == [Decimal("20"), Decimal("0"), Decimal("15")]
    assert [row.net_sales for row in updated] == [Decimal("0")] * 3
    assert [row.over_return_lines for row in updated] == [0, 0, 0]
    assert [row.orders for row in updated] == [1, 0, 1]
    assert [row.sale_date for row in updated] == [row.sale_date for row in original]
    assert updated[1] == original[1]

    segments = read_delta(spark, output / "gold/daily_department_region_kpis").orderBy("sale_date").collect()
    assert [(row.department_id, row.region_id, row.refunds) for row in segments] == [
        ("electronics", "qld", Decimal("20")), ("clothing", "tas", Decimal("15")),
    ]
    gold_fact = read_delta(spark, output / "gold/fact_sale_items").orderBy("item_id").collect()
    assert [row.refunds for row in gold_fact] == [Decimal("20"), Decimal("15")]
    for name in ("fact_sale_items", "daily_department_region_kpis"):
        merge = DeltaTable.forPath(spark, str(output / "gold" / name)).history(1).first()
        assert merge.operation == "MERGE"
        assert merge.operationMetrics["numTargetRowsUpdated"] == "2"
        assert merge.operationMetrics["numTargetRowsInserted"] == "0"

    history = DeltaTable.forPath(spark, str(output / "bronze/returns")).history(1).first()
    assert history.operation == "MERGE"
    assert history.operationMetrics["numTargetRowsInserted"] == "1"
    assert history.operationMetrics["numTargetRowsUpdated"] == "1"
    assert read_delta(spark, output / "bronze/returns").count() == 3
    assert read_delta(spark, base / "bronze/returns").count() == 2

    assert apply_return_batch(spark, base, data, manifest, output) == output
    unused = tmp_path / "unneeded"
    assert apply_return_batch(spark, output, data, manifest, unused) == output
    assert not unused.exists()
    _, conflicting_manifest = return_batch(second_item="missing")
    with pytest.raises(ValueError, match="batch ID already used for different input"):
        apply_return_batch(spark, output, data, conflicting_manifest, unused)
    assert not unused.exists()
