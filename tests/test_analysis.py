"""Unit tests and integration checks for the public Maycee release."""

import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from RetailIQ_Analysis import (
    KEYS,
    audit_tables,
    build_facts,
    commercial,
    customer_analytics,
    churn_model,
    demand_model,
    load_tables,
    safe_join,
)

ROOT = Path(__file__).resolve().parents[1]


def test_join_rejects_duplicate_dimension_key():
    with pytest.raises(AssertionError):
        safe_join(pd.DataFrame({"k": [1]}), pd.DataFrame({"k": [1, 1], "v": [2, 3]}), "k", ["v"])


def test_join_rejects_orphan():
    with pytest.raises(AssertionError):
        safe_join(pd.DataFrame({"k": [1, 2]}), pd.DataFrame({"k": [1], "v": [2]}), "k", ["v"])


def test_join_preserves_grain():
    left = pd.DataFrame({"k": [1, 1, 2]})
    right = pd.DataFrame({"k": [1, 2], "v": [5, 6]})
    assert safe_join(left, right, "k", ["v"]).v.tolist() == [5, 5, 6]


def test_parquet_directory_and_zip_match(tmp_path):
    raw = tmp_path / "raw"
    archive = tmp_path / "maycee.zip"
    with ZipFile(archive, "w") as zipped:
        for table, key in KEYS.items():
            path = raw / "data" / table / "train-0.parquet"
            path.parent.mkdir(parents=True)
            pd.DataFrame({key: [table]}).to_parquet(path, engine="pyarrow")
            zipped.write(path, Path("nested") / path.relative_to(raw))

    directory_tables, directory_hashes = load_tables(raw)
    zip_tables, zip_hashes = load_tables(archive)
    assert directory_hashes == zip_hashes
    for table in KEYS:
        pd.testing.assert_frame_equal(directory_tables[table], zip_tables[table])


def test_demand_temporal_holdout():
    idx = pd.date_range("2018-01-01", periods=250)
    daily = pd.DataFrame({"orders": 100 + np.arange(250) % 7 * 10}, index=idx)
    metrics, forecast = demand_model(daily)
    assert len(forecast) == 90 and forecast.index[0] == idx[-90]
    np.testing.assert_array_equal(forecast.naive.to_numpy(), daily.orders.shift(7).iloc[-90:].to_numpy())
    assert metrics["naive_mae"] == 0


@pytest.fixture(scope="module")
def public_data():
    configured = os.environ.get("RETAILIQ_DATA") or os.environ.get("RETAILIQ_ARCHIVE")
    source = Path(configured) if configured else ROOT / "data" / "raw"
    if not configured and not source.exists():
        pytest.skip("Download the Maycee dataset to data/raw for the integration checks")
    tables, hashes = load_tables(source)
    audit, _ = audit_tables(tables)
    items, orders, returns = build_facts(tables)
    return tables, hashes, audit, items, orders, returns


def test_public_data_reconciliation(public_data):
    tables, hashes, audit, items, orders, returns = public_data
    expected = json.loads((ROOT / "data-source.json").read_text(encoding="utf-8"))
    assert hashes == expected["sha256"]
    assert audit.rows.sum() == 598537
    assert len(items) == 420016 and len(orders) == 164968
    assert items.over_return.sum() == 130
    assert (~orders.identified).sum() == 33532
    assert items.line_total.sum() == pytest.approx(120708096.68, abs=0.01, rel=0)
    assert items.gross_profit.sum() == pytest.approx(69853023.67, abs=0.01, rel=0)
    assert items.net_sales.sum() == pytest.approx(119050143.85, abs=0.01, rel=0)
    assert items.line_total.sum() == pytest.approx(orders.total_amount.sum(), abs=0.01, rel=0)
    assert items.refund.sum() == pytest.approx(returns.refund_amount.sum(), abs=0.01, rel=0)

    _, _, _, hourly, departments, promotions, regions, _, phone = commercial(
        items, orders, returns, tables
    )
    assert departments.profit.idxmax() == "Electronics"
    assert departments.margin.idxmax() == "Clothing"
    assert regions.profit.idxmax() == "QLD"
    assert regions.profit_per_order.idxmax() == "TAS"
    by_promotion = promotions.profit_per_unit.unstack()
    assert by_promotion[True].lt(by_promotion[False]).all()
    assert phone.loc["2018Q3", ["size", "count"]].tolist() == [188, 0]
    assert hourly.sum().idxmax() == 16
    assert hourly.sum().max() == 7039


def test_public_model_evaluation(public_data):
    tables, _, _, items, orders, returns = public_data
    daily, *_ = commercial(items, orders, returns, tables)
    cohort, clusters = customer_analytics(orders)
    assert clusters.customers.sum() == 3139
    assert np.isnan(cohort.iloc[-1, 1])

    demand, _ = demand_model(daily)
    assert demand["train_days"] == 977 and demand["test_days"] == 90
    assert demand["mae"] == pytest.approx(28.66, abs=0.01)
    assert demand["naive_mae"] == pytest.approx(33.59, abs=0.01)
    assert demand["rmse"] == pytest.approx(49.18, abs=0.01)
    assert demand["naive_rmse"] == pytest.approx(59.16, abs=0.01)

    churn, _ = churn_model(orders)
    assert churn["train_rows"] == 41517 and churn["test_rows"] == 2936
    assert churn["roc_auc"] == pytest.approx(0.5063, abs=0.0001)
    assert churn["average_precision"] == pytest.approx(0.1988, abs=0.0001)
    assert churn["brier"] == pytest.approx(0.15987, abs=0.0001)
    assert churn["baseline_brier"] == pytest.approx(0.15973, abs=0.0001)
