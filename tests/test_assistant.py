"""Verify the Gold query contract and model tool loop without contacting an API."""

from datetime import date
from decimal import Decimal
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("deltalake")
from deltalake import write_deltalake
import pyarrow as pa

from retailiq_assistant.__main__ import create_app
from retailiq_assistant.agent import RetailAssistant
from retailiq_assistant.queries import GoldQueries, QueryError


@pytest.fixture
def queries(tmp_path):
    baseline, comparison = tmp_path / "baseline", tmp_path / "comparison"
    day = date(2019, 12, 31)
    lineage = {"source": {"revision": "fixture", "sha256": {}}}
    for path, increment in ((baseline, 0), (comparison, 3)):
        path.mkdir()
        (path / "lineage.json").write_text(json.dumps({
            **lineage, "return_batches": [{"batch_id": "fixture-refund"}] if increment else [],
        }))
        gold = path / "gold"
        tables = {
            "dim_product": {"product_id": ["p1", "p2"], "department": ["Clothing", "Electronics"]},
            "dim_store": {"store_id": ["s1"], "region": ["QLD"]},
            "daily_retail_kpis": {
                "sale_date": [day], "orders": [1], "recorded_sales": [Decimal("20.00")],
                "refunds": [Decimal(increment)], "net_sales": [Decimal(20 - increment)],
                "gross_profit": [Decimal("12.00")],
            },
            "fact_sale_items": {
                "sale_date": [day, day], "product_id": ["p1", "p2"], "store_id": ["s1", "s1"],
                "transaction_id": ["t1", "t1"], "recorded_sales": [Decimal("10.00")] * 2,
                "refunds": [Decimal(increment), Decimal(0)], "net_sales": [Decimal(10 - increment), Decimal(10)],
                "gross_profit": [Decimal("8.00"), Decimal("4.00")],
            },
            "daily_department_region_kpis": {
                "sale_date": [day, day], "department_id": ["d1", "d2"], "region_id": ["r1", "r1"],
                "department": ["Clothing", "Electronics"], "region": ["QLD", "QLD"],
                "recorded_sales": [Decimal("10.00")] * 2, "refunds": [Decimal(increment), Decimal(0)],
                "net_sales": [Decimal(10 - increment), Decimal(10)], "gross_profit": [Decimal("8.00"), Decimal("4.00")],
                "returned_units": [int(bool(increment)), 0], "over_return_lines": [0, 0],
            },
        }
        for name, columns in tables.items():
            write_deltalake(gold / name, pa.table(columns))
    return GoldQueries(baseline, comparison)


PERIOD = {"start": "2019-12-31", "end": "2019-12-31"}


def test_distinct_orders_by_grain_and_refund_receipt(queries):
    overall = queries.sales_kpis(**PERIOD)
    segment = queries.sales_kpis(**PERIOD, region="Queensland")
    ranking = queries.compare_segments(**PERIOD, group_by="department", metric="orders")
    assert overall["rows"][0]["orders"] == segment["rows"][0]["orders"] == 1
    assert [row["value"] for row in ranking["rows"]] == [1, 1]

    replay = queries.refund_impact(**PERIOD)
    assert replay["summary"]["total_groups"] == 1
    assert Decimal(replay["summary"]["total_net_sales_delta"]) == Decimal("-3")
    assert replay["rows"][0]["sale_date"] == "2019-12-31"
    assert [source["snapshot"] for source in replay["sources"]] == ["baseline", "comparison"]


def test_query_rejects_unsupported_parameters(queries):
    with pytest.raises(QueryError, match="covers"):
        queries.run("sales_kpis", {**PERIOD, "end": "2020-01-01"})
    with pytest.raises(QueryError, match="Unknown region"):
        queries.run("sales_kpis", {**PERIOD, "region": "Atlantis"})
    with pytest.raises(QueryError, match="Choose one of"):
        queries.run("compare_segments", {**PERIOD, "group_by": "department", "metric": "inventory"})


def test_web_presets_and_unconfigured_model(queries):
    app = create_app(queries, RetailAssistant(queries))
    with app.test_client() as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/config").json["ai_enabled"] is False
        replay = client.post("/api/ask", json={"preset": "refunds"}).json
        assert replay["mode"] == "sample"
        assert replay["evidence"][0]["summary"]["total_groups"] == 1
        assert client.post("/api/ask", json={"question": "How many orders?"}).status_code == 503
        assert client.get("/api/config", headers={"Host": "not-local.test"}).status_code == 400


def test_model_uses_validated_tool_result(queries):
    calls = []
    arguments = {**PERIOD, "department": None, "region": None}
    tool_call = SimpleNamespace(
        type="function_call", name="sales_kpis", call_id="query-1", arguments=json.dumps(arguments),
    )

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            assert kwargs["input"] == [{"role": "user", "content": "How many orders?"}]
            return SimpleNamespace(output=[tool_call])
        assert kwargs["input"][-1]["call_id"] == "query-1"
        assert json.loads(kwargs["input"][-1]["output"])["rows"][0]["orders"] == 1
        return SimpleNamespace(output=[], output_text="One order was recorded on December 31, 2019.")

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assistant = RetailAssistant(queries, client)
    result = assistant.ask("How many orders?")
    assert result["evidence"][0]["rows"][0]["orders"] == 1
    assert result["answer"].startswith("One order")
    assert all(call["store"] is False for call in calls)


def test_unverified_model_claim_is_not_returned(queries):
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: SimpleNamespace(
        output=[], output_text="There were 8,000 orders today.",
    )))
    result = RetailAssistant(queries, client).ask("How many orders today?")
    assert not result["evidence"]
    assert "8,000" not in result["answer"]
