"""Check historical planning evidence, local samples, and model routing."""

import csv
import hashlib
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("deltalake")

from retailiq_assistant.__main__ import create_app
from retailiq_assistant.agent import RetailAssistant
from retailiq_assistant.planning import CHANGES, SCENARIOS, TOOL_NAME, PlanningQueries
from retailiq_assistant.queries import QueryError

pytest_plugins = ("test_assistant",)


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "planning"
    path.mkdir()
    (path / "run.json").write_text(json.dumps({
        "mode": "weekly_purchase_budget", "revision": "fixture", "budget_tiers_pct": [80, 100],
        "holdout_weeks": 1, "selected_skus_per_fold": 30,
    }))
    with (path / "allocation_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["budget_pct", "scenario", "folds", "joint_win_folds", *CHANGES])
        for tier in (80, 100):
            for scenario in SCENARIOS:
                writer.writerow([tier, scenario, 1, 0, 1.35, 3.70, 2.21, 0.63])
    with (path / "weekly_orders.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["budget_pct", "scenario", "holdout_from", "review_day", "allocator", "review_date",
                         "purchase_cents", "cap_cents"])
        for tier in (80, 100):
            for scenario in SCENARIOS:
                writer.writerow([tier, scenario, "2019-12-23", 0, "proportional", "2019-12-23", 85, 100])
                writer.writerow([tier, scenario, "2019-12-23", 0, "shortage_priority", "2019-12-23", 100, 100])
    return path


def test_planning_reads_exact_values_with_traceable_scope(report):
    planning = PlanningQueries(report, "fixture")
    result = planning.run(80, "base")
    row, = result["rows"]
    assert row["mean_fill_change_pp"] == 1.35
    assert row["mean_cost_change_pct"] == 3.70
    assert row["cap_breaches"] == "0 / 2"
    assert result["period"] == {"start": "2019-12-23", "end": "2019-12-29"}
    for source in result["sources"]:
        assert source["sha256"] == hashlib.sha256((report / source["file"]).read_bytes()).hexdigest()
    assert len(planning.run()["rows"]) == 6
    with pytest.raises(QueryError, match="Choose a weekly budget"):
        planning.run(True, "lead_delay_7d")
    with pytest.raises(QueryError, match="lead delay"):
        planning.run(80, ["base"])


def test_planning_mismatched_revision_and_incomplete_reviews(report):
    with pytest.raises(ValueError, match="same dataset revision"):
        PlanningQueries(report, "different")
    weekly = report / "weekly_orders.csv"
    weekly.write_text("\n".join(weekly.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="complete folds"):
        PlanningQueries(report, "fixture")


def test_planning_samples_work_offline(queries, report):
    app = create_app(queries, RetailAssistant(queries, planning=PlanningQueries(report, "fixture")))
    with app.test_client() as client:
        config = client.get("/api/config").json
        assert config["planning_enabled"] and not config["ai_enabled"]
        response = client.post("/api/ask", json={"preset": "planning"})
        assert response.status_code == 200
        assert response.json["evidence"][0]["tool"] == TOOL_NAME
        assert "+1.35 percentage points" in response.json["answer"]
        assert "0 cap breaches across 2" in response.json["answer"]
        response = client.post("/api/ask", json={"preset": "planning_stress"})
        assert response.json["evidence"][0]["rows"][0]["scenario"] == "lead_delay_7d"


def test_chinese_model_route_uses_local_aggregates(queries, report):
    def create(**kwargs):
        assert [tool["name"] for tool in kwargs["tools"]][-1] == TOOL_NAME
        assert all(item["role"] == "user" for item in kwargs["input"])
        call = SimpleNamespace(
            type="function_call", name=TOOL_NAME, call_id="1",
            arguments=json.dumps({"budget_pct": 80, "scenario": "base"}),
        )
        return SimpleNamespace(output=[call], output_text="Unverified 99.99")

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assistant = RetailAssistant(queries, client, planning=PlanningQueries(report, "fixture"))
    result = assistant.ask("80%预算下缺货优先表现怎么样？")
    assert "+1.35 个百分点" in result["answer"]
    assert "+3.70%" in result["answer"]
    assert "99.99" not in result["answer"]
    assert result["calls"][0]["name"] == TOOL_NAME
    assert result["evidence"][0]["rows"][0]["scenario"] == "base"
    with pytest.raises(QueryError, match="accepts"):
        assistant.run_tool(TOOL_NAME, {"path": "/tmp/other"})


def test_scope_validation_preserves_exact_coverage_and_rejects_subsets(report):
    planning = PlanningQueries(report, "fixture")
    result = planning.run(80, "base", start="2019-12-23", end="2019-12-29")
    assert result["rows"][0]["scenario"] == "base"
    with pytest.raises(QueryError, match="Date subsets"):
        planning.run(80, "base", start="2019-12-28")
    with pytest.raises(QueryError, match="SKU and region filters"):
        planning.run(80, "base", region="QLD")


def test_live_model_route_returns_scope_error_without_historical_evidence(queries, report):
    def create(**kwargs):
        tool = next(tool for tool in kwargs["tools"] if tool["name"] == TOOL_NAME)
        assert "live" in tool["parameters"]["required"]
        call = SimpleNamespace(
            type="function_call", name=TOOL_NAME, call_id="2",
            arguments=json.dumps({
                "budget_pct": None, "scenario": None, "start": None, "end": None,
                "sku": "SKU-001", "region": None, "live": True,
            }),
        )
        return SimpleNamespace(output=[call], output_text="Unverified live balances")

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    planning = PlanningQueries(report, "fixture")
    assistant = RetailAssistant(queries, client, planning=planning)
    result = assistant.ask("Place a purchase order today for SKU SKU-001.")
    assert not result["evidence"]
    assert "Live inventory and purchase execution are unavailable" in result["answer"]
    assert "live balances" not in result["answer"]


def test_evaluation_rejects_a_plausible_result_for_the_wrong_scenario(queries, report):
    from retailiq_assistant.evaluate import run_case

    planning = PlanningQueries(report, "fixture")
    case = {
        "tool": TOOL_NAME, "question": "Show the historical 80% lead-delay results.",
        "arguments": {"budget_pct": 80, "scenario": "lead_delay_7d"}, "row_count": 1,
        "checks": [{"path": "rows.0.folds", "equals": 1}],
    }
    assistant = RetailAssistant(queries, planning=planning)
    assert run_case(case, assistant)

    def wrong_route(_):
        return {"evidence": [planning.run(80, "base")], "answer": "The numeric results are valid."}

    assert not run_case(case, SimpleNamespace(ask=wrong_route), use_model=True)
