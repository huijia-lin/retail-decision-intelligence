"""Run the local RetailIQ analysis assistant."""

import argparse
from decimal import Decimal
from pathlib import Path

from flask import Flask, jsonify, request

from .agent import AssistantUnavailable, RetailAssistant
from .planning import PlanningQueries, TOOL_NAME, planning_answer
from .queries import GoldQueries, METRICS, QueryError


def presets(queries, planning=None):
    year = str(queries.last.year)
    start, end = str(queries.first), str(queries.last)
    year_start = max(f"{year}-01-01", start)
    quarter_start = max(f"{year}-10-01", start)
    if quarter_start > end:
        quarter_start = year_start
    options = {
        "sales": {
            "label": f"Summarize {year} performance", "category": "Sales overview",
            "question": f"What were the orders, net sales and gross profit in {year}?",
            "tool": "sales_kpis", "args": {"start": year_start, "end": end},
        },
        "segments": {
            "label": "Find the strongest department", "category": "Store-region comparison",
            "question": f"Which department led gross profit in Queensland from {quarter_start} to {end}?",
            "tool": "compare_segments",
            "args": {"start": quarter_start, "end": end, "group_by": "department", "metric": "gross_profit", "region": "QLD"},
        },
    }
    if queries.comparison:
        options["refunds"] = {
            "label": "Replay a late refund", "category": "Snapshot comparison",
            "question": "Which original sale dates changed after the refund batch?",
            "tool": "refund_impact", "args": {"start": start, "end": end},
        }
    if planning:
        tier = min(planning.tiers)
        options["planning"] = {
            "label": f"Compare allocation at the {tier}% cap", "category": "Weekly purchase planning",
            "question": f"At the {tier}% weekly cap, how did shortage priority compare with proportional allocation?",
            "tool": TOOL_NAME, "args": {"budget_pct": tier, "scenario": "base"},
        }
        options["planning_stress"] = {
            "label": f"Test a seven-day supplier delay at {tier}%", "category": "Weekly purchase planning",
            "question": f"What happened with a seven-day lead delay at the {tier}% weekly purchase cap?",
            "tool": TOOL_NAME, "args": {"budget_pct": tier, "scenario": "lead_delay_7d"},
        }
    return options


def demo_answer(result):
    if result["tool"] == TOOL_NAME:
        return planning_answer(result)
    rows = result["rows"]
    if not rows:
        return "No matching changes were found for this period." if result["tool"] == "refund_impact" else "No matching sales were found."
    if result["tool"] == "sales_kpis":
        row, = rows
        return (f"The baseline recorded {row['orders']:,} orders, {Decimal(row['net_sales']):,.2f} in net sales, "
                f"and {Decimal(row['gross_profit']):,.2f} in pre-return gross profit.")
    if result["tool"] == "compare_segments":
        winner = rows[0]
        return f"{winner['segment']} ranked first by {METRICS[result['metric']].lower()} at {Decimal(str(winner['value'])):,.2f}."
    totals = result["summary"]
    groups = totals["total_groups"]
    label = "group" if groups == 1 else "groups"
    return (f"The batch changed {groups:,} original sale-day {label}. "
            f"Refunds changed by {Decimal(totals['total_refund_delta']):+,.2f} and "
            f"net sales by {Decimal(totals['total_net_sales_delta']):+,.2f}.")


def create_app(queries, assistant=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
    app.json.sort_keys = False
    assistant = assistant or RetailAssistant.from_environment(queries)
    options = presets(queries, assistant.planning)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/config")
    def configuration():
        return jsonify({
            "start": str(queries.first), "end": str(queries.last),
            "revision": queries.base.lineage["source"]["revision"],
            "ai_enabled": assistant.client is not None,
            "planning_enabled": assistant.planning is not None,
            "presets": [{"id": key, **{field: value for field, value in option.items() if field in ("label", "category", "question")}}
                        for key, option in options.items()],
        })

    @app.post("/api/ask")
    def ask():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send a question or pick a sample."), 400
        option_id = payload.get("preset")
        if isinstance(option_id, str) and option_id in options:
            option = options[option_id]
            try:
                result = assistant.run_tool(option["tool"], option["args"])
            except QueryError as error:
                return jsonify(error=str(error)), 422
            return jsonify(question=option["question"], answer=demo_answer(result), evidence=[result], mode="sample")
        question = payload.get("question")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
            return jsonify(error="Enter a question with up to 1,000 characters."), 400
        try:
            result = assistant.ask(question.strip())
        except AssistantUnavailable as error:
            return jsonify(error=str(error)), 503
        return jsonify(question=question.strip(), answer=result["answer"], evidence=result["evidence"], mode="ai")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("artifacts/lakehouse"))
    parser.add_argument("--comparison", type=Path, help="Successor snapshot with a new return batch")
    parser.add_argument("--planning", type=Path, help="Weekly purchase simulation report directory")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    if not (args.snapshot / "lineage.json").is_file():
        parser.error("Build a Gold snapshot first. See docs/assistant.md.")
    queries = GoldQueries(args.snapshot, args.comparison)
    try:
        planning = PlanningQueries(args.planning, queries.base.lineage["source"]["revision"]) if args.planning else None
    except ValueError as error:
        parser.error(str(error))
    app = create_app(queries, RetailAssistant.from_environment(queries, planning=planning))
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
