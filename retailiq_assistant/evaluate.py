"""Evaluate the RetailIQ Gold or planning tools on pinned Maycee questions."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

from .agent import AssistantUnavailable, RetailAssistant
from .planning import PlanningQueries, TOOL_NAME
from .queries import GoldQueries, QueryError


def compare_value(result, check):
    current = result
    for element in check["path"].split("."):
        current = current[int(element)] if isinstance(current, list) else current[element]
    expected = check["equals"]
    if "tolerance" in check:
        return abs(Decimal(str(current)) - Decimal(str(expected))) <= Decimal(str(check["tolerance"]))
    return current == expected


def matches(case, result):
    try:
        if not all(compare_value(result, check) for check in case["checks"]):
            return False
        arguments = case["arguments"]
        if case["tool"] == TOOL_NAME:
            expected_filters = {key: arguments.get(key) for key in ("budget_pct", "scenario")}
            return (
                result["filters"] == expected_filters
                and len(result["rows"]) == case["row_count"]
                and [source["file"] for source in result["sources"]] ==
                    ["run.json", "allocation_summary.csv", "weekly_orders.csv"]
                and all(re.fullmatch("[0-9a-f]{64}", source["sha256"]) for source in result["sources"])
            )
        return (
            result["period"] == {key: arguments[key] for key in ("start", "end")}
            and result["filters"] == {key: arguments.get(key) for key in ("department", "region")}
            and result.get("metric") == arguments.get("metric")
        )
    except (KeyError, IndexError, TypeError):
        return False


def run_case(case, assistant, use_model=False):
    if use_model:
        result = assistant.ask(case["question"])
        if "error" in case:
            return not result["evidence"] and case["error"] in result["answer"]
        return any(evidence["tool"] == case["tool"] and matches(case, evidence) for evidence in result["evidence"])
    try:
        result = assistant.run_tool(case["tool"], case["arguments"])
    except QueryError as error:
        return "error" in case and case["error"] in str(error)
    return "error" not in case and matches(case, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("artifacts/lakehouse"))
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--planning", type=Path, help="Weekly purchase simulation report directory")
    parser.add_argument("--cases", type=Path, help="Question suite JSON. Defaults to the suite for the selected report.")
    parser.add_argument("--ai", action="store_true", help="Evaluate routing through the configured OpenAI model")
    args = parser.parse_args()
    default_cases = "retailiq_planning_questions.json" if args.planning else "retailiq_questions.json"
    cases = json.loads((args.cases or Path("evals") / default_cases).read_text(encoding="utf-8"))
    if not args.comparison and any(case["tool"] == "refund_impact" for case in cases):
        parser.error("The refund evaluation cases require --comparison. See docs/assistant.md for the demo batch.")
    if not args.planning and any(case["tool"] == TOOL_NAME for case in cases):
        parser.error("The planning evaluation cases require --planning. See docs/assistant.md.")
    queries = GoldQueries(args.snapshot, args.comparison)
    try:
        planning = PlanningQueries(args.planning, queries.base.lineage["source"]["revision"]) if args.planning else None
    except ValueError as error:
        parser.error(str(error))
    assistant = (RetailAssistant.from_environment(queries, planning=planning) if args.ai
                 else RetailAssistant(queries, planning=planning))
    if args.ai and not assistant.client:
        parser.error("--ai requires OPENAI_API_KEY")
    passed = 0
    for case in cases:
        try:
            success = run_case(case, assistant, use_model=args.ai)
        except AssistantUnavailable as error:
            parser.exit(1, f"Model evaluation stopped: {error}\n")
        passed += success
        print(f"{'PASS' if success else 'FAIL'}  {case['id']}")
    label = "model routing" if args.ai else "planning query" if args.planning else "Gold query"
    print(f"{passed}/{len(cases)} {label} cases passed")
    if passed != len(cases):
        parser.exit(1)


if __name__ == "__main__":
    main()
