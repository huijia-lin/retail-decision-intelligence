"""Evaluate Gold tools on pinned Maycee questions. Use --ai to evaluate model routing."""

import argparse
from decimal import Decimal
import json
from pathlib import Path

from .agent import AssistantUnavailable, RetailAssistant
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
        return (
            result["period"] == {key: arguments[key] for key in ("start", "end")}
            and result["filters"] == {key: arguments.get(key) for key in ("department", "region")}
            and result.get("metric") == arguments.get("metric")
        )
    except (KeyError, IndexError, TypeError):
        return False


def run_case(case, queries, assistant):
    if assistant:
        result = assistant.ask(case["question"])
        if "error" in case:
            return not result["evidence"] and case["error"] in result["answer"]
        return any(evidence["tool"] == case["tool"] and matches(case, evidence) for evidence in result["evidence"])
    try:
        result = queries.run(case["tool"], case["arguments"])
    except QueryError as error:
        return "error" in case and case["error"] in str(error)
    return "error" not in case and matches(case, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("artifacts/lakehouse"))
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--cases", type=Path, default=Path("evals/retailiq_questions.json"))
    parser.add_argument("--ai", action="store_true", help="Send questions and aggregate results to the configured OpenAI model")
    args = parser.parse_args()
    queries = GoldQueries(args.snapshot, args.comparison)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not args.comparison and any(case["tool"] == "refund_impact" for case in cases):
        parser.error("The refund evaluation cases require --comparison. See docs/assistant.md for the demo batch.")
    assistant = RetailAssistant.from_environment(queries) if args.ai else None
    if assistant and not assistant.client:
        parser.error("--ai requires OPENAI_API_KEY")
    passed = 0
    for case in cases:
        try:
            success = run_case(case, queries, assistant)
        except AssistantUnavailable as error:
            parser.exit(1, f"Model evaluation stopped: {error}\n")
        passed += success
        print(f"{'PASS' if success else 'FAIL'}  {case['id']}")
    print(f"{passed}/{len(cases)} {'model routing' if assistant else 'Gold query'} cases passed")
    if passed != len(cases):
        parser.exit(1)


if __name__ == "__main__":
    main()
