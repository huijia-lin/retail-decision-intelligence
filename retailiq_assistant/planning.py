"""Expose weekly procurement simulation evidence to the read-only assistant."""

import csv
from datetime import date, timedelta
import hashlib
import io
import json
import math
from pathlib import Path

from .queries import QueryError


TOOL_NAME = "planning_budget"
SCOPE_FIELDS = ("start", "end", "sku", "region", "live")
SCENARIOS = {
    "base": ("Base demand", "基础情景"),
    "lead_delay_7d": ("Lead time +7 days", "交期延迟 7 天"),
    "demand_up_20pct": ("Demand +20%", "需求增加 20%"),
}
CHANGES = {
    "mean_fill_change_pp": "Mean fill change (pp)",
    "mean_cost_change_pct": "Mean cost change (%)",
    "pooled_fill_change_pp": "Pooled fill change (pp)",
    "pooled_cost_change_pct": "Pooled cost change (%)",
}
COLUMNS = {
    "budget_pct": "Weekly cap (%)", "scenario_label": "Scenario",
    **CHANGES, "joint_wins": "Joint wins / folds", "cap_breaches": "Cap breaches / reviews",
}


class PlanningQueries:
    def __init__(self, path, source_revision):
        path = Path(path)
        self.sources = []

        def read(name):
            data = (path / name).read_bytes()
            self.sources.append({"file": name, "sha256": hashlib.sha256(data).hexdigest()})
            return data.decode("utf-8")

        try:
            metadata = json.loads(read("run.json"))
            mode, revision = metadata["mode"], metadata["revision"]
            if mode != "weekly_purchase_budget":
                raise ValueError("Use the results from --weekly-budget.")
            if revision != source_revision:
                raise ValueError("Planning and Gold must use the same dataset revision.")
            self.revision = revision
            tiers = metadata["budget_tiers_pct"]
            weeks = metadata["holdout_weeks"]
            self.sku_count = metadata["selected_skus_per_fold"]
            if (not tiers or any(type(tier) is not int or tier <= 0 for tier in tiers)
                    or len(set(tiers)) != len(tiers) or type(weeks) is not int or weeks < 1
                    or type(self.sku_count) is not int or self.sku_count < 1):
                raise ValueError("Invalid planning budget or fold metadata.")
            self.tiers = tuple(tiers)
            summary = list(csv.DictReader(io.StringIO(read("allocation_summary.csv"))))
            weekly = list(csv.DictReader(io.StringIO(read("weekly_orders.csv"))))
            self.rows, self.first, self.last = self._read_rows(summary, weekly, weeks)
        except (KeyError, TypeError, OSError, ValueError) as error:
            raise ValueError(f"Cannot load the weekly planning report: {error}") from error

    def _read_rows(self, summary, weekly, weeks):
        expected = {(tier, scenario) for tier in self.tiers for scenario in SCENARIOS}
        rows, reviews = {}, {key: {} for key in expected}
        for row in weekly:
            key = int(row["budget_pct"]), row["scenario"]
            fold = date.fromisoformat(row["holdout_from"])
            day = int(row["review_day"])
            allocator = row["allocator"]
            review = fold, day, allocator
            if (key not in reviews or review in reviews[key] or allocator not in {"proportional", "shortage_priority"}
                    or day not in range(0, weeks * 7, 7)
                    or date.fromisoformat(row["review_date"]) != fold + timedelta(days=day)):
                raise ValueError("Weekly order rows are invalid or duplicated.")
            spend, cap = int(row["purchase_cents"]), int(row["cap_cents"])
            if min(spend, cap) < 0:
                raise ValueError("Weekly spending and caps must be nonnegative.")
            reviews[key][review] = (cap, spend > cap)

        all_folds = None
        for row in summary:
            key = int(row["budget_pct"]), row["scenario"]
            if key not in expected or key in rows:
                raise ValueError("The allocation summary has invalid or duplicated scenarios.")
            tier, scenario = key
            entries = reviews[key]
            folds = {fold for fold, _, _ in entries}
            count, wins = int(row["folds"]), int(row["joint_win_folds"])
            if all_folds is None:
                all_folds = folds
            if not (count > 0 and count == len(folds) and folds == all_folds and 0 <= wins <= count
                    and len(entries) == count * weeks * 2):
                raise ValueError("Summary and weekly orders must cover the same complete folds.")
            caps = {}
            for (fold, _, _), (cap, _) in entries.items():
                if caps.setdefault(fold, cap) != cap:
                    raise ValueError("Compared allocators must have the same fixed weekly cap.")
            changes = {field: float(row[field]) for field in CHANGES}
            if not all(math.isfinite(delta) for delta in changes.values()):
                raise ValueError("Planning comparisons need finite metrics.")
            breaches = sum(over for _, over in entries.values())
            rows[key] = {
                "budget_pct": tier, "scenario": scenario, "scenario_label": SCENARIOS[scenario][0],
                **changes, "folds": count, "joint_win_folds": wins, "joint_wins": f"{wins} / {count}",
                "review_count": len(entries), "over_cap_count": breaches, "cap_breaches": f"{breaches} / {len(entries)}",
            }
        if rows.keys() != expected:
            raise ValueError("The allocation summary is missing a budget or scenario.")
        return rows, min(all_folds), max(all_folds) + timedelta(days=weeks * 7 - 1)

    def run(self, budget_pct=None, scenario=None, *, start=None, end=None, sku=None, region=None, live=False):
        if type(live) is not bool:
            raise QueryError("Specify whether the request concerns live operations.")
        if live:
            raise QueryError("Planning results cover a historical simulation. Live inventory and purchase execution are unavailable.")
        if sku is not None or region is not None:
            raise QueryError("Planning results cover the pooled SKU portfolio. SKU and region filters are unavailable.")
        if start not in (None, self.first.isoformat()) or end not in (None, self.last.isoformat()):
            raise QueryError(f"Planning results cover {self.first} through {self.last}. Date subsets are unavailable.")
        if budget_pct is not None and (type(budget_pct) is not int or budget_pct not in self.tiers):
            raise QueryError(f"Choose a weekly budget from {', '.join(map(str, self.tiers))} percent.")
        if scenario is not None and (not isinstance(scenario, str) or scenario not in SCENARIOS):
            raise QueryError("Choose base demand, a seven-day lead delay, or a 20% demand increase.")
        rows = [self.rows[tier, case] for tier in self.tiers for case in SCENARIOS
                if budget_pct in (None, tier) and scenario in (None, case)]
        return {
            "tool": TOOL_NAME, "revision": self.revision, "sku_count": self.sku_count,
            "period": {"start": self.first.isoformat(), "end": self.last.isoformat()},
            "filters": {"budget_pct": budget_pct, "scenario": scenario},
            "columns": COLUMNS, "rows": rows, "sources": self.sources,
            "note": "Shortage priority minus proportional allocation. Fold means weight each holdout equally. "
                    "Pooled changes weight by demand or cost totals. The simulated cap covers new weekly orders at "
                    "catalog prices. Costs include inventory holding and shortages. A joint win means lower cost "
                    "and higher fill in the same holdout.",
        }


def planning_answer(result, chinese=False):
    start, end = result["period"]["start"], result["period"]["end"]
    rows = result["rows"]
    if len(rows) > 1:
        if chinese:
            return f"表格比较了 {start} 至 {end} 回测中所选的预算与情景。正的满足率差值有利于缺货优先，负的成本差值表示缺货优先的模拟成本较低。"
        return (f"The table compares the selected budgets and scenarios from {start} to {end}. "
                "Positive fill changes favor shortage priority. Negative cost changes favor shortage priority.")
    row, = rows
    tier, scenario = row["budget_pct"], row["scenario"]
    fill, cost = row["mean_fill_change_pp"], row["mean_cost_change_pct"]
    pooled = row["pooled_cost_change_pct"]
    wins, folds = row["joint_win_folds"], row["folds"]
    breaches, reviews = row["over_cap_count"], row["review_count"]
    if chinese:
        return (f"在 {tier}% 周预算、{SCENARIOS[scenario][1]}下，缺货优先相对按比例分配的平均满足率变化为 "
                f"{fill:+.2f} 个百分点，平均模拟成本变化为 {cost:+.2f}%。合计成本变化为 {pooled:+.2f}%。"
                f"{folds} 个回测窗口中有 {wins} 个同时提高满足率并降低成本。{reviews} 次周度审核中有 {breaches} 次超出预算。")
    return (f"At the {tier}% weekly cap under {row['scenario_label'].lower()}, shortage priority changes "
            f"mean fill by {fill:+.2f} percentage points and mean cost by {cost:+.2f}% relative to proportional "
            f"allocation. Pooled cost changes by {pooled:+.2f}%. It improves both service and cost in {wins} of "
            f"{folds} holdouts. The log shows {breaches} cap breaches across {reviews} weekly reviews.")
