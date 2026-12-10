"""Measure recorded promotion economics and check observed comparability."""

import numpy as np
import pandas as pd

from RetailIQ_Analysis import build_facts, safe_join


AMOUNTS = {
    "recorded_sales": "line_total", "net_sales": "net_sales",
    "gross_profit": "gross_profit", "refunds": "refund", "discount": "discount_total",
}
UNIT_VALUES = ("gross_profit", "net_sales", "refunds")
COMPARISONS = (
    ("product_channel_month", ("product_id", "channel"), "M"),
    ("product_store_channel_month", ("product_id", "store_id", "channel"), "M"),
    ("product_store_channel_week", ("product_id", "store_id", "channel"), "W-SUN"),
)


def aggregate(lines, keys):
    measures = {name: (field, "sum") for name, field in AMOUNTS.items()}
    result = lines.groupby(list(keys), as_index=False, sort=True).agg(
        lines=("item_id", "size"), units=("quantity", "sum"),
        orders=("transaction_id", "nunique"), **measures,
    )
    result["gross_profit_per_unit"] = result.gross_profit / result.units
    result["net_sales_per_unit"] = result.net_sales / result.units
    result["refund_rate_pct"] = 100 * result.refunds / result.recorded_sales.where(result.recorded_sales.gt(0))
    return result


def overlap_comparisons(lines):
    """Standardize the control unit values to the promoted units in common cells."""
    treated = lines.loc[lines.promoted]
    reference_lines = len(treated)
    reference_units = int(treated.quantity.sum())
    fields = ["lines", "units", *UNIT_VALUES]
    columns = pd.MultiIndex.from_product([fields, [False, True]])
    aggregations = {
        "lines": ("item_id", "size"), "units": ("quantity", "sum"),
        **{name: (AMOUNTS[name], "sum") for name in UNIT_VALUES},
    }
    records = []
    for label, dimensions, frequency in COMPARISONS:
        period = lines.date.dt.to_period(frequency)
        cells = (
            lines.assign(period=period)
            .groupby([*dimensions, "period", "promoted"], observed=True)
            .agg(**aggregations).unstack(fill_value=0).reindex(columns=columns, fill_value=0)
        )
        for minimum in (1, 3):
            common = cells.loc[cells["lines"].min(axis=1).ge(minimum)]
            weights = common["units"][True]
            covered_units = int(weights.sum())
            record = {
                "comparison": label, "minimum_lines_per_arm": minimum,
                "observed_cells": len(cells), "overlap_cells": len(common),
                "overlap_promoted_lines": int(common["lines"][True].sum()),
                "overlap_unpromoted_lines": int(common["lines"][False].sum()),
                "overlap_promoted_units": covered_units,
                "promoted_line_coverage_pct": 100 * common["lines"][True].sum() / reference_lines if reference_lines else None,
                "promoted_unit_coverage_pct": 100 * covered_units / reference_units if reference_units else None,
            }
            for metric in UNIT_VALUES:
                promoted = common[metric][True].sum() / covered_units if covered_units else None
                control = np.average(common[metric][False] / common["units"][False], weights=weights) if covered_units else None
                record[f"promoted_{metric}_per_unit"] = promoted
                record[f"standardized_control_{metric}_per_unit"] = control
                record[f"{metric}_gap_per_unit"] = promoted - control if covered_units else None
            records.append(record)
    return pd.DataFrame(records)


def measure_promotions(tables):
    items, orders, _ = build_facts(tables)
    lines = safe_join(items, orders, "transaction_id", ["store_id"])
    catalog = tables["promotions"][["promotion_id", "type", "applies_to", "start_date", "end_date"]].copy()
    for column in ("start_date", "end_date"):
        catalog[column] = pd.to_datetime(catalog[column], format="mixed", errors="raise").dt.normalize()
    if catalog[["start_date", "end_date"]].isna().any().any() or catalog.start_date.gt(catalog.end_date).any():
        raise ValueError("Campaigns require valid start and end dates.")

    promoted = safe_join(lines.loc[lines.promoted], catalog, "promotion_id", ["start_date", "end_date"])
    outside = ~promoted.date.between(promoted.start_date, promoted.end_date)
    by_campaign = aggregate(promoted, ["promotion_id"])
    campaigns = catalog.merge(by_campaign, on="promotion_id", how="left", validate="one_to_one")
    additive = ["lines", "units", "orders", *AMOUNTS]
    campaigns[additive] = campaigns[additive].fillna(0)

    groups = aggregate(lines, ["promoted"])
    by_arm = groups.set_index("promoted")
    gross_gap = (float(by_arm.gross_profit_per_unit[True] - by_arm.gross_profit_per_unit[False])
                 if len(by_arm) == 2 else None)
    audit = {
        "mode": "observational_promotion_measurement",
        "estimand_status": "causal_lift_not_identified",
        "sale_period": {"start": str(lines.date.min().date()), "end": str(lines.date.max().date())},
        "catalog_campaigns": len(catalog),
        "redeemed_campaigns": promoted.promotion_id.nunique(),
        "observed_sale_lines": len(lines),
        "promotion_tagged_lines": len(promoted),
        "tagged_lines_outside_catalog_dates": int(outside.sum()),
        "raw_gross_profit_gap_per_unit": gross_gap,
        "available_assignment_proxy": "Promotion redeemed on an observed sale line.",
        "missing_evidence": ["Eligible non-buyers", "Pre-purchase exposure or randomized assignment",
                             "Campaign media and delivery costs", "Complete post-period refund follow-up"],
    }
    return {
        "observed_promotion_groups": groups,
        "observed_by_department": aggregate(lines, ["department", "promoted"]),
        "campaign_measurement": campaigns,
        "overlap_sensitivity": overlap_comparisons(lines),
    }, audit
