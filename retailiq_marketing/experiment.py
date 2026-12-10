"""Analyze a two-arm randomized offer experiment by assigned unit."""

from dataclasses import asdict, dataclass
from math import ceil, isfinite, sqrt

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, t


METRICS = ("contribution_profit", "net_sales")
SRM_THRESHOLD = 0.01


@dataclass(frozen=True)
class ExperimentDesign:
    unit: str
    outcome_window_days: int
    treatment_share: float = 0.5
    primary_metric: str = "contribution_profit"
    alpha: float = 0.05

    def __post_init__(self):
        if self.unit not in ("customer", "store") or type(self.outcome_window_days) is not int or self.outcome_window_days < 1:
            raise ValueError("Specify customer or store randomization and a positive outcome window in days.")
        if self.primary_metric not in METRICS:
            raise ValueError("Choose contribution_profit or net_sales as the primary metric.")
        for name in ("treatment_share", "alpha"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < 1:
                raise ValueError(f"{name} must be between zero and one.")


def difference(treatment, control, alpha):
    treated, untreated = float(treatment.mean()), float(control.mean())
    estimate = treated - untreated
    result = {
        "treatment_mean": treated, "control_mean": untreated, "difference_per_assigned_unit": estimate,
        "relative_change_pct": 100 * (estimate / untreated) if untreated > 0 else None,
        "ci_lower": None, "ci_upper": None, "p_value": None, "interval_status": "zero_within_arm_variance",
    }
    pieces = np.array([treatment.var(ddof=1) / len(treatment), control.var(ddof=1) / len(control)])
    variance = pieces.sum()
    if variance > 0:
        se = sqrt(variance)
        # Normalize first to keep the degrees-of-freedom calculation stable.
        df = 1 / np.sum(np.square(pieces / variance) / [len(treatment) - 1, len(control) - 1])
        margin = t.isf(alpha / 2, df) * se
        result.update(ci_lower=estimate - margin, ci_upper=estimate + margin,
                      p_value=2 * t.sf(abs(estimate) / se, df), interval_status="available")
    return result


def analyze_experiment(assignments, outcomes, design):
    required = ((assignments, {"unit_id", "arm"}), (outcomes, {"unit_id", *METRICS}))
    for frame, columns in required:
        if not columns.issubset(frame):
            raise ValueError(f"Missing required experiment columns: {', '.join(sorted(columns - set(frame)))}")
        ids = frame.unit_id.astype("string")
        if ids.isna().any() or ids.str.strip().eq("").any() or not ids.is_unique:
            raise ValueError("Each input needs exactly one row per nonempty assignment unit ID.")
    if not assignments.arm.isin(["control", "treatment"]).all():
        raise ValueError("Every assignment must be control or treatment.")
    joined = assignments[["unit_id", "arm"]].merge(
        outcomes[["unit_id", *METRICS]], on="unit_id", how="outer", validate="one_to_one", indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Outcome IDs must match all randomized units. Record explicit zeros for measured non-buyers.")
    for metric in METRICS:
        values = pd.to_numeric(joined[metric], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError(f"{metric} must be finite and observed for every randomized unit.")
        joined[metric] = values
    feature = joined.arm.eq("treatment")
    n_treatment, n_control = int(feature.sum()), int((~feature).sum())
    if min(n_treatment, n_control) < 2:
        raise ValueError("At least two independent randomized units are required per arm.")
    ratio_p = float(binomtest(n_treatment, len(joined), design.treatment_share).pvalue)
    mismatch = ratio_p < SRM_THRESHOLD
    effects = [] if mismatch else [
        {"metric": metric, "primary": metric == design.primary_metric,
         **difference(joined.loc[feature, metric], joined.loc[~feature, metric], design.alpha)}
        for metric in METRICS
    ]
    return {
        "mode": "randomized_offer_analysis",
        "estimand": "Intention-to-treat mean difference per randomized unit",
        "design": asdict(design),
        "assigned": {"control": n_control, "treatment": n_treatment},
        "sample_ratio_check": {"p_value": ratio_p, "threshold": SRM_THRESHOLD, "flagged": mismatch},
        "status": "blocked_sample_ratio_mismatch" if mismatch else "estimated_from_supplied_assignments",
        "effects": effects,
    }


def required_sample_size(standard_deviation, minimum_effect, power=0.8, alpha=0.05):
    """Normal-approximation sizing for a balanced, two-sided continuous-outcome test."""
    if (not all(isfinite(v) for v in (standard_deviation, minimum_effect, power, alpha))
            or min(standard_deviation, minimum_effect) <= 0 or not 0.5 < power < 1 or not 0 < alpha < 1):
        raise ValueError("Supply positive SD and effect, alpha in (0, 1), and target power above 0.5 and below 1.")
    n = max(2, ceil(2 * ((norm.isf(alpha / 2) + norm.ppf(power)) * standard_deviation / minimum_effect) ** 2))
    return {"units_per_arm": n, "total_units": 2 * n, "standard_deviation": standard_deviation,
            "minimum_effect": minimum_effect, "target_power": power, "alpha": alpha,
            "method": "balanced independent units, normal approximation, two-sided test"}


def simulate_experiment(seed=42):
    """Audit the analysis against synthetic outcomes with known counterfactuals."""
    generator = np.random.default_rng(seed)
    n = 8000
    keys = np.arange(n).astype(str)
    probability = np.where(generator.random(n) < 0.4, 0.35, 0.10)
    draws = generator.random(n)
    basket = generator.uniform(20, 100, n)
    buy_control = draws < probability
    buy_treatment = draws < probability + 0.03
    sales_control, sales_treated = buy_control * basket, buy_treatment * (basket - 3)
    profit_control, profit_treated = buy_control * basket * 0.30, buy_treatment * (basket * 0.30 - 3)
    assignment = generator.permutation(n) < n // 2
    assignments = pd.DataFrame({"unit_id": keys, "arm": np.where(assignment, "treatment", "control")})
    outcomes = pd.DataFrame({
        "unit_id": keys, "net_sales": np.where(assignment, sales_treated, sales_control),
        "contribution_profit": np.where(assignment, profit_treated, profit_control),
    })
    result = analyze_experiment(assignments, outcomes, ExperimentDesign("customer", 30))
    result["mode"] = "synthetic_randomized_offer_demo"
    result["seed"] = seed
    result["known_synthetic_effects"] = {
        "net_sales": float((sales_treated - sales_control).mean()),
        "contribution_profit": float((profit_treated - profit_control).mean()),
    }
    return result
