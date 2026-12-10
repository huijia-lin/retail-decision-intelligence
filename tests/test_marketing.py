import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

from retailiq_marketing.__main__ import run_experiment
from retailiq_marketing.experiment import ExperimentDesign, analyze_experiment, required_sample_size, simulate_experiment
from retailiq_marketing.measurement import overlap_comparisons


def test_overlap_uses_promoted_units_and_reports_uncovered_sales():
    lines = pd.DataFrame(
        [
            ("A", "a1", True, 4, 20),
            ("A", "a2", False, 1, 10),
            ("B", "b1", True, 1, 30),
            ("B", "b2", False, 4, 80),
            ("C", "c1", True, 1, 100),
        ],
        columns=["product_id", "item_id", "promoted", "quantity", "gross_profit"],
    ).assign(store_id="store", channel="in_store", date=pd.Timestamp("2019-01-01"), net_sales=0, refund=0)
    report = overlap_comparisons(lines)
    result = report.loc[
        report.comparison.eq("product_store_channel_month") & report.minimum_lines_per_arm.eq(1)
    ].iloc[0]
    assert result.overlap_cells == 2
    assert result.promoted_line_coverage_pct == pytest.approx(200 / 3)
    assert result.promoted_unit_coverage_pct == pytest.approx(500 / 6)
    assert result.promoted_gross_profit_per_unit == 10
    assert result.standardized_control_gross_profit_per_unit == 12
    assert result.gross_profit_gap_per_unit == -2
    assert report.loc[report.minimum_lines_per_arm.eq(3), "gross_profit_gap_per_unit"].isna().all()


def fixture_arms():
    ids = ["001", "002", "003", "004", "005", "006"]
    assignments = pd.DataFrame({"unit_id": ids, "arm": ["control"] * 3 + ["treatment"] * 3})
    outcomes = pd.DataFrame({"unit_id": ids, "contribution_profit": [-1, 1, 0, 1, 2, 3],
                             "net_sales": [0, 0, 3, 4, 8, 0]})
    return assignments, outcomes


def test_itt_includes_nonbuyers_and_matches_welch():
    assignments, outcomes = fixture_arms()
    result = analyze_experiment(assignments, outcomes, ExperimentDesign("customer", 30))
    assert result["assigned"] == {"control": 3, "treatment": 3}
    profit, sales = result["effects"]
    assert sales["control_mean"] == 1
    assert sales["treatment_mean"] == 4
    assert profit["difference_per_assigned_unit"] == 2
    assert profit["relative_change_pct"] is None
    expected = ttest_ind([1, 2, 3], [-1, 1, 0], equal_var=False)
    assert profit["p_value"] == pytest.approx(expected.pvalue)
    lower, upper = expected.confidence_interval()
    assert profit["ci_lower"] == pytest.approx(lower)
    assert profit["ci_upper"] == pytest.approx(upper)


def test_itt_rejects_missing_duplicate_or_nonfinite_outcomes():
    assignments, outcomes = fixture_arms()
    design = ExperimentDesign("customer", 30)
    with pytest.raises(ValueError, match="all randomized units"):
        analyze_experiment(assignments, outcomes.iloc[:-1], design)
    with pytest.raises(ValueError, match="exactly one row"):
        analyze_experiment(assignments, pd.concat([outcomes, outcomes.iloc[:1]]), design)
    with pytest.raises(ValueError, match="must be finite"):
        analyze_experiment(assignments, outcomes.assign(net_sales=np.inf), design)


def test_sample_ratio_mismatch_blocks_inference():
    ids = list(map(str, range(100)))
    roster = pd.DataFrame({"unit_id": ids, "arm": ["control"] * 10 + ["treatment"] * 90})
    outcomes = pd.DataFrame({"unit_id": ids, "contribution_profit": 2, "net_sales": 3})
    report = analyze_experiment(roster, outcomes, ExperimentDesign("customer", 30))
    assert report["sample_ratio_check"]["flagged"]
    assert report["status"] == "blocked_sample_ratio_mismatch"
    assert report["effects"] == []


def test_experiment_cli_report_uses_aggregate_values_and_hashes(tmp_path):
    assignments, outcomes = fixture_arms()
    assignment_path, outcomes_path, design_path = [tmp_path / name for name in ("a.csv", "o.csv", "design.json")]
    assignments.to_csv(assignment_path, index=False)
    outcomes.iloc[::-1].to_csv(outcomes_path, index=False)
    design_path.write_text(json.dumps({"unit": "customer", "outcome_window_days": 30}))
    output = tmp_path / "results"
    report = run_experiment(assignment_path, outcomes_path, design_path, output)
    assert json.loads((output / "experiment.json").read_text()) == report
    assert set(report["input_sha256"]) == {"assignments", "outcomes", "design"}
    assert "unit_id" not in (output / "experiment.json").read_text()
    with pytest.raises(FileExistsError):
        run_experiment(assignment_path, outcomes_path, design_path, output)


def test_synthetic_demo_recovers_known_effects_and_power_is_monotone():
    result = simulate_experiment()
    for row in result["effects"]:
        known = result["known_synthetic_effects"][row["metric"]]
        assert row["ci_lower"] < known < row["ci_upper"]
    assert required_sample_size(20, 2)["units_per_arm"] == 1570
    assert required_sample_size(20, 1)["units_per_arm"] > required_sample_size(20, 2)["units_per_arm"]
