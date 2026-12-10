"""Plot aggregate marketing diagnostics."""

import pandas as pd


def overlap_chart(data, raw_gap, path):
    from matplotlib import pyplot as plt

    display = data.loc[data.minimum_lines_per_arm.eq(1)].copy()
    labels = ["SKU · channel · month", "SKU · store · channel · month", "SKU · store · channel · week"]
    fig, (economics, coverage) = plt.subplots(ncols=2, figsize=(10.8, 3.9), width_ratios=[1.4, 1])
    gaps = pd.to_numeric(pd.Series([raw_gap, *display.gross_profit_gap_per_unit]), errors="coerce")
    economics.barh(["All recorded sale lines", *labels], gaps, color=["#536d8b", "#176c64", "#176c64", "#176c64"])
    economics.invert_yaxis()
    economics.axvline(0, color="#64748b", linewidth=1)
    economics.set_xlabel("Gross profit gap per sold unit")
    economics.set_title("Observed profit gap", loc="left", weight="bold")
    coverage.barh(labels, pd.to_numeric(display.promoted_line_coverage_pct, errors="coerce"), color="#176c64")
    coverage.invert_yaxis()
    coverage.set_xlim(0, 108)
    coverage.set_xlabel("Coverage of promoted lines (%)")
    coverage.set_title("Observed overlap", loc="left", weight="bold")
    coverage.bar_label(coverage.containers[0], fmt="%.1f%%", padding=3)
    for axes in (economics, coverage):
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.tick_params(axis="y", length=0, labelsize=9)
        axes.grid(axis="x", color="#e5eeee", linewidth=0.8)
        axes.set_axisbelow(True)
    fig.suptitle("RetailIQ promotion measurement", x=0.017, y=0.97, ha="left", fontsize=15, weight="bold")
    fig.text(0.017, 0.025, "Promoted minus non-promoted. Source currency units. Association only. Minimum one recorded sale line per arm.",
             fontsize=8, color="#475569")
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])
    fig.savefig(path, dpi=170)
    plt.close(fig)


def effect_chart(result, path):
    from matplotlib import pyplot as plt

    rows = result["effects"]
    truth = result.get("known_synthetic_effects", {})
    fig, axes = plt.subplots(figsize=(8, 3.2))
    for i, row in enumerate(rows):
        point = row["difference_per_assigned_unit"]
        lower, upper = row["ci_lower"], row["ci_upper"]
        color = "#176c64" if row["primary"] else "#536d8b"
        interval = [[point - lower], [upper - point]] if lower is not None else None
        axes.errorbar(point, i, xerr=interval, fmt="o", color=color, capsize=4, linewidth=2,
                      label="Estimate and interval" if i == 0 else None)
        if truth:
            axes.scatter(truth[row["metric"]], i, s=55, marker="D", color="#b66a2c",
                         facecolors="none", label="Known synthetic effect" if i == 0 else None)
        axes.annotate(f"{point:+.2f}", (point, i), xytext=(0, -13),
                      textcoords="offset points", fontsize=9, ha="center", color=color)
    axes.set_yticks(range(len(rows)), [
        entry["metric"].replace("_", " ").capitalize() + (" (primary)" if entry["primary"] else " (exploratory)")
        for entry in rows
    ])
    title = "Synthetic randomized offer" if truth else "Randomized offer analysis"
    axes.set_title(title, loc="left", weight="bold")
    axes.axvline(0, color="#8a9aa0", linestyle="--", linewidth=1)
    axes.set_ylim(len(rows) - 0.45, -0.5)
    axes.set_xlabel("Treatment minus control per randomized unit")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(axis="y", length=0)
    axes.grid(axis="x", color="#e5eeee")
    axes.set_axisbelow(True)
    coverage = 100 * (1 - result["design"]["alpha"])
    fig.text(0.02, 0.035, f"Intent-to-treat estimates and {coverage:g}% Welch intervals where available.",
             fontsize=8, color="#475569")
    if truth:
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, 0.10, 1, 0.98])
    fig.savefig(path, dpi=170)
    plt.close(fig)
