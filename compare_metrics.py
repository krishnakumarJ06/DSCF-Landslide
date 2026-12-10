"""Compare original-paper metrics with the proposed balanced + augmented model.

Run:
    python compare_metrics.py

Outputs:
    outputs/metrics_comparison.csv
    outputs/direct_metric_comparison.png
    outputs/other_reported_metrics.png

Only Precision, Recall, and F1-score are treated as direct comparisons because
both sources report these metrics by the same names. The paper reports mIoU,
whereas the project table reports foreground IoU; these are shown separately
and are not used to calculate a delta.
"""

from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np


import config

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(config.OUTPUT_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Values transcribed from the original paper's Table III (page 11) and the
# user's previously supplied Experiment 4 / proposed + balanced + augmented
# metric summary. Values are proportions, not percentages.
PAPER = {
    "Precision": 0.8084,
    "Recall": 0.7789,
    "F1-score": 0.7935,
    "mIoU": 0.8174,
}

PROPOSED = {
    "Precision": 0.812541,
    "Recall": 0.814412,
    "F1-score": 0.813476,
    "Dice score": 0.813476,
    "IoU": 0.685595,
    "Pixel accuracy": 0.987040,
}

DIRECT_METRICS = ["Precision", "Recall", "F1-score"]


def write_csv() -> Path:
    """Write a CSV preserving comparable and non-comparable metric status."""
    csv_path = OUTPUT_DIR / "metrics_comparison.csv"
    rows = []
    for metric in DIRECT_METRICS:
        paper_value = PAPER[metric] * 100
        proposed_value = PROPOSED[metric] * 100
        rows.append({
            "Metric": metric,
            "Original paper (%)": f"{paper_value:.2f}",
            "Proposed balanced + augmentation (%)": f"{proposed_value:.2f}",
            "Difference (percentage points)": f"{proposed_value - paper_value:+.2f}",
            "Direct comparison": "Yes",
        })

    # Keep different/one-sided metrics in the CSV for completeness without
    # implying that they are equivalent or that a delta can be calculated.
    rows.extend([
        {
            "Metric": "mIoU (paper) vs IoU (project)",
            "Original paper (%)": f"{PAPER['mIoU'] * 100:.2f}",
            "Proposed balanced + augmentation (%)": f"{PROPOSED['IoU'] * 100:.2f}",
            "Difference (percentage points)": "N/A",
            "Direct comparison": "No — mIoU and foreground IoU may differ",
        },
        {
            "Metric": "Dice score (project only)",
            "Original paper (%)": "Not separately reported",
            "Proposed balanced + augmentation (%)": f"{PROPOSED['Dice score'] * 100:.2f}",
            "Difference (percentage points)": "N/A",
            "Direct comparison": "No — paper F1 is shown separately",
        },
        {
            "Metric": "Pixel accuracy (project only)",
            "Original paper (%)": "Not reported in Table III",
            "Proposed balanced + augmentation (%)": f"{PROPOSED['Pixel accuracy'] * 100:.2f}",
            "Difference (percentage points)": "N/A",
            "Direct comparison": "No",
        },
    ])

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def plot_direct_comparison() -> Path:
    labels = DIRECT_METRICS
    paper_vals = [PAPER[m] * 100 for m in labels]
    proposed_vals = [PROPOSED[m] * 100 for m in labels]
    differences = [b - a for a, b in zip(paper_vals, proposed_vals)]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, paper_vals, width, label="Original paper")
    bars2 = ax.bar(x + width / 2, proposed_vals, width,
                   label="Proposed model + balancing + augmentation")

    ax.set_title("Landslide Segmentation: Direct Metric Comparison", pad=14)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True)

    ax.bar_label(bars1, fmt="%.2f%%", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.2f%%", padding=3, fontsize=9)

    note = "Difference (proposed − paper): " + "  |  ".join(
        f"{metric}: {delta:+.2f} pp" for metric, delta in zip(labels, differences)
    )
    fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=9)
    fig.text(
        0.5, 0.075,
        "Reported values; datasets and evaluation settings differ, so this is not a controlled head-to-head test.",
        ha="center", va="bottom", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))

    path = OUTPUT_DIR / "direct_metric_comparison.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return path


def plot_other_metrics() -> Path:
    """Show additional reported values without suggesting metric equivalence."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

    # Panel 1: visibly label the mismatch between mIoU and foreground IoU.
    iou_labels = ["Paper mIoU", "Project foreground IoU"]
    iou_values = [PAPER["mIoU"] * 100, PROPOSED["IoU"] * 100]
    bars = axes[0].bar(iou_labels, iou_values)
    axes[0].set_title("IoU-family values (not directly equivalent)")
    axes[0].set_ylabel("Reported score (%)")
    axes[0].set_ylim(0, 100)
    axes[0].tick_params(axis="x", labelrotation=10)
    axes[0].grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)
    axes[0].set_axisbelow(True)
    axes[0].bar_label(bars, fmt="%.2f%%", padding=3)

    # Panel 2: project-only metrics; original paper values aren't reported
    # for these definitions in Table III.
    project_only_labels = ["Dice score", "Pixel accuracy"]
    project_only_values = [PROPOSED[m] * 100 for m in project_only_labels]
    bars2 = axes[1].bar(project_only_labels, project_only_values)
    axes[1].set_title("Additional proposed-model metrics")
    axes[1].set_ylabel("Project reported score (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)
    axes[1].set_axisbelow(True)
    axes[1].bar_label(bars2, fmt="%.2f%%", padding=3)

    fig.suptitle("Additional Reported Metrics", fontsize=14)
    fig.text(
        0.5, 0.015,
        "Do not interpret the mIoU/IoU bars as a performance gain or loss without matching definitions and evaluation protocols.",
        ha="center", va="bottom", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    path = OUTPUT_DIR / "other_reported_metrics.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return path


def make_summary_text() -> str:
    """Create the console-style comparison summary shown in the example."""
    title = "BASE PAPER VS PROPOSED MODEL (BALANCED + AUGMENTATION)"
    line = "=" * 105
    header = (
        f"{'Metric':<20}"
        f"{'Base Paper (%)':>19}"
        f"{'Proposed Model (%)':>24}"
        f"{'Difference (percentage points)':>37}"
    )
    rows = []
    display_labels = {
        "Precision": "Precision",
        "Recall": "Recall",
        "F1-score": "F1-Score / Dice",
    }
    for metric in DIRECT_METRICS:
        paper_val = PAPER[metric] * 100
        proposed_val = PROPOSED[metric] * 100
        delta = proposed_val - paper_val
        rows.append(
            f"{display_labels[metric]:<20}"
            f"{paper_val:>18.2f}"
            f"{proposed_val:>24.2f}"
            f"{delta:>+37.2f}"
        )

    return "\n".join([
        line,
        title,
        line,
        header,
        *rows,
        "",
        "Additional metrics:",
        f"Proposed model IoU (foreground): {PROPOSED['IoU'] * 100:.2f}%",
        f"Proposed model Pixel Accuracy:   {PROPOSED['Pixel accuracy'] * 100:.2f}%",
        f"Base Paper mIoU:                  {PAPER['mIoU'] * 100:.2f}%",
        "",
        "Note: Base-paper mIoU and project foreground IoU may use different definitions,",
        "so they are displayed separately and no difference is calculated.",
        "The paper and project also use different datasets/input settings; this is not a",
        "controlled head-to-head evaluation.",
        line,
    ])


def print_table() -> str:
    """Print and return an aligned console-style summary."""
    summary = make_summary_text()
    print("\n" + summary)
    return summary


def main() -> None:
    csv_path = write_csv()
    chart1 = plot_direct_comparison()
    chart2 = plot_other_metrics()
    summary = print_table()
    summary_path = OUTPUT_DIR / "comparison_summary.txt"
    summary_path.write_text(summary + "\n", encoding="utf-8")
    print("\nSaved files:")
    print(f"  Text summary:     {summary_path}")
    print(f"  CSV table:        {csv_path}")
    print(f"  Direct chart:     {chart1}")
    print(f"  Other metrics:    {chart2}")
    print("\nOpening charts. Close each plot window to continue/exit.")
    plt.show()


if __name__ == "__main__":
    main()
