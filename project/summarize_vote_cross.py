"""Summarize paired vote-aggregation contrasts, in percentage points."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEYS = ["dataset", "split_seed", "seed"]
ARMS = ("A", "B", "C", "D", "M0", "M1")
METRICS = ("macro_f1", "recall_class_0", "recall_class_1", "weak_error_mass", "weak_coverage")
# Each list contains the positive and negative terms of a paired contrast.
CONTRASTS = {
    "C-A": (["C"], ["A"]),         # Edit votes, retain original fit.
    "D-B": (["D"], ["B"]),         # Edit votes, retain repaired fit.
    "B-A": (["B"], ["A"]),         # Swap fit on original votes.
    "D-C": (["D"], ["C"]),         # Swap fit on repaired votes.
    "(D-C)-(B-A)": (["D", "A"], ["C", "B"]),
    "D-A": (["D"], ["A"]),         # Full before/after Snorkel comparison.
    "M1-M0": (["M1"], ["M0"]),     # Edit votes, use majority vote throughout.
    "M0-A": (["M0"], ["A"]),       # Majority vs Snorkel on original votes.
    "M1-D": (["M1"], ["D"]),       # Majority vs Snorkel on repaired votes.
}


def summarize(scores):
    metrics = scores.set_index(KEYS + ["arm"], verify_integrity=True)[list(METRICS)]
    expected = pd.MultiIndex.from_product(
        [("agnews", "imdb"), (20261012, 20261104), range(1, 6), ARMS], names=metrics.index.names)
    if len(expected.difference(metrics.index)) or len(metrics.index.difference(expected)):
        raise ValueError("Expected all six arms for two datasets, two splits and five seeds")
    if not np.isfinite(metrics).all().all() or not metrics.ge(0).all().all() or not metrics.le(1).all().all():
        raise ValueError("Scores must be finite fractions in [0, 1]")

    by_arm = {arm: metrics.xs(arm, level="arm") for arm in ARMS}
    differences = []
    for label, (positive, negative) in CONTRASTS.items():
        delta = (sum(by_arm[arm] for arm in positive) - sum(by_arm[arm] for arm in negative)) * 100
        differences.append(delta.add_suffix("_pp").assign(contrast=label).reset_index())
    paired = pd.concat(differences, ignore_index=True)
    group_keys = ["dataset", "split_seed"]
    arm_groups = pd.concat([scores, scores.assign(split_seed="pooled")]).groupby(group_keys + ["arm"], sort=False)
    arms = arm_groups[list(METRICS)].mean().join(arm_groups.size().rename("n_cells")).reset_index()

    groups = pd.concat([paired, paired.assign(split_seed="pooled")]).groupby(group_keys + ["contrast"], sort=False)
    means = groups[[f"{metric}_pp" for metric in METRICS]].mean()
    f1 = groups["macro_f1_pp"]
    # Direction counts reflect paired runs. A shared held-out split is not a new test set per seed.
    directions = f1.agg(n_cells="size", macro_f1_sd_pp="std",
                        macro_f1_up=lambda x: (x > 1e-9).sum(),
                        macro_f1_tied=lambda x: (x.abs() <= 1e-9).sum(),
                        macro_f1_down=lambda x: (x < -1e-9).sum())
    return arms, paired, means.join(directions).reset_index()


def plot(arms, target):
    by_arm = arms[arms.split_seed == "pooled"].set_index(["dataset", "arm"])
    datasets = [("agnews", "AG News"), ("imdb", "IMDb")]
    lines = [("A", "C", "Snorkel fitted on original votes", "#2468ac", "o", "-"),
             ("B", "D", "Snorkel fitted on repaired votes", "#be501e", "s", "--"),
             ("M0", "M1", "Majority vote", "#187c65", "^", ":")]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), sharey="row", sharex=True)
    rows = [("macro_f1", "Held-out macro-F1 (×100)"),
            ("weak_error_mass", "Training weight on incorrect\nweak labels (%)")]
    for col, (dataset, title) in enumerate(datasets):
        axes[0, col].set_title(title, fontweight="bold")
        for row, (metric, ylabel) in enumerate(rows):
            ax = axes[row, col]
            for a, b, name, color, marker, style in lines:
                values = [100 * by_arm.loc[(dataset, arm), metric] for arm in (a, b)]
                ax.plot([0, 1], values, label=name, marker=marker, linestyle=style, linewidth=2,
                        markersize=7, markerfacecolor="white", markeredgewidth=1.6, color=color)
            ax.set_xlim(-0.15, 1.15)
            ax.set_xticks([0, 1], ["Original votes", "Repaired votes"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.margins(y=0.2)
            if col == 0:
                ax.set_ylabel(ylabel)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.01),
               frameon=False, ncol=3, fontsize=9, handlelength=2.9, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.6, w_pad=1.4)
    fig.savefig(target, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/vote_cross"))
    parser.add_argument("--scores", type=Path, help="Existing per-condition scores to summarize in --report")
    args = parser.parse_args()
    report = args.report
    scores = args.scores if args.scores is not None else report / "scores.csv"
    arms, paired, contrasts = summarize(pd.read_csv(scores))
    report.mkdir(parents=True, exist_ok=True)
    for table, filename in [(arms, "arm_summary.csv"), (paired, "paired_contrasts.csv"),
                            (contrasts, "contrast_summary.csv")]:
        table.to_csv(report / filename, index=False, float_format="%.10g")
    plot(arms, report / "vote_cross.png")


if __name__ == "__main__":
    main()
