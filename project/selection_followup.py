"""Connect A1 query composition after its common start to Direct TF-IDF recall."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


POLICIES = {"random": "Random", "disagreement_diversity": "Disagreement + diversity",
            "direct_uncertainty": "Direct uncertainty"}
COLORS = ["#426594", "#BC6729", "#147667"]
COUNTS = ["selected_count", "class_1", "selected_positive_disagreement", "original_wrong_covered"]
KEYS = ["dataset", "policy", "seed"]


def trajectories(source):
    batches = pd.read_csv(source / "acquisition_diagnostics.csv").sort_values(KEYS + ["paid_after"])
    scores = pd.read_csv(source / "model_scores.csv")
    scores = scores.loc[(scores.method == "Direct") & (scores.representation == "tfidf")]
    if set(scores.split_seed) != {20261012} or not (batches.selected_count == batches.class_0 + batches.class_1).all():
        raise ValueError("A1 split or batch counts differ")
    if batches.duplicated(KEYS + ["paid_after"]).any():
        raise ValueError("Duplicate acquisition batch")
    cold = batches[batches.paid_before == 0]
    if (len(cold) != 30 or not cold.paid_after.eq(20).all()
            or cold.groupby(["dataset", "seed"])[COUNTS].nunique().gt(1).any().any()):
        raise ValueError("Unequal or missing cold starts")
    expected = set(range(20, 151, 10))
    for _, group in batches.groupby(KEYS):
        if (set(group.paid_after) != expected or list(group.paid_before) != [0, *range(20, 150, 10)]
                or not (group.paid_after - group.paid_before == group.selected_count).all()):
            raise ValueError("Incomplete query trajectory")
    # Keep the initial score, but let subsequent counts represent new acquisitions only.
    batches.loc[batches.paid_before == 0, COUNTS] = 0
    batches[COUNTS] = batches.groupby(KEYS)[COUNTS].cumsum()
    checkpoints = batches[batches.paid_after.isin([20, 50, 100, 150])].rename(columns={"paid_after": "budget"})
    join = KEYS + ["budget"]
    cells = checkpoints[join + COUNTS].merge(scores[join + ["recall_class_1", "macro_f1"]], on=join,
                                             validate="one_to_one", how="outer", indicator=True)
    if len(cells) != 120 or not cells["_merge"].eq("both").all() or not cells.selected_count.eq(cells.budget - 20).all():
        raise ValueError("Missing A1 checkpoint or mismatched scores")
    return cells.drop(columns="_merge").rename(columns={"class_1": "new_class_1",
                        "selected_count": "new_queries", "selected_positive_disagreement": "new_disagreements",
                        "original_wrong_covered": "new_wrong_original_covered"})


def draw(summary, destination):
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.1))
    for i, ((policy, label), color) in enumerate(zip(POLICIES.items(), COLORS)):
        part = summary[summary.policy.eq(policy)]
        endpoint = part[part.budget.eq(150)].set_index("dataset")
        axes[0].bar(np.arange(2) + (i - 1) * .23, endpoint.loc[["sms", "agnews"], "new_disagreements"],
                    width=.22, color=color)
        sms = part[part.dataset.eq("sms")].sort_values("budget")
        axes[1].plot(sms.budget, sms.new_class_1, marker="o", color=color, label=label)
        axes[2].plot(sms.budget, sms.recall_class_1 * 100, marker="o", color=color)
    axes[0].set(xticks=[0, 1], xticklabels=["SMS", "AG News"], ylabel="Texts out of 130 new queries",
                title="Selected texts with rule disagreement", ylim=(0, 130))
    axes[1].set(title="Spam acquired after the first 20", ylabel="New SMS spam labels", ylim=(0, 100))
    axes[2].set(title="Spam detected on the SMS test set", ylabel="Direct classifier recall (%)", ylim=(0, 100))
    for ax in axes[1:]:
        ax.set(xlabel="Total annotation budget", xticks=[20, 50, 100, 150])
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[1].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1), w_pad=2)
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("reports/active_extension_20261110"))
    parser.add_argument("--report", type=Path, default=Path("reports/repair_followup"))
    args = parser.parse_args()
    cells = trajectories(args.source)
    summary = cells.drop(columns="seed").groupby(["dataset", "policy", "budget"], as_index=False).mean()
    args.report.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.report / "selection_cells.csv", index=False)
    summary.to_csv(args.report / "selection_summary.csv", index=False)
    draw(summary, args.report / "selection_diagnostics.png")


if __name__ == "__main__":
    main()
