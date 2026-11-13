"""Plot direct deployment of original/repaired Snorkel alongside gold-only LR."""
import argparse
import csv
import math
from pathlib import Path
from project.portable_paths import repo_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BUDGETS = (20, 50, 100, 150)
SPLITS = (20261012, 20261104)
DATASETS = ("sms", "agnews")
METRICS = (
    ("snorkel_original_macro_f1_mean", "Original Snorkel (0 labels)", "#505968", None),
    ("snorkel_repaired_macro_f1_mean", "Repaired Snorkel", "#BE4D00", "o"),
    ("tfidf_direct_macro_f1_mean", "Gold-only LR, TF-IDF", "#72368F", "s"),
    ("minilm_direct_macro_f1_mean", "Gold-only LR, MiniLM", "#006C81", "^"),
)


def draw(source, output):
    expected = {(dataset, seed, budget) for dataset in DATASETS for seed in SPLITS for budget in BUDGETS}
    table = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], int(row["split_seed"]), int(row["budget"]))
            if key not in expected or key in table or int(row["query_seeds"]) != 3:
                raise ValueError(f"Unexpected or duplicate summary cell: {key}")
            scores = {field: float(row[field]) for field, *_ in METRICS}
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values()):
                raise ValueError(f"Invalid macro-F1: {key}")
            table[key] = scores
    if set(table) != expected:
        raise ValueError("Missing cells in budget summary")
    if output.exists():
        raise FileExistsError(output)
    values = [value for row in table.values() for value in row.values()]
    low = math.floor(10 * min(values)) / 10
    high = min(1.0, math.ceil(10 * max(values)) / 10 + 0.01)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.1), sharex=True, sharey=True)
    for i, (dataset, name) in enumerate(zip(DATASETS, ("SMS", "AG News"))):
        for j, (seed, split) in enumerate(zip(SPLITS, ("original", "new"))):
            ax = axes[i, j]
            for field, label, color, marker in METRICS:
                y = [table[dataset, seed, budget][field] for budget in BUDGETS]
                if marker is None:
                    if len(set(y)) != 1:
                        raise ValueError("The zero-query reference must be constant across budgets")
                    ax.axhline(y[0], color=color, linestyle="--", linewidth=1.5, label=label)
                else:
                    ax.plot(BUDGETS, y, linewidth=0, marker=marker, color=color, label=label,
                            markersize=8 if marker == "o" else 6, markeredgewidth=1.6,
                            markerfacecolor="none" if marker == "o" else color)
            ax.set(title=f"{name}  /  {split} split", xticks=BUDGETS, xlim=(11, 159), ylim=(low, high))
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Held-out macro-F1")
            if i == 1:
                ax.set_xlabel("Queried training labels")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="summary_by_budget.csv")
    parser.add_argument("--output", type=Path, required=True, help="New PNG destination")
    args = parser.parse_args()
    draw(repo_path(args.input), repo_path(args.output))
