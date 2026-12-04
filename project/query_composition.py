"""Count texts acquired after the common 20 queries and report Direct's recall."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.selection import BUDGET_POLICIES


def run(input_root, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    rows = []
    for path in sorted(input_root.rglob("split.json")):
        folder = path.parent
        split = json.loads(path.read_text(encoding="utf-8"))
        if split["policy"] not in BUDGET_POLICIES or "tfidf" not in split["representations"]:
            continue
        scores = pd.read_csv(folder / "scores.csv")
        tfidf = scores[scores["representation"] == "tfidf"]
        direct = tfidf[tfidf["method"] == "Direct"]
        repaired = tfidf[tfidf["method"] == "Repair+Gold"].set_index(["seed", "budget"])
        with np.load(folder / "baseline.npz") as data:
            votes, original = data["train_votes"], data["weak"]
        for score in direct.itertuples(index=False):
            condition = folder / f"seed_{score.seed}" / f"budget_{score.budget}" / "condition.json"
            paid = json.loads(condition.read_text(encoding="utf-8"))["queries"][20:]
            positions = np.array([q["position"] for q in paid], dtype=int)
            gold = np.array([q["label"] for q in paid], dtype=int)
            selected = votes[positions]
            weak = original[positions]
            rows.append(dict(dataset=score.dataset, policy=score.policy, split_seed=score.split_seed,
                             seed=score.seed, budget=score.budget, new_queries=len(positions),
                             new_class_1=int((gold == 1).sum()),
                             new_disagreements=int(((selected == 0).any(axis=1) & (selected == 1).any(axis=1)).sum()),
                             new_abstentions=int((weak == -1).sum()),
                             new_wrong_covered=int(((weak != -1) & (weak != gold)).sum()),
                             direct_recall_class_1=score.recall_class_1, direct_macro_f1=score.macro_f1,
                             repaired_macro_f1=repaired.at[(score.seed, score.budget), "macro_f1"]))
    if not rows:
        raise ValueError("No completed TF-IDF acquisition experiments with a shared start.")
    table = pd.DataFrame(rows)
    keys = ["dataset", "split_seed", "policy", "budget"]
    if table.duplicated(keys + ["seed"]).any():
        raise ValueError("Duplicate acquisition condition. Choose one study directory.")
    summary = table.drop(columns="seed").groupby(keys, as_index=False).mean()
    output.mkdir(parents=True)
    table.to_csv(output / "query_composition.csv", index=False)
    summary.to_csv(output / "query_composition_means.csv", index=False)
    for split_seed, sms in summary[summary.dataset == "sms"].groupby("split_seed"):
        draw_sms(sms, output / f"sms_acquisition_{split_seed}.png")


def draw_sms(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"random": "Random", "predicted_stratified": "Prediction strata",
             "disagreement_diversity": "Disagreement + diversity", "direct_uncertainty": "Uncertainty"}
    endpoint = summary[summary.budget == summary.budget.max()].set_index("policy")
    order = [p for p in ("random", "disagreement_diversity", "direct_uncertainty", "predicted_stratified")
             if p in endpoint.index]
    values = endpoint.loc[order]
    categories = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    axes[0].plot(categories, values.direct_macro_f1 * 100, marker="o", label="Direct")
    axes[0].plot(categories, values.repaired_macro_f1 * 100, marker="s", label="Repaired + gold")
    axes[1].bar(categories, values.new_class_1, color="#b67a27")
    axes[2].bar(categories, values.direct_recall_class_1 * 100, color="#315985")
    axes[0].set_ylabel("Test macro-F1 (points)")
    axes[1].set_ylabel("Spam labels acquired after the first 20")
    axes[2].set_ylabel("Direct classifier spam recall (%)")
    for ax in axes:
        ax.set_xticks(categories, [names[p].replace(" + ", " +\n") for p in order])
    fig.suptitle(f"SMS acquisition with {int(values.budget.iloc[0])} queried labels")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
