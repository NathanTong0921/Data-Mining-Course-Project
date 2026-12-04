"""Refit the downstream classifiers at fixed C on one experiment's supervision."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.experiment import load_partition, make_features
from project.training import fit_classifier, metrics


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    split = json.loads((args.input / "split.json").read_text(encoding="utf-8"))
    train, test = load_partition(Path(split["data"]), split["split_seed"])
    if train.id.tolist() != split["train_ids"] or test.id.tolist() != split["test_ids"]:
        raise ValueError("Feature rows do not align with the selected condition.")
    embeddings = Path(split["embeddings"]) if split.get("embeddings") else None
    features = make_features(train, test, args.representations, embeddings)
    with np.load(args.input / "baseline.npz") as baseline:
        original = baseline["weak"]
    context = dict(dataset=split["dataset"], split_seed=split["split_seed"], policy=split["policy"])
    rows = []

    def fit(rep, method, weak, gold, c_value, seed):
        prediction = fit_classifier(*features[rep], weak, gold, c_value)
        result = metrics(test.label.to_numpy(), prediction)
        rows.append(dict(**context, representation=rep, method=method, seed=seed, budget=len(gold),
                         C=c_value, **result))

    for rep in features:
        for c_value in args.c_values:
            fit(rep, "Weak", original, {}, c_value, None)
    for seed in args.seeds:
        for budget in args.budgets:
            cell = args.input / f"seed_{seed}" / f"budget_{budget}"
            condition = json.loads((cell / "condition.json").read_text(encoding="utf-8"))
            gold = {entry["position"]: entry["label"] for entry in condition["queries"]}
            with np.load(cell / "repair.npz") as repair:
                repaired = repair["weak"]
            for rep in features:
                for c_value in args.c_values:
                    for method, weak in (("Direct", None), ("Weak+Gold", original), ("Repair+Gold", repaired)):
                        fit(rep, method, weak, gold, c_value, seed)

    scores = pd.DataFrame(rows)
    index = ["dataset", "split_seed", "policy", "representation", "budget", "C"]
    paired = scores[scores["seed"].notna()].pivot(index=index + ["seed"], columns="method", values="macro_f1")
    paired["repair_minus_original"] = paired["Repair+Gold"] - paired["Weak+Gold"]
    paired["repair_minus_direct"] = paired["Repair+Gold"] - paired["Direct"]
    args.output.mkdir(parents=True)
    scores.to_csv(args.output / "scores.csv", index=False)
    paired.to_csv(args.output / "paired_macro_f1.csv")
    means = paired.groupby(level=index).mean().reset_index()
    means.to_csv(args.output / "mean_macro_f1.csv", index=False)
    plot_sweep(means, args.output / "regularization_sensitivity.png")


def plot_sweep(means, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for (rep, budget), group in means.groupby(["representation", "budget"]):
        group = group.sort_values("C")
        ax.plot(group.C, 100 * group.repair_minus_original, marker="o", label=f"{rep}, {budget} labels")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(xscale="log", xlabel="Logistic regression C", ylabel="Repair − original (macro-F1 points)",
           title=means.dataset.iloc[0])
    ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One completed dataset/split directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representations", nargs="+", choices=["minilm", "tfidf"], default=["minilm"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--budgets", type=int, nargs="+", default=[50, 150])
    parser.add_argument("--c-values", type=float, nargs="+", default=[100, 1000, 10000])
    args = parser.parse_args()
    if any(not np.isfinite(c) or c <= 0 for c in args.c_values):
        parser.error("C must be finite and positive.")
    run(args)


if __name__ == "__main__":
    main()
