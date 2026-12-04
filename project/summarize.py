"""Pool the paired test scores from a study and draw its budget curves."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONDITION = ["dataset", "policy", "split_seed", "seed", "budget", "representation"]


def plot_gain(paired, output):
    for policy, tasks in paired.groupby("policy"):
        datasets = tasks.dataset.unique()
        fig, axes = plt.subplots(1, len(datasets), figsize=(3.8 * len(datasets), 3.5),
                                 squeeze=False, layout="constrained", sharey=True)
        for ax, dataset in zip(axes[0], datasets):
            part = tasks[tasks.dataset == dataset]
            for representation, rows in part.groupby("representation"):
                curve = rows.groupby("budget").repair_minus_original.mean()
                ax.plot(curve.index, 100 * curve.values, marker="o", label=representation)
            ax.axhline(0, color="grey", linewidth=0.8)
            ax.set(title={"sms": "SMS", "agnews": "AG News", "imdb": "IMDb"}[dataset],
                   xlabel="Human labels queried", xticks=sorted(part.budget.unique()))
        axes[0, 0].set_ylabel("Repair gain in test macro-F1 (points)")
        axes[0, -1].legend(frameon=False)
        for ext in ("png", "pdf"):
            fig.savefig(output / f"repair_gain_{policy}.{ext}", dpi=200)
        plt.close(fig)


def plot_budget_panels(scores, output):
    for (dataset, policy, representation), group in scores.groupby(["dataset", "policy", "representation"]):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
        for method, rows in group.groupby("method"):
            curve = rows.groupby("budget")[["macro_f1", "recall_class_1"]].mean() * 100
            for ax, metric in zip(axes, curve):
                ax.plot(curve.index, curve[metric], marker="o", label=method)
        for ax, metric in zip(axes, ["Test macro-F1", "Class 1 recall (%)"]):
            ax.set(xlabel="Human labels queried", ylabel=metric, xticks=sorted(group.budget.unique()))
        axes[0].legend(frameon=False, fontsize=8)
        fig.savefig(output / f"budget_{dataset}_{policy}_{representation}.png", dpi=180)
        plt.close(fig)


def plot_areas(gains, output):
    for (policy, budgets), values in gains.reset_index().groupby(["policy", "budgets"]):
        table = values.groupby(["dataset", "representation"]).repair_minus_original.mean().unstack()
        ax = (table * 100).plot.bar(rot=0, figsize=(6, 3.7), xlabel="", ylabel="Repair gain in normalized AUC (points)")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.figure.tight_layout()
        ax.figure.savefig(output / f"auc_gain_{policy}_{budgets.replace('/', '-')}.png", dpi=180)
        plt.close(ax.figure)


def summarize(input_dir, output):
    tables = [pd.read_csv(manifest.with_name("scores.csv"))
              for manifest in sorted(input_dir.rglob("split.json")) if manifest.with_name("scores.csv").is_file()]
    if not tables:
        raise ValueError(f"No completed experiment found under {input_dir}")
    scores = pd.concat(tables, ignore_index=True)
    if scores.duplicated(CONDITION + ["method"]).any():
        raise ValueError("Input contains duplicate dataset/policy/split/seed/budget/method rows")
    class_scores = scores[scores.representation != "snorkel"]
    wide = class_scores.pivot(index=CONDITION, columns="method", values="macro_f1")
    methods = ["Direct", "Weak+Gold", "Repair+Gold"]
    if wide.reindex(columns=methods).isna().any().any():
        raise ValueError("At least one condition is missing a training route")
    paired = wide[methods].reset_index()
    paired["repair_minus_original"] = paired["Repair+Gold"] - paired["Weak+Gold"]
    paired["repair_minus_direct"] = paired["Repair+Gold"] - paired["Direct"]
    output.mkdir(parents=True, exist_ok=False)
    paired.to_csv(output / "paired_scores.csv", index=False)
    group = ["dataset", "policy", "representation", "budget", "method"]
    for suffix, keys in (("by_budget", group), ("by_split", group + ["split_seed"])):
        means = scores.groupby(keys).agg(macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"),
                                         recall_class_1=("recall_class_1", "mean"),
                                         coverage=("coverage", "mean"), n=("macro_f1", "size"))
        means.to_csv(output / f"scores_{suffix}.csv")
    paired.assign(higher=paired.repair_minus_original.gt(0), lower=paired.repair_minus_original.lt(0),
                  tied=paired.repair_minus_original.eq(0)).groupby(
                      ["dataset", "policy", "representation"])[["higher", "lower", "tied"]].sum().to_csv(
                          output / "repair_directions.csv")
    areas = []
    curves = group[:3] + ["split_seed", "seed", "method"]
    for key, rows in class_scores.groupby(curves):
        rows = rows.sort_values("budget")
        if len(rows) >= 2:
            budgets = rows.budget.to_numpy()
            auc = np.trapezoid(rows.macro_f1, budgets) / (budgets[-1] - budgets[0])
            areas.append({**dict(zip(curves, key)), "budgets": "/".join(map(str, budgets)), "normalized_auc": auc})
    if areas:
        points = pd.DataFrame(areas)
        points.to_csv(output / "auc_per_seed.csv", index=False)
        auc_keys = ["dataset", "policy", "representation", "budgets"]
        points.groupby(auc_keys + ["method"]).normalized_auc.mean().to_csv(output / "auc_by_method.csv")
        pair = points.pivot(index=auc_keys + ["split_seed", "seed"], columns="method", values="normalized_auc")
        gains = (pair["Repair+Gold"] - pair["Weak+Gold"]).rename("repair_minus_original")
        gains.groupby(auc_keys).mean().to_csv(output / "auc_gain.csv")
        plot_areas(gains, output)
    plot_gain(paired, output)
    plot_budget_panels(scores, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.input, args.output)
