"""Draw mechanism figures from the condition tables produced by this experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ARM_NAMES = {"original": "Original", "edit_existing": "Edit existing",
             "add_new": "Add new", "full": "Full repair"}


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def ablation(data, output):
    for (policy, budget, representation, weighting), rows in data.groupby(
            ["policy", "budget", "representation", "weighting"]):
        name = f"ablation_{policy}_{budget}_{representation}_{weighting}"
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        means = rows.pivot(index="arm", columns="dataset", values="delta_macro_f1").reindex(ARM_NAMES)
        sd = rows.pivot(index="arm", columns="dataset", values="delta_macro_f1_sd").reindex(ARM_NAMES)
        values = (100 * means.iloc[1:]).rename(index=ARM_NAMES)
        errors = (100 * sd.iloc[1:].fillna(0)).rename(index=ARM_NAMES)
        values.plot.bar(ax=axes[0], yerr=errors, rot=0, capsize=3)
        axes[0].axhline(0, color="black", linewidth=.7)
        axes[0].set(xlabel="", ylabel="Change in test macro-F1 (points)")
        detail = rows.pivot(index="arm", columns="dataset", values="macro_f1").reindex(ARM_NAMES)
        (100 * detail.rename(index=ARM_NAMES)).plot.bar(ax=axes[1], rot=0, legend=False)
        axes[1].set(xlabel="", ylabel="Test macro-F1 (points)")
        fig.suptitle(f"{representation} · {weighting.replace('_', ' ')} · {budget} queried labels")
        save(fig, output, name)
        sms = rows[rows.dataset == "sms"].set_index("arm").reindex(ARM_NAMES)
        if not sms.macro_f1.isna().all():
            fig, ax = plt.subplots(figsize=(6, 3.6))
            (100 * sms[["macro_f1", "recall_class_1"]].rename(index=ARM_NAMES, columns={
                "macro_f1": "Macro-F1", "recall_class_1": "Spam recall"})).plot.bar(ax=ax, rot=0)
            ax.set(xlabel="", ylabel="Points", title=f"SMS · {budget} queried labels")
            save(fig, output, f"sms_recall_{name}")


def votes(data, output):
    full_order = ["A", "B", "C", "D", "M0", "M1"]
    for (policy, budget, dataset), rows in data.groupby(["policy", "budget", "dataset"]):
        indexed = rows.set_index(rows.arm.str.split("_").str[0])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        stages = 100 * indexed.loc[["A", "C", "D"], ["weak_coverage", "weak_accuracy", "macro_f1"]]
        stages.columns = ["Coverage", "Weak accuracy on covered", "Test macro-F1"]
        stages.plot(ax=axes[0], marker="o")
        axes[0].set_xticks(range(3), ["Original", "Swap votes", "Refit"])
        axes[0].set(xlabel="", ylabel="Points", ylim=(0, 105))
        ix = indexed.loc[full_order]
        axes[1].bar(full_order, 100 * ix.macro_f1, yerr=100 * ix.macro_f1_sd.fillna(0), capsize=3)
        axes[1].axhline(100 * ix.direct_macro_f1.iloc[0], linestyle="--", color="#555555", label="Direct")
        axes[1].legend()
        axes[1].set(ylabel="Test macro-F1 (points)", xlabel="Vote and aggregation condition")
        fig.suptitle(f"{dataset} · {budget} queried labels")
        save(fig, output, f"votes_{dataset}_{policy}_{budget}")


def labels(data, output):
    all_classes = data[data.true_class.astype(str) == "all"]
    for (policy, budget), rows in all_classes.groupby(["policy", "budget"]):
        rows = rows.set_index("dataset")
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        rows[["wrong_to_right", "right_to_wrong"]].rename(columns={
            "wrong_to_right": "Corrected", "right_to_wrong": "Made incorrect"}).plot.bar(ax=axes[0], rot=0)
        axes[0].set(xlabel="", ylabel="Changed labels on previously covered texts")
        (100 * rows[["original_error_mass", "repaired_error_mass"]].rename(columns={
            "original_error_mass": "Original", "repaired_error_mass": "Repaired"})).plot.bar(ax=axes[1], rot=0)
        axes[1].set(xlabel="", ylabel="Training weight on wrong labels (%)")
        save(fig, output, f"label_changes_{policy}_{budget}")


def weights(data, output):
    for (policy, budget, dataset), rows in data.groupby(["policy", "budget", "dataset"]):
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        direct = rows.loc[rows.route == "Direct", "macro_f1"].iloc[0]
        for route, scores in rows[rows.route != "Direct"].groupby("route"):
            scores = scores.sort_values("weak_mass")
            ax.plot(np.r_[0, 100 * scores.weak_mass], 100 * np.r_[direct, scores.macro_f1], marker="o", label=route)
        ax.set(xlabel="Weak-label share of training weight (%)", ylabel="Test macro-F1 (points)",
               title=f"{dataset} · {budget} queried labels")
        ax.legend()
        save(fig, output, f"weights_{dataset}_{policy}_{budget}")


def cohorts(data, output):
    for (policy, budget), rows in data.groupby(["policy", "budget"]):
        rates = rows.set_index("cohort")[["original_accuracy", "repaired_accuracy"]]
        rates = rates.rename(index={"covered_spam": "Covered spam",
                                    "covered_spam_prize_or_claim": "With 'prize' or 'claim'"},
                             columns={"original_accuracy": "Original", "repaired_accuracy": "Repaired"})
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        (100 * rates).plot.bar(ax=ax, rot=0)
        ax.set(xlabel="", ylabel="Correct weak labels (%)", title=f"Unqueried spam · {budget} queried labels")
        save(fig, output, f"sms_training_labels_{policy}_{budget}")


def render(tables):
    tables = Path(tables)
    output = tables / "figures"
    output.mkdir()
    for name, plot in (("ablation", ablation), ("votes", votes), ("label_changes", labels),
                       ("weights", weights), ("sms_cohorts", cohorts)):
        source = tables / f"{name}_means.csv"
        if source.exists():
            plot(pd.read_csv(source), output)
