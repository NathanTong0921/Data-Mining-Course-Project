"""Vary the total weak-label weight with B=100, freeze all other A2 settings."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project.classifier_stability import fit_model, read_paid_prefix, source_targets
from project.run_downstream_repair_ablation import file_hash, sealed_files, weak_cache
from project.run_experiments import save_json, environment_record, random_order
from project.run_full_gold_reference import fixed_tfidf, prediction_values, split_frames, text_only
from project.run_repair_sensitivity import read_test_truth
from project.run_robustness_extension import Evidence, require
from project.portable_paths import repo_path
from project.verify_robustness_extension import metrics

DATASETS = ("imdb", "agnews")
SPLITS = (20261012, 20261104)
SEEDS = range(1, 6)
MASSES = (.10, .25, .50)
BUDGET = 100
ROUTES = ("Weak+Gold", "Repair+Gold")


def weighted_predictions(matrices, weak, gold, method, c_value, mass):
    positions, labels, weights, info = source_targets(weak, gold, method, balance=True)
    n_gold = info["n_gold"]
    require(n_gold == BUDGET and len(set(positions)) == len(positions), "Unexpected training sample IDs")
    if mass:
        require(np.allclose([info["weight_gold"], info["weight_weak"]], .5, atol=1e-12, rtol=0), "Missing mixed source")
        weights[:n_gold] *= (1 - mass) / .5
        weights[n_gold:] *= mass / .5
    require(np.isclose(weights[:n_gold].sum(), 1 - mass) and np.isclose(weights[n_gold:].sum(), mass),
            "Wrong source weights")
    model, warnings = fit_model(matrices[0][positions], labels, weights, c_value)
    return model.predict(matrices[1]), len(warnings)


def fit_partition(source, output, dataset, split, evidence):
    folder = source / f"{dataset}_{split}"
    config = evidence.json(folder / "config.json")
    require(evidence.json(folder / "status.json")["status"] == "completed" and config["policy"] == "random"
            and config["dataset"] == dataset and config["split_seed"] == split
            and set(SEEDS) <= set(config["seeds"]) and BUDGET in config["budgets"], "Unexpected A2 run")
    data = repo_path(config["data_path"])
    evidence.check(data, config["data_sha256"])
    train, test = split_frames(text_only(data), split, evidence.json(folder / "split.json"))
    ids = train.id.tolist()
    test_ids = test.id.tolist()
    matrices, _ = fixed_tfidf(train, test, config["protocol"]["features"])
    base = folder / "baseline"
    original = weak_cache(base / "train_baseline_labels.npz", sealed_files(base, evidence), ids, evidence)
    models, bundle = [], {"test_ids": np.asarray(test_ids)}
    for seed in SEEDS:
        seed_folder = folder / f"seed_{seed}"
        cell = seed_folder / "budget_100"
        hashes = sealed_files(cell, evidence)
        repaired = weak_cache(cell / "train_repaired_labels.npz", hashes, ids, evidence)
        order = train.iloc[random_order(train, seed)[:BUDGET]].id.tolist()
        require(evidence.json(seed_folder / "query_order.json")["ids"][:BUDGET] == order,
                "Paid query identities differ")
        ledger = seed_folder / "query_ledger.jsonl"
        if (cell / "historical_source.json").exists():
            ledger = repo_path(evidence.json(cell / "historical_source.json")["query_ledger"])
        evidence.check(ledger)
        paid = read_paid_prefix(ledger, BUDGET, ids, expected_order=order)
        for name in ("paid_prefix.json", "C_selection.json", "repair.json"):
            evidence.check(cell / name, hashes[cell / name])
        require(paid == evidence.json(cell / "paid_prefix.json")["entries"], "Query receipt differs")
        cv = evidence.json(cell / "C_selection.json")
        repair = evidence.json(cell / "repair.json")["repair"]
        require(cv["paid_ids"] == order == repair["queried_ids"] and cv["new_label_queries"] == 0,
                "Fit inputs differ from paid CV or repair")
        c_value = cv["selected_C"]
        gold = {entry["position"]: entry["label"] for entry in paid}
        for route, mass in [("Direct", 0.0), *product(ROUTES, MASSES)]:
            weak = repaired if route == "Repair+Gold" else original
            prediction, warnings = weighted_predictions(matrices, weak, gold, route, c_value, mass)
            column = f"seed_{seed}_{route}_{mass:g}"
            bundle[column] = prediction.astype(np.int8)
            endpoint = mass in (0, .5)
            if endpoint:
                path = cell / f"tfidf_{route.replace('+', '_')}_test_predictions.csv"
                evidence.check(path, hashes[path])
                require(np.array_equal(prediction, prediction_values(path, test_ids)),
                        f"Mismatch with same-run A2: {dataset} {split} {column}")
            models.append(dict(dataset=dataset, split_seed=split, seed=seed, budget=BUDGET,
                               route=route, weak_mass=mass, C=c_value, repair_status=repair["status"],
                               convergence_warnings=warnings, column=column, exact_a2_endpoint=endpoint))
    path = output / f"{dataset}_{split}.npz"
    np.savez_compressed(path, **bundle)
    print(f"{dataset} {split}: saved {len(models)} models", flush=True)
    return path, file_hash(path), data, models


def summarize(scores):
    index = ["dataset", "split_seed", "seed"]
    direct = scores[scores.route == "Direct"].set_index(index).macro_f1
    pairs = scores[scores.route != "Direct"].pivot(index=index + ["weak_mass"], columns="route", values="macro_f1")
    pairs = pairs.join(direct.rename("Direct"))
    pairs["repair_minus_original"] = pairs["Repair+Gold"] - pairs["Weak+Gold"]
    pairs["repair_minus_direct"] = pairs["Repair+Gold"] - pairs.Direct
    pairs["original_minus_direct"] = pairs["Weak+Gold"] - pairs.Direct
    summaries = []
    for keys in (["dataset", "split_seed", "route", "weak_mass"], ["dataset", "route", "weak_mass"]):
        summary = scores.groupby(keys, as_index=False).agg(
            n_cells=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"),
            recall_class_0=("recall_class_0", "mean"), recall_class_1=("recall_class_1", "mean"))
        if "split_seed" not in keys:
            summary["split_seed"] = "both"
        summaries.append(summary)
    return pairs.reset_index(), pd.concat(summaries, ignore_index=True)


def draw(summary, destination):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), sharex=True)
    for ax, dataset, title in zip(axes, DATASETS, ("IMDb", "AG News")):
        data = summary[(summary.dataset == dataset) & (summary.split_seed == "both")]
        direct = float(data.loc[data.route == "Direct", "macro_f1"].iloc[0])
        ax.axhline(direct, color="#555555", linestyle=":", label="Direct (gold only)")
        for route, label, color, marker in zip(ROUTES, ("Original weak labels", "Repaired weak labels"),
                                                 ("#176B87", "#AD5028"), ("o", "s")):
            line = data[data.route == route].sort_values("weak_mass")
            ax.plot([0, *(line.weak_mass * 100)], [direct, *line.macro_f1],
                    marker=marker, color=color, label=label)
        ax.set(title=title, xticks=[0, 10, 25, 50], xlabel="Weak-label share of training weight (%)")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Test macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/followup_a2"))
    parser.add_argument("--output", type=Path, default=Path("outputs/repair_weight_followup"))
    parser.add_argument("--report", type=Path, default=Path("reports/repair_followup"))
    args = parser.parse_args()
    source, output, report = map(repo_path, [args.source, args.output, args.report])
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), f"Use a fresh prediction directory: {output}")
    report.mkdir(parents=True, exist_ok=True)
    evidence = Evidence()
    with threadpool_limits(limits=1):
        parts = [fit_partition(source, output, dataset, split, evidence) for dataset, split in product(DATASETS, SPLITS)]
    rows = []
    for path, digest, data, models in parts:
        require(file_hash(path) == digest, "Saved predictions changed")
        with np.load(path, allow_pickle=False) as predictions:
            truth = read_test_truth(data, predictions["test_ids"].tolist())
            for record in models:
                rows.append({**record, **metrics(truth, predictions[record["column"]])})
    scores = pd.DataFrame(rows)
    paired, summary = summarize(scores)
    counts = dict(models=len(scores), same_run_a2_endpoint_checks=int(scores.exact_a2_endpoint.sum()),
                  paired_cells_by_mass=len(paired), convergence_warnings=int(scores.convergence_warnings.sum()))
    require((len(scores), counts["same_run_a2_endpoint_checks"], len(paired)) == (140, 60, 60), "Incomplete grid")
    for name, frame in (("scores", scores), ("paired", paired), ("summary", summary)):
        frame.to_csv(report / f"weight_{name}.csv", index=False)
    draw(summary, report / "weight_curves.png")
    save_json(output / "input_and_prediction_digests.json",
              {"inputs": evidence.hashes, "predictions": {path.name: digest for path, digest, _, _ in parts}})
    save_json(output / "environment.json", environment_record())
    save_json(report / "weight_verification.json", {"status": "passed", **counts, "queries_added_by_sweep": 0,
              "all_predictions_saved_before_scoring": True, "endpoint_reference": source.relative_to(repo_path(".")).as_posix()})
    print(counts)


if __name__ == "__main__":
    main()
