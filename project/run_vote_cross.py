"""Cross original/repaired rule votes with original/repaired Snorkel fits on frozen A2 cells."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from project import run_budget_v2 as v2
from project.classifier_stability import read_paid_prefix, source_targets
from project.portable_paths import repo_path, repo_relative
from project.run_downstream_repair_ablation import file_hash, sealed_files
from project.run_experiments import random_order, save_json
from project.run_full_gold_reference import fixed_tfidf, prediction_values, read_labels, split_frames, text_only
from project.run_robustness_extension import Evidence, ROOT, load_cache, require
from project.run_snorkel_holdout import hard_labels, refit_training_model
from project.verify_robustness_extension import metrics

ARMS = ("A", "B", "C", "D", "M0", "M1")
ENDPOINTS = {"A": "Weak_Gold", "D": "Repair_Gold"}
SPLITS = (20261012, 20261104)
SEEDS = range(1, 6)
BUDGET = 100


def majority(votes):
    zero, one = (votes == 0).sum(axis=1), (votes == 1).sum(axis=1)
    result = np.full(len(votes), -1, dtype=np.int8)
    result[zero > one] = 0
    result[one > zero] = 1
    return result


def load_votes(path, hashes, ids, evidence):
    evidence.check(path, hashes[path])
    votes, weak = load_cache(path, ids)
    require(votes.ndim == 2 and votes.shape[0] == len(ids) and np.isin(votes, [-1, 0, 1]).all(),
            f"Invalid rule vote matrix: {path}")
    return votes, weak


def paid_settings(cell, seed, train, hashes, evidence):
    for name in ("paid_prefix.json", "C_selection.json", "repair.json"):
        evidence.check(cell / name, hashes[cell / name])
    train_ids = train.id.tolist()
    order = train.iloc[random_order(train, seed)[:BUDGET]].id.tolist()
    ledger = cell.parent / "query_ledger.jsonl"
    evidence.check(ledger)
    entries = read_paid_prefix(ledger, BUDGET, train_ids, expected_order=order)
    receipt = evidence.json(cell / "paid_prefix.json")
    selection = evidence.json(cell / "C_selection.json")
    repair = evidence.json(cell / "repair.json")["repair"]
    require(entries == receipt["entries"] and receipt["query_count"] == BUDGET
            and repair["status"] == "repaired" and repair["query_count"] == selection["paid_count"] == BUDGET
            and repair["queried_ids"] == selection["paid_ids"] == order and selection["new_label_queries"] == 0,
            f"Inconsistent repair or paid-label record: {cell}")
    return {e["position"]: e["label"] for e in entries}, selection["selected_C"]


def fit_partition(folder, output, dataset, split, evidence):
    config = evidence.json(folder / "config.json")
    require(config["dataset"] == dataset and config["split_seed"] == split and config["policy"] == "random"
            and evidence.json(folder / "status.json")["status"] == "completed", f"Unexpected A2 source: {folder}")
    label_model = config["protocol"]["label_model"]
    require(label_model["seed"] == 123 and label_model["device"] == "cpu", "Unexpected label model settings")
    epochs = label_model["epochs"]
    data = repo_path(config["data_path"], root=ROOT)
    evidence.check(data, config["data_sha256"])
    train, test = split_frames(text_only(data), split, evidence.json(folder / "split.json"))
    ids, test_ids = train.id.tolist(), test.id.tolist()
    matrices, _ = fixed_tfidf(train, test, config["protocol"]["features"])
    baseline = folder / "baseline"
    old_votes, old_labels = load_votes(baseline / "train_baseline_labels.npz",
                                        sealed_files(baseline, evidence), ids, evidence)
    original = refit_training_model(old_votes, old_labels, epochs)
    old_majority = majority(old_votes)
    output.mkdir()
    pending = []
    for seed in SEEDS:
        cell = folder / f"seed_{seed}" / f"budget_{BUDGET}"
        hashes = sealed_files(cell, evidence)
        gold, c_value = paid_settings(cell, seed, train, hashes, evidence)
        new_votes, new_labels = load_votes(cell / "train_repaired_labels.npz", hashes, ids, evidence)
        require(old_votes.shape == new_votes.shape, "Rule columns changed between conditions")
        # The saved query matrices follow the original rule order; edits retain rule identities.
        for votes, name in ((old_votes, "before.npy"), (new_votes, "actual_query_outputs.npy")):
            path = cell / "repair_execution" / name
            evidence.check(path)
            require(np.array_equal(votes[list(gold)], np.load(path, allow_pickle=False)), f"Misaligned votes: {path}")
        repaired = refit_training_model(new_votes, new_labels, epochs)
        weak_labels = dict(A=old_labels, B=hard_labels(repaired, old_votes), C=hard_labels(original, new_votes),
                           D=new_labels, M0=old_majority, M1=majority(new_votes))
        frozen = {"train_ids": np.asarray(ids, dtype=str), "test_ids": np.asarray(test_ids, dtype=str)}
        for arm, weak in weak_labels.items():
            prediction, detail = v2.train_predict_balanced(*matrices, weak, gold, "Weak+Gold", c_value)
            require(detail["n_gold"] == BUDGET and detail["n_weak"] > 0, "Missing supervision source")
            if arm in ENDPOINTS:
                ref = cell / f"tfidf_{ENDPOINTS[arm]}_test_predictions.csv"
                evidence.check(ref, hashes[ref])
                require(np.array_equal(prediction, prediction_values(ref, test_ids)), f"A2 endpoint differs: {ref}")
            frozen[f"weak_{arm}"] = np.asarray(weak, dtype=np.int8)
            frozen[f"pred_{arm}"] = np.asarray(prediction, dtype=np.int8)
        bundle = output / f"seed_{seed}.npz"
        np.savez_compressed(bundle, **frozen)
        pending.append((bundle, file_hash(bundle), seed, gold, c_value))
    return data, ids, test_ids, pending


def evaluate(partitions):
    rows = []
    for (dataset, split), (data, ids, test_ids, pending) in partitions.items():
        train_truth, test_truth = read_labels(data, ids), read_labels(data, test_ids)
        for path, digest, seed, gold, c_value in pending:
            require(file_hash(path) == digest, f"Predictions changed before scoring: {path}")
            paid = np.fromiter(gold, dtype=int)
            require(np.array_equal(train_truth[paid], list(gold.values())), "Gold receipt differs from corpus")
            with np.load(path, allow_pickle=False) as frozen:
                for arm in ARMS:
                    weak, pred = frozen[f"weak_{arm}"], frozen[f"pred_{arm}"]
                    positions, targets, weights, detail = source_targets(weak, gold, "Weak+Gold", balance=True)
                    after_gold = slice(detail["n_gold"], None)
                    weak_positions = positions[after_gold]
                    wrong = targets[after_gold] != train_truth[weak_positions]
                    covered, eligible = len(weak_positions), len(ids) - len(paid)
                    require(covered > 0 and np.isclose(weights[after_gold].sum(), 0.5), "Weak weight changed")
                    score = metrics(test_truth, pred)
                    rows.append(dict(dataset=dataset, split_seed=split, seed=seed, budget=BUDGET, arm=arm,
                                     C=c_value, macro_f1=score["macro_f1"], recall_class_0=score["recall_class_0"],
                                     recall_class_1=score["recall_class_1"], global_accuracy=score["global_accuracy"],
                                     weak_error_mass=weights[after_gold][wrong].sum(), weak_coverage=covered / eligible,
                                     weak_accuracy_on_covered=1 - wrong.mean(), weak_covered=covered,
                                     weak_wrong=wrong.sum(), weak_eligible=eligible))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/followup_a2"))
    parser.add_argument("--output", type=Path, default=Path("outputs/vote_cross"))
    parser.add_argument("--report", type=Path, default=Path("reports/vote_cross"))
    args = parser.parse_args()
    source, output, report = [repo_path(p, root=ROOT) for p in (args.source, args.output, args.report)]
    output.mkdir(parents=True, exist_ok=False)
    evidence, partitions = Evidence(), {}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for dataset, split in product(("agnews", "imdb"), SPLITS):
            name = f"{dataset}_{split}"
            partitions[dataset, split] = fit_partition(source / name, output / name, dataset, split, evidence)
            print(f"{name}: six arms frozen for each of five seeds", flush=True)
    hashes = {repo_relative(path, root=ROOT): digest for _, _, _, pending in partitions.values()
              for path, digest, _, _, _ in pending}
    require(len(hashes) == 20, "Incomplete prediction grid")
    save_json(output / "evaluation_boundary.json", dict(frozen_prediction_bundles=hashes,
              source=repo_relative(source, root=ROOT), source_hashes=evidence.hashes,
              new_label_queries=0, downstream_fits=len(ARMS) * len(hashes),
              evaluation="All predictions frozen before reading unpaid training truth or test truth."))
    scores = evaluate(partitions)
    report.mkdir(parents=True, exist_ok=True)
    temporary = report / "scores.csv.tmp"
    scores.to_csv(temporary, index=False)
    temporary.replace(report / "scores.csv")
    save_json(output / "status.json", dict(status="completed", paired_cells=len(hashes), score_rows=len(scores)))


if __name__ == "__main__":
    main()
