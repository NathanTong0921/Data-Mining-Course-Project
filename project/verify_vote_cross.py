"""Independently replay the six vote/aggregation arms and audit their frozen scores."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from snorkel.labeling.model import LabelModel
from threadpoolctl import threadpool_limits

from project.run_full_gold_reference import fixed_tfidf, text_only
from project.run_robustness_extension import require

ARMS = ("A", "B", "C", "D", "M0", "M1")
PARTITIONS = tuple(product(("agnews", "imdb"), (20261012, 20261104)))
SEEDS = range(1, 6)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def vote_cache(path, ids):
    with np.load(path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["ids"], ids, err_msg=str(path))
        votes, labels = cache["lf_matrix"].astype(int), cache["weak_labels"]
    require(votes.ndim == 2 and votes.shape[0] == len(ids) and np.isin(votes, [-1, 0, 1]).all(),
            f"Invalid rule votes in {path}")
    return votes, labels


def fit_aggregator(votes, config):
    model = LabelModel(cardinality=2, device="cpu", verbose=False)
    model.fit(L_train=votes, seed=config["seed"], n_epochs=config["epochs"],
              log_freq=config["epochs"], progress_bar=False)
    return model


def aggregate(votes, model):
    probabilities = model.predict_proba(L=votes)
    require(np.isfinite(probabilities).all(), "Non-finite label model probabilities")
    return np.where(np.any(votes != -1, axis=1), probabilities.argmax(axis=1), -1)


def majority(votes):
    difference = (votes == 1).sum(axis=1) - (votes == 0).sum(axis=1)
    return np.select((difference > 0, difference < 0), (1, 0), default=-1)


def source_weights(labels):
    classes, frequencies = np.unique(labels, return_counts=True)
    require(len(classes) > 0, "Empty supervision source")
    by_class = dict(zip(classes, 0.5 / (len(classes) * frequencies), strict=True))
    weights = np.array([by_class[k] for k in labels])
    np.testing.assert_allclose(weights.sum(), 0.5, rtol=0, atol=1e-12)
    return weights


def check_arm(row, weak, pred, matrices, paid, gold, train_truth, test_truth, c_value):
    unpaid = np.ones(len(weak), dtype=bool)
    unpaid[paid] = False
    covered = unpaid & (weak >= 0)
    pseudo = weak[covered]
    weak_weights = source_weights(pseudo)
    rows = np.concatenate((paid, np.flatnonzero(covered)))
    targets = np.concatenate((gold, pseudo))
    model = LogisticRegression(C=c_value, solver="liblinear", max_iter=1000, random_state=123)
    model.fit(matrices[0][rows], targets, sample_weight=np.concatenate((source_weights(gold), weak_weights)))
    np.testing.assert_array_equal(model.predict(matrices[1]), pred, err_msg=f"Downstream refit {row.name}")
    recalls = recall_score(test_truth, pred, labels=[0, 1], average=None, zero_division=0)
    wrong = pseudo != train_truth[covered]
    return dict(macro_f1=f1_score(test_truth, pred, labels=[0, 1], average="macro", zero_division=0),
                recall_class_0=recalls[0], recall_class_1=recalls[1],
                global_accuracy=accuracy_score(test_truth, pred), weak_error_mass=weak_weights[wrong].sum(),
                weak_covered=covered.sum(), weak_wrong=wrong.sum(), weak_eligible=unpaid.sum(),
                weak_coverage=covered.sum() / unpaid.sum(), weak_accuracy_on_covered=(~wrong).mean())


def verify_partition(dataset, split, args, scores):
    name = f"{dataset}_{split}"
    folder = args.source / name
    split_record = read(folder / "split.json")
    train, test = [np.asarray(split_record[f"{part}_ids"]) for part in ("train", "test")]
    require(len(set(train) | set(test)) == len(train) + len(test), f"Overlapping or duplicate IDs in {name}")
    config = read(folder / "config.json")["protocol"]
    data_path = args.data / f"{dataset}.csv"
    texts = text_only(data_path).set_index("id")
    matrices, _ = fixed_tfidf(texts.loc[train], texts.loc[test], config["features"])
    truth = pd.read_csv(data_path, usecols=["id", "label"]).set_index("id", verify_integrity=True).label
    train_truth, test_truth = truth.loc[train].values, truth.loc[test].values
    require(np.isin(train_truth, [0, 1]).all() and np.isin(test_truth, [0, 1]).all(), "Invalid gold labels")
    original, original_labels = vote_cache(folder / "baseline/train_baseline_labels.npz", train)
    old_model = fit_aggregator(original, config["label_model"])
    old_weak = aggregate(original, old_model)
    np.testing.assert_array_equal(old_weak, original_labels, err_msg=f"A2 original labels {name}")
    old_majority = majority(original)
    for seed in SEEDS:
        cell = folder / f"seed_{seed}/budget_100"
        repaired, repaired_labels = vote_cache(cell / "train_repaired_labels.npz", train)
        require(repaired.shape == original.shape, f"Vote matrix shapes differ for {name} seed {seed}")
        new_model = fit_aggregator(repaired, config["label_model"])
        expected = {"A": old_weak, "B": aggregate(original, new_model),
                    "C": aggregate(repaired, old_model), "D": aggregate(repaired, new_model),
                    "M0": old_majority, "M1": majority(repaired)}
        np.testing.assert_array_equal(expected["D"], repaired_labels, err_msg=f"A2 repaired labels {name} {seed}")
        receipt = read(cell / "paid_prefix.json")
        paid_in_query_order = pd.DataFrame(receipt["entries"])
        paid = paid_in_query_order.sort_values("position")
        positions, gold = paid.position.values, paid.label.values
        require(len(paid) == paid.position.nunique() == receipt["query_count"] == 100, "Invalid paid budget")
        require((positions >= 0).all() and (positions < len(train)).all(), "Invalid paid positions")
        np.testing.assert_array_equal(train[positions], paid.id)
        np.testing.assert_array_equal(train_truth[positions], gold)
        execution = cell / "repair_execution"
        for matrix, basename in [(original, "before.npy"), (repaired, "actual_query_outputs.npy")]:
            np.testing.assert_array_equal(matrix[paid_in_query_order.position], np.load(execution / basename),
                                          err_msg=f"Rule columns/paid votes {name} {seed} {basename}")
        c_value = read(cell / "C_selection.json")["selected_C"]
        with np.load(args.input / name / f"seed_{seed}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["train_ids"], train)
            np.testing.assert_array_equal(saved["test_ids"], test)
            for arm in ARMS:
                row = scores.loc[dataset, split, seed, arm]
                weak, pred = saved[f"weak_{arm}"], saved[f"pred_{arm}"]
                np.testing.assert_array_equal(weak, expected[arm], err_msg=f"Weak label mismatch {row.name}")
                if arm in ("A", "D"):
                    route = "Weak_Gold" if arm == "A" else "Repair_Gold"
                    reference = pd.read_csv(cell / f"tfidf_{route}_test_predictions.csv")
                    np.testing.assert_array_equal(reference.id, test)
                    np.testing.assert_array_equal(pred, reference.prediction, err_msg=f"A2 endpoint {row.name}")
                expected_scores = check_arm(row, weak, pred, matrices, positions, gold, train_truth, test_truth,
                                            c_value)
                validate_row(row, expected_scores, c_value)


def validate_row(row, expected, c_value):
    require(row["budget"] == 100 and row["C"] == c_value, f"Wrong budget or C for {row.name}")
    for metric, value in expected.items():
        np.testing.assert_allclose(row[metric], value, rtol=0, atol=1e-12, err_msg=f"{row.name} {metric}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/followup_a2"))
    parser.add_argument("--input", type=Path, default=Path("outputs/vote_cross"))
    parser.add_argument("--report", type=Path, default=Path("reports/vote_cross"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    keys = ["dataset", "split_seed", "seed", "arm"]
    scores = pd.read_csv(args.report / "scores.csv").set_index(keys, verify_integrity=True)
    require(set(scores.index) == {(d, s, k, a) for d, s in PARTITIONS for k in SEEDS for a in ARMS},
            "Unexpected dataset, split, seed or arm in score table")
    boundary = read(args.input / "evaluation_boundary.json")
    bundles = {Path(*Path(path).parts[-2:]): digest for path, digest in boundary["frozen_prediction_bundles"].items()}
    require(set(bundles) == {Path(f"{d}_{s}/seed_{k}.npz") for d, s in PARTITIONS for k in SEEDS}
            and boundary["new_label_queries"] == 0 and boundary["downstream_fits"] == len(scores),
            "Incomplete frozen predictions or unexpected additional queries")
    for path, digest in bundles.items():
        with (args.input / path).open("rb") as handle:
            require(hashlib.file_digest(handle, "sha256").hexdigest() == digest, f"Changed predictions: {path}")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for dataset, split in PARTITIONS:
            verify_partition(dataset, split, args, scores)
    print(json.dumps(dict(status="passed", paired_cells=20, downstream_models_refitted=120,
                          weak_label_vectors_reproduced=120, a2_downstream_endpoints_matched=40)))


if __name__ == "__main__":
    main()
