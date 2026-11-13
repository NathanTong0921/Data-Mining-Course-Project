"""Training-only regularization diagnostics and paid-gold reference CV.

This module never parses the CSV label column or produces test predictions.
Gold labels enter only through the requested prefix of an existing paid ledger.
The CV selector is deliberately Direct-only: no repaired pseudo-labels enter CV.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from project.replay_class_balanced import balanced_training_targets, cache_labels
from project.run_experiments import clean_text, environment_record, save_json, training_targets


CANDIDATES = (100.0, 1000.0, 10000.0)
FALLBACK_C = 1000.0
SEEDS = (1, 2, 3)
BUDGETS = (20, 50, 100, 150)
DATASETS = ("sms", "agnews")
PROTOCOL_PATH = Path(__file__).with_name("stability_protocol_20261020.json")
REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(repo_path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(repo_path(path).read_text(encoding="utf-8"))


def load_text_only(path: Path, source_config: dict, saved_split: dict):
    """Recover the original training order without parsing any truth column."""
    path = repo_path(path)
    if sha256(path) != source_config["data"]["source_sha256"]:
        raise ValueError("Data file checksum differs from the completed source run")
    raw = pd.read_csv(path, usecols=["id", "text"], dtype={"id": str, "text": str})
    if raw.isna().any().any() or raw.id.duplicated().any():
        raise ValueError("Missing text/ID or duplicate IDs")
    raw["raw_text_sha256"] = raw.text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    raw["text"] = raw.text.map(clean_text)
    cleaned = raw.loc[raw.text.notna()].reset_index(drop=True)
    cleaned["clean_text_sha256"] = cleaned.text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    fingerprint = hashlib.sha256(cleaned[["id", "text"]].to_json(
        orient="records", force_ascii=False).encode("utf-8")).hexdigest()
    if fingerprint != source_config["data"]["cleaned_id_text_sha256"]:
        raise ValueError("Cleaned text/order checksum differs from the completed source run")
    records = {row["id"]: row for row in saved_split["records"]}
    if len(records) != len(saved_split["records"]) or set(records) != set(cleaned.id):
        raise ValueError("Saved split records differ from the cleaned data IDs")
    for row in cleaned.to_dict("records"):
        if any(row[key] != records[row["id"]][key]
               for key in ("raw_text_sha256", "clean_text_sha256")):
            raise ValueError("Saved split text fingerprints differ")
    train_ids, test_ids = saved_split["train_ids"], saved_split["test_ids"]
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError("Duplicate IDs within saved partitions")
    if set(train_ids) & set(test_ids):
        raise ValueError("Training and test IDs overlap")
    indexed = cleaned.set_index("id")
    train = indexed.loc[train_ids].reset_index()
    if set(train.text) & set(indexed.loc[test_ids].text):
        raise ValueError("Training and test duplicate text groups overlap")
    # No test dataframe or test target survives this boundary.
    return train[["id", "text", "clean_text_sha256"]].copy()


def read_paid_prefix(path: Path, budget: int, train_ids, expected_order=None):
    """Stop reading at B, so future paid labels never reach a B-cell selector."""
    if budget < 1:
        raise ValueError("A paid-gold selector needs a positive budget")
    positions = {sample_id: pos for pos, sample_id in enumerate(train_ids)}
    if len(positions) != len(train_ids):
        raise ValueError("Duplicate training IDs")
    entries, seen = [], set()
    with repo_path(path).open(encoding="utf-8") as handle:
        for index in range(budget):
            line = handle.readline()
            if not line:
                raise ValueError("Requested budget exceeds the recorded paid prefix")
            entry = json.loads(line)
            sample_id, label = entry["id"], entry["label"]
            if sample_id not in positions or sample_id in seen or label not in (0, 1):
                raise ValueError("Invalid ID, duplicate query, or non-binary paid label")
            if entry.get("cumulative_unique_queries") != index + 1:
                raise ValueError("Ledger query count is not sequential")
            if expected_order is not None and sample_id != expected_order[index]:
                raise ValueError("Ledger is not the saved query-order prefix")
            seen.add(sample_id)
            entries.append({"id": sample_id, "position": positions[sample_id], "label": int(label)})
    return entries


def validate_saved_query_prefix(order, train_ids, maximum_budget, seed):
    """Original runner saves only the max-budget prefix, not a full permutation."""
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("Duplicate training IDs")
    if len(order) != maximum_budget or len(set(order)) != len(order):
        raise ValueError("Saved query prefix has incorrect length or duplicate IDs")
    if not set(order).issubset(set(train_ids)):
        raise ValueError("Saved query prefix includes IDs outside the training pool")
    expected_positions = np.random.default_rng(seed).permutation(len(train_ids))[:maximum_budget]
    expected_ids = [train_ids[pos] for pos in expected_positions]
    if order != expected_ids:
        raise ValueError("Saved query prefix differs from the original seeded random selection")


def source_targets(weak, gold, method, balance):
    if balance:
        return balanced_training_targets(weak, gold, method)
    positions, targets, weights, detail = training_targets(weak, gold, method)
    source_info, offset = {}, 0
    for source in ("gold", "weak"):
        size = detail[f"n_{source}"]
        local_y, local_w = targets[offset:offset + size], weights[offset:offset + size]
        source_info[source] = {
            "class_0": int(np.count_nonzero(local_y == 0)),
            "class_1": int(np.count_nonzero(local_y == 1)),
            "class_0_weight": float(local_w[local_y == 0].sum()),
            "class_1_weight": float(local_w[local_y == 1].sum()),
            "weight_total": float(local_w.sum()),
        }
        offset += size
    detail["source_class_counts_and_weights"] = source_info
    return positions, targets, weights, detail


def fit_model(x, targets, weights, c_value):
    if c_value <= 0 or not np.isfinite(c_value):
        raise ValueError("C must be finite and positive")
    model = LogisticRegression(C=float(c_value), solver="liblinear", max_iter=1000,
                               random_state=123, class_weight=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, targets, sample_weight=weights)
    return model, [str(item.message) for item in caught]


def training_diagnostic(x_train, weak, gold, method, c_value, balance):
    """Return training behavior only; accepts no evaluation features or truth."""
    positions, targets, weights, detail = source_targets(weak, gold, method, balance)
    started = time.perf_counter()
    classes = np.unique(targets)
    if len(classes) < 2:
        prediction = np.full(x_train.shape[0], int(classes[0]) if len(classes) else -1)
        detail.update(classifier_status="one_class_constant" if len(classes) else "no_labels_abstain",
                      coefficient_l2_norm=None, intercept=None, classifier_iterations=0,
                      convergence_warnings=[])
    else:
        model, caught = fit_model(x_train[positions], targets, weights, c_value)
        prediction = model.predict(x_train)
        detail.update(classifier_status="fitted", coefficient_l2_norm=float(np.linalg.norm(model.coef_)),
                      intercept=model.intercept_.tolist(), classifier_iterations=int(model.n_iter_.max()),
                      convergence_warnings=caught)
    source_gold = gold if method != "Weak" else {}
    recalls = {}
    for label in (0, 1):
        indices = [pos for pos, target in source_gold.items() if target == label]
        recalls[str(label)] = {"count": len(indices), "training_recall":
                              float(np.mean(prediction[indices] == label)) if indices else None}
    detail.update(C=float(c_value), method=method, balanced_within_source=bool(balance),
                  total_training_weight=float(weights.sum()),
                  target_positive_fraction=float(np.mean(targets == 1)) if len(targets) else None,
                  weighted_target_positive_mass=float(weights[targets == 1].sum()),
                  training_pool_positive_prediction_fraction=float(np.mean(prediction == 1)),
                  queried_gold_training_recall=recalls, new_label_queries=0,
                  seconds=time.perf_counter() - started)
    return detail


def paid_group_folds(labels, groups, seed):
    """Find at most three usable stratified folds, never split duplicate texts."""
    labels, groups = np.asarray(labels, dtype=int), np.asarray(groups)
    if len(labels) != len(groups) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid binary labels/groups")
    if len(np.unique(labels)) < 2:
        return [], {"reason": "paid_prefix_has_fewer_than_two_classes", "attempts": []}
    class_groups = {str(label): len(np.unique(groups[labels == label])) for label in (0, 1)}
    max_folds = min(3, len(np.unique(groups)), *class_groups.values(),
                    int(np.min(np.bincount(labels, minlength=2))))
    attempts = []
    if max_folds < 2:
        return [], {"reason": "fewer_than_two_distinct_paid_groups_in_a_class",
                    "class_group_counts": class_groups, "attempts": attempts}
    for n_splits in range(max_folds, 1, -1):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            folds = list(splitter.split(np.zeros((len(labels), 1)), labels, groups=groups))
        reasons = []
        for fold, (train, valid) in enumerate(folds):
            if set(groups[train]) & set(groups[valid]):
                reasons.append(f"fold_{fold}_group_overlap")
            if len(np.unique(labels[train])) < 2 or len(np.unique(labels[valid])) < 2:
                reasons.append(f"fold_{fold}_missing_class")
        attempts.append({"n_splits": n_splits, "invalid_reasons": reasons,
                         "warnings": [str(item.message) for item in caught]})
        if not reasons:
            return folds, {"reason": None, "n_splits": n_splits,
                           "class_group_counts": class_groups, "attempts": attempts}
    return [], {"reason": "stratified_group_folds_could_not_keep_both_classes",
                "class_group_counts": class_groups, "attempts": attempts}


def choose_smallest_best(candidate_means):
    """Deterministic 1e-12 tie tolerance; no test information is accepted."""
    best = max(candidate_means.values())
    return min(float(c) for c, mean in candidate_means.items() if abs(mean - best) <= 1e-12)


def select_c_from_paid_gold(x_train, train_groups, paid_entries, *, seed,
                            candidates=CANDIDATES, fallback_c=FALLBACK_C):
    """Use Direct-only grouped CV on paid labels; no pseudo-label input exists.

    x_train is a text-only TF-IDF fitted once on the entire outer training pool.
    Thus this is explicitly transductive feature preprocessing within paid CV;
    no outer test text or any non-prefix labels participate.
    """
    positions = np.array([row["position"] for row in paid_entries], dtype=int)
    labels = np.array([row["label"] for row in paid_entries], dtype=int)
    if len(set(positions.tolist())) != len(positions):
        raise ValueError("Duplicate positions in paid prefix")
    if len(positions) and ((positions < 0).any() or (positions >= x_train.shape[0]).any()):
        raise ValueError("Paid position outside training matrix")
    if len(train_groups) != x_train.shape[0] or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid paid labels or training groups")
    candidates = tuple(sorted(set(float(c) for c in candidates)))
    if not candidates or any(c <= 0 or not np.isfinite(c) for c in candidates):
        raise ValueError("Invalid C candidates")
    groups = np.asarray(train_groups)[positions]
    folds, fold_info = paid_group_folds(labels, groups, seed)
    result = {"selection_reference": "Direct-only, class-balanced, paid-gold grouped CV",
              "paid_count": len(paid_entries), "paid_ids": [row["id"] for row in paid_entries],
              "new_label_queries": 0, "selected_C": float(fallback_c), "candidate_C": list(candidates),
              "fallback_C": float(fallback_c), "fold_construction": fold_info,
              "status": "fallback", "fallback_reason": fold_info["reason"],
              "candidate_results": [], "folds": [],
              "shared_use": "Reuse selected C for Direct, Weak+Gold and Repair+Gold in this cell; not each method's optimum",
              "feature_scope": "TF-IDF fitted on full outer training texts, not separately on paid CV folds; no test texts"}
    if not folds:
        return result
    for fold, (train, valid) in enumerate(folds):
        result["folds"].append({"fold": fold,
                                "train_paid_ids": [paid_entries[i]["id"] for i in train],
                                "validation_paid_ids": [paid_entries[i]["id"] for i in valid],
                                "train_group_hashes": sorted(set(groups[train].tolist())),
                                "validation_group_hashes": sorted(set(groups[valid].tolist()))})
    invalid = False
    means = {}
    for c_value in candidates:
        candidate = {"C": c_value, "fold_results": []}
        scores = []
        for fold, (train, valid) in enumerate(folds):
            train_labels = labels[train]
            weights = np.zeros(len(train), dtype=float)
            for label in (0, 1):
                mask = train_labels == label
                weights[mask] = 0.5 / int(mask.sum())
            row = {"fold": fold, "n_train": len(train), "n_validation": len(valid),
                   "training_weight_sum": float(weights.sum()), "training_class_0_weight": float(weights[train_labels == 0].sum()),
                   "training_class_1_weight": float(weights[train_labels == 1].sum())}
            try:
                model, caught = fit_model(x_train[positions[train]], train_labels, weights, c_value)
                predicted = model.predict(x_train[positions[valid]])
                score = float(f1_score(labels[valid], predicted, labels=[0, 1], average="macro", zero_division=0))
                row.update(status="fitted", macro_f1=score, classifier_iterations=int(model.n_iter_.max()),
                           convergence_warnings=caught)
                scores.append(score)
                if caught:
                    invalid = True
            except (ValueError, FloatingPointError) as exc:
                row.update(status="fit_failed", macro_f1=None, error=f"{type(exc).__name__}: {exc}")
                invalid = True
            candidate["fold_results"].append(row)
        candidate["mean_macro_f1"] = float(np.mean(scores)) if len(scores) == len(folds) else None
        result["candidate_results"].append(candidate)
        if candidate["mean_macro_f1"] is not None:
            means[c_value] = candidate["mean_macro_f1"]
    if invalid or len(means) != len(candidates):
        result["fallback_reason"] = "candidate_fit_failed_or_warned; no incomplete candidate comparison"
    else:
        result.update(status="selected", fallback_reason=None, selected_C=choose_smallest_best(means))
    return result


def prepare_dataset(dataset, source_root, data_root, input_paths):
    folder = source_root / f"{dataset}_budget"
    config_path, split_path = folder / "config.json", folder / "split.json"
    status_path = folder / "status.json"
    config, split = read_json(config_path), read_json(split_path)
    if read_json(status_path).get("status") != "completed":
        raise ValueError(f"Source run is not completed: {dataset}")
    if config["arguments"]["budgets"] != list(BUDGETS) or config["arguments"]["seeds"] != list(SEEDS):
        raise ValueError("Source budget/seed grid differs from the fixed stability protocol")
    data_path = data_root / f"{dataset}.csv"
    train = load_text_only(data_path, config, split)
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train.text)
    input_paths.extend([config_path, split_path, status_path, data_path])
    return {"folder": folder, "train": train, "x": x_train,
            "features": {"shape": list(x_train.shape), "nnz": int(x_train.nnz),
                         "fit_scope": "outer training text only; no test text", "max_features": 20000,
                         "ngram_range": [1, 2], "min_df": 1, "sublinear_tf": True}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repo_root = repo_path(args.repo_root)
    args.source_root = repo_path(args.source_root, root=repo_root) if args.source_root else repo_root / "outputs"
    args.data_root = repo_path(args.data_root, root=repo_root) if args.data_root else repo_root / "data"
    output = repo_path(args.output, root=repo_root) if args.output else repo_root / "outputs/stability_20261020/classifier"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic output: {output}")
    args.protocol = repo_path(args.protocol, root=repo_root)
    protocol = read_json(args.protocol)
    for key, expected in (("C_candidates", list(CANDIDATES)), ("seeds", list(SEEDS)),
                          ("budgets", list(BUDGETS)), ("datasets", list(DATASETS))):
        if key in protocol and protocol[key] != expected:
            raise ValueError(f"Protocol {key} differs from this fixed implementation")
    output.mkdir(parents=True, exist_ok=False)
    try:
        run_diagnostics(args, output, protocol)
    except BaseException as error:
        # Reached only after this invocation successfully created output.
        # Refused existing directories and failures before creation are untouched.
        save_json(output / "status.json", {"status": "failed",
                  "error": f"{type(error).__name__}: {error}",
                  "new_label_queries": 0, "test_evaluations": 0})
        raise


def run_diagnostics(args, output, protocol):
    started = time.perf_counter()
    input_paths = [repo_path(args.protocol), Path(__file__).resolve(),
                   Path(__file__).with_name("run_experiments.py").resolve(),
                   Path(__file__).with_name("replay_class_balanced.py").resolve()]
    save_json(output / "status.json", {"status": "running"})
    save_json(output / "config.json", {"protocol": protocol, "protocol_sha256": sha256(args.protocol),
              "environment": environment_record(), "C_candidates": CANDIDATES, "fallback_C": FALLBACK_C,
              "zero_query_Weak_C": FALLBACK_C, "Weak_C_reason": "prespecified candidate midpoint, not selected using gold",
              "new_label_queries": 0, "test_labels_parsed": False, "test_predictions_generated": False,
              "historical_test_disclosure": "The prior reused-test exploration motivated this training-only diagnostic. This does not restore an untouched evaluation set.",
              "outer_train_text_only_tfidf": True, "gold_cv_is_transductive_within_outer_training_pool": True,
              "selection_tie_tolerance": 1e-12, "selection_fit_warning_policy": "fall back to C1000 if any candidate fit warns or fails"})
    all_anchors, all_selections, feature_info = [], [], {}
    for dataset in DATASETS:
        prepared = prepare_dataset(dataset, args.source_root, args.data_root, input_paths)
        train, x_train, folder = prepared["train"], prepared["x"], prepared["folder"]
        feature_info[dataset] = prepared["features"]
        train_ids = train.id.tolist()
        anchor_gold = None
        for seed in SEEDS:
            ledger_path = folder / f"seed_{seed}" / "query_ledger.jsonl"
            order_path = folder / f"seed_{seed}" / "query_order.json"
            order = read_json(order_path)["ids"]
            validate_saved_query_prefix(order, train_ids, max(BUDGETS), seed)
            input_paths.extend([ledger_path, order_path])
            for budget in BUDGETS:
                paid = read_paid_prefix(ledger_path, budget, train_ids, order)
                selected = select_c_from_paid_gold(x_train, train.clean_text_sha256.to_numpy(), paid, seed=seed)
                selected.update(dataset=dataset, seed=seed, budget=budget)
                all_selections.append(selected)
                save_json(output / "cv" / f"{dataset}_seed_{seed}_budget_{budget}.json", selected)
                print(f"CV {dataset} seed={seed} B={budget}: {selected['status']} C={selected['selected_C']:g}", flush=True)
                if dataset == "sms" and seed == 1 and budget == 150:
                    anchor_gold = {entry["position"]: entry["label"] for entry in paid}
        if dataset == "sms":
            baseline_path = folder / "train_baseline_labels.npz"
            repaired_path = folder / "seed_1" / "budget_150" / "train_repaired_labels.npz"
            repair_path = folder / "seed_1" / "budget_150" / "repair.json"
            baseline, shape = cache_labels(baseline_path, train_ids, with_ids=True)
            repaired, _ = cache_labels(repaired_path, train_ids, shape)
            repair_state = read_json(repair_path)["repair"]["status"]
            input_paths.extend([baseline_path, repaired_path, repair_path])
            for method in ("Weak", "Direct", "Weak+Gold", "Repair+Gold"):
                weak = repaired if method == "Repair+Gold" else baseline
                gold = {} if method == "Weak" else anchor_gold
                for balance in (False, True):
                    for c_value in CANDIDATES:
                        detail = training_diagnostic(x_train, weak, gold, method, c_value, balance)
                        detail.update(dataset="sms", seed=None if method == "Weak" else 1,
                                      budget=0 if method == "Weak" else 150,
                                      repair_status=repair_state if method == "Repair+Gold" else None)
                        all_anchors.append(detail)
            save_json(output / "training_anchors.json", all_anchors)
    save_json(output / "features.json", feature_info)
    save_json(output / "selected_C.json", all_selections)
    pd.DataFrame([{key: row[key] for key in ("dataset", "seed", "budget", "status", "selected_C", "fallback_reason", "paid_count")}
                  for row in all_selections]).to_csv(output / "selected_C.csv", index=False)
    pd.DataFrame([{key: row.get(key) for key in ("dataset", "seed", "budget", "method", "C", "balanced_within_source",
                  "classifier_status", "coefficient_l2_norm", "training_pool_positive_prediction_fraction", "target_positive_fraction",
                  "weighted_target_positive_mass", "classifier_iterations", "repair_status")}
                  for row in all_anchors]).to_csv(output / "training_anchors.csv", index=False)
    save_json(output / "input_sha256.json", {repo_relative(path, root=args.repo_root): sha256(path) for path in input_paths})
    if len(all_anchors) != 24 or len(all_selections) != 24:
        raise RuntimeError("Incomplete stability diagnostic grid")
    save_json(output / "status.json", {"status": "completed", "training_anchor_rows": len(all_anchors),
              "paid_gold_cv_cells": len(all_selections), "new_label_queries": 0, "test_evaluations": 0,
              "seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
