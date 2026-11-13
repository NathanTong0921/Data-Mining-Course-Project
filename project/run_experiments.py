"""Reproduce RuleCleaner's feedback experiment and a budget-controlled extension.

The two modes deliberately answer different questions. ``paper`` uses an oracle
to locate equal numbers of correct and incorrect predictions on the full corpus.
``budget`` samples before revealing labels, fits on training data only, and
evaluates a separately held-out duplicate-group split. No validation labels or
parameter search are used by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from project.portable_paths import repo_path, repo_relative


PROTOCOL_VERSION = "1.0"
LABEL_MODEL_SEED = 123
SPLIT_SEED = 20261012
LOGREG_C = 100.0


def clean_text(text: str) -> str | None:
    """Author's rulecleaner_src/utils.py cleaner, retained verbatim in semantics."""
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9\s\.,!?;:'\"]", " ", text)
    if len(text.lower().strip().split(" ")) <= 2:
        return None
    return text.lower()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return repo_relative(value)
    return value


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(jsonable(value), ensure_ascii=False,
                                    indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_data(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path, dtype={"id": str, "text": str})
    required = {"id", "text", "label"}
    if not required.issubset(raw.columns):
        raise ValueError(f"CSV must contain {sorted(required)}")
    if raw[list(required)].isna().any().any():
        raise ValueError("Missing id, text or label in input CSV")
    if raw.id.duplicated().any():
        raise ValueError("Input IDs must be unique; repeated text is allowed")
    labels = pd.to_numeric(raw.label, errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("This reproduction supports binary labels 0/1 only")
    raw["label"] = labels.astype(int)
    before = len(raw)
    raw["raw_text_sha256"] = raw.text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    raw["text"] = raw.text.map(clean_text)
    columns = ["id", "text", "label", "raw_text_sha256"]
    if "split" in raw:
        if raw.split.isna().any() or not raw.split.isin(["train", "test"]).all():
            raise ValueError("Optional split column must contain only train/test")
        columns.append("split")
    raw = raw.loc[raw.text.notna(), columns].reset_index(drop=True)
    raw["clean_text_sha256"] = raw.text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    if len(raw) < 10:
        raise ValueError("Too few records remain after the author's text cleaning")
    raw["cid"] = np.arange(len(raw), dtype=int)
    return raw, {
        "source_rows": before, "cleaned_rows": len(raw),
        "dropped_short_or_empty_rows": before - len(raw),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cleaned_id_text_sha256": hashlib.sha256(raw[["id", "text"]].to_json(
            orient="records", force_ascii=False).encode("utf-8")).hexdigest(),
        "unique_cleaned_texts": raw.text.nunique(),
        "cleaner": "author utils.clean_text; ascii, punctuation filter, lowercase, short-text removal",
    }


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Only these fields are allowed into feature/selection/rule interfaces."""
    return frame[["id", "cid", "text"]].copy().reset_index(drop=True)


def grouped_split(features: pd.DataFrame, split_seed: int = SPLIT_SEED):
    """Labels are not accepted here: cleaned duplicate texts stay together."""
    if "label" in features or "expected_label" in features:
        raise ValueError("Pass a feature-only frame to grouped_split")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                random_state=split_seed)
    train, test = next(splitter.split(features, groups=features.text))
    return np.asarray(train), np.asarray(test)


def partition_indices(features: pd.DataFrame, supplied_split=None, split_seed: int = SPLIT_SEED):
    """Honor official partitions; drop train copies of cleaned test texts."""
    if supplied_split is None:
        train, test = grouped_split(features, split_seed)
        return train, test, np.array([], dtype=int), "GroupShuffleSplit by cleaned text, test_size=.2"
    if "label" in features or "expected_label" in features:
        raise ValueError("Pass a feature-only frame to partition_indices")
    supplied_split = np.asarray(supplied_split)
    if len(supplied_split) != len(features) or not np.isin(supplied_split, ["train", "test"]).all():
        raise ValueError("Invalid supplied train/test split")
    test = np.flatnonzero(supplied_split == "test")
    candidates = np.flatnonzero(supplied_split == "train")
    if not len(test) or not len(candidates):
        raise ValueError("Supplied split requires nonempty train and test partitions")
    test_text = set(features.iloc[test].text)
    overlap = features.iloc[candidates].text.isin(test_text).to_numpy()
    return candidates[~overlap], test, candidates[overlap], "Supplied train/test; remove training texts duplicated in test"


class QueryOracle:
    """Training-label oracle with one charge per unique sample ID.

    The runner never passes its private label map into methods. This is logical
    isolation within one process, not a security sandbox. The append-only ledger
    is flushed at the first reveal, before a label is returned to its consumer.
    """

    def __init__(self, labels: dict[str, int], ledger: Path, seed: int):
        self._labels = {str(k): int(v) for k, v in labels.items()}
        self._seen: dict[str, int] = {}
        self._ledger = ledger
        self._seed = seed
        ledger.parent.mkdir(parents=True, exist_ok=True)
        if ledger.exists() and ledger.stat().st_size:
            raise FileExistsError(f"Refusing to overwrite query ledger: {ledger}")
        ledger.touch(exist_ok=True)

    @property
    def query_count(self):
        return len(self._seen)

    def query(self, ids, *, purpose: str, checkpoint: int) -> dict[str, int]:
        ids = [str(i) for i in ids]
        unknown = set(ids) - self._labels.keys()
        if unknown:
            raise ValueError(f"Requested IDs outside training oracle: {sorted(unknown)[:3]}")
        result = {}
        with self._ledger.open("a", encoding="utf-8") as handle:
            for sample_id in ids:
                if sample_id not in self._seen:
                    value = self._labels[sample_id]
                    entry = {
                        "id": sample_id, "label": value,
                        "first_query_utc": datetime.now(timezone.utc).isoformat(),
                        "purpose": purpose, "checkpoint": checkpoint,
                        "seed": self._seed, "cumulative_unique_queries": len(self._seen) + 1,
                    }
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    handle.flush()
                    self._seen[sample_id] = value
                result[sample_id] = self._seen[sample_id]
        return result


def random_order(features: pd.DataFrame, seed: int) -> np.ndarray:
    if "label" in features or "expected_label" in features:
        raise ValueError("Selection must receive features only")
    return np.random.default_rng(seed).permutation(len(features))


def fit_weak_labels(matrix: np.ndarray, n_epochs: int = 500):
    """Fit only the matrix explicitly supplied (training matrix in budget mode)."""
    from snorkel.labeling.model import LabelModel

    start = time.perf_counter()
    matrix = np.asarray(matrix, dtype=int)
    covered = np.any(matrix != -1, axis=1)
    prediction = np.full(len(matrix), -1, dtype=int)
    if not covered.any():
        return prediction, {"label_model_status": "no_covered_rows",
                            "label_model_seconds": time.perf_counter() - start}
    model = LabelModel(cardinality=2, verbose=False, device="cpu")
    model.fit(L_train=matrix, n_epochs=n_epochs, seed=LABEL_MODEL_SEED,
              log_freq=max(n_epochs, 1))
    # The checked-in author utils.py also uses probability argmax after filtering.
    probabilities = model.predict_proba(L=matrix)
    prediction[covered] = np.argmax(probabilities[covered], axis=1)
    return prediction, {"label_model_status": "fitted",
                        "label_model_seconds": time.perf_counter() - start}


def rule_stats(matrix: np.ndarray) -> dict:
    covered = np.any(matrix != -1, axis=1)
    conflicts = np.any(matrix == 0, axis=1) & np.any(matrix == 1, axis=1)
    return {
        "n_rows": len(matrix), "n_rules": matrix.shape[1],
        "coverage": float(covered.mean()),
        "conflict_rate": float(conflicts.mean()),
        "conflict_rate_on_covered": float(conflicts[covered].mean()) if covered.any() else None,
        "mean_firing_rules": float((matrix != -1).sum(axis=1).mean()),
    }


def training_targets(weak: np.ndarray, gold_by_position: dict[int, int], method: str):
    """Gold replaces its pseudo-label; unsupported rows remain excluded.

    Weights sum to one. Mixed methods assign total mass .5 to gold and .5 to
    weak examples (when both exist). Fixed C therefore has consistent meaning
    as the number of weak/gold examples changes.
    """
    if method not in {"Weak", "Direct", "Weak+Gold", "Repair+Gold"}:
        raise ValueError(f"Unknown method {method}")
    weak = np.asarray(weak, dtype=int)
    gold_positions = np.asarray(sorted(gold_by_position), dtype=int)
    if len(gold_positions) and ((gold_positions < 0).any() or
                                (gold_positions >= len(weak)).any()):
        raise ValueError("Gold positions outside training matrix")
    gold_labels = np.asarray([gold_by_position[p] for p in gold_positions], dtype=int)
    weak_mask = weak != -1
    if method != "Weak":
        weak_mask[gold_positions] = False
    weak_positions = np.flatnonzero(weak_mask)
    if method == "Weak":
        gold_positions, gold_labels = np.array([], dtype=int), np.array([], dtype=int)
    elif method == "Direct":
        weak_positions = np.array([], dtype=int)
    positions = np.concatenate([gold_positions, weak_positions])
    targets = np.concatenate([gold_labels, weak[weak_positions]])
    n_gold, n_weak = len(gold_positions), len(weak_positions)
    if n_gold and n_weak:
        weights = np.concatenate([np.full(n_gold, 0.5 / n_gold),
                                  np.full(n_weak, 0.5 / n_weak)])
    else:
        weights = np.full(len(positions), 1.0 / len(positions)) if len(positions) else np.array([])
    return positions, targets, weights, {"n_gold": n_gold, "n_weak": n_weak,
                                         "weight_gold": float(weights[:n_gold].sum()),
                                         "weight_weak": float(weights[n_gold:].sum())}


def train_predict(x_train, x_test, weak, gold, method):
    positions, targets, weights, detail = training_targets(weak, gold, method)
    start = time.perf_counter()
    classes = np.unique(targets)
    if not len(classes):
        prediction = np.full(x_test.shape[0], -1, dtype=int)
        detail["classifier_status"] = "no_training_labels_abstain"
    elif len(classes) == 1:
        prediction = np.full(x_test.shape[0], classes[0], dtype=int)
        detail["classifier_status"] = "one_class_constant"
    else:
        model = LogisticRegression(C=LOGREG_C, solver="liblinear", max_iter=1000,
                                   random_state=LABEL_MODEL_SEED, class_weight=None)
        model.fit(x_train[positions], targets, sample_weight=weights)
        prediction = model.predict(x_test).astype(int)
        detail["classifier_status"] = "fitted"
        detail["classifier_iterations"] = int(model.n_iter_.max())
    detail["classifier_seconds"] = time.perf_counter() - start
    return prediction, detail


def classification_metrics(truth, prediction, dataset):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    result = {
        "macro_f1": float(f1_score(truth, prediction, labels=[0, 1],
                                   average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(truth, prediction)),
        "recall_class_0": float(recall_score(truth, prediction, labels=[0],
                                             average="macro", zero_division=0)),
        "recall_class_1": float(recall_score(truth, prediction, labels=[1],
                                             average="macro", zero_division=0)),
    }
    if dataset == "sms":
        result["spam_recall"] = result["recall_class_1"]
    return result


def global_label_metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    covered = prediction != -1
    correct = covered & (truth == prediction)
    return {"global_accuracy": float(correct.mean()),
            "accuracy_on_covered": float(correct[covered].mean()) if covered.any() else None,
            "coverage": float(covered.mean()), "n_covered": int(covered.sum())}


def repair_arguments(args):
    return {"time_limit": args.time_limit, "lf_acc_thresh": args.lf_acc_thresh,
            "instance_acc_thresh": args.instance_acc_thresh,
            "min_non_abstain_thresh": args.min_non_abstain_thresh,
            "instance_acc_on_valid": args.instance_acc_on_valid,
            "use_non_abstain": args.use_non_abstain}


def save_results(output: Path, rows: list[dict]):
    save_json(output / "results.json", rows)
    pd.json_normalize(jsonable(rows)).to_csv(output / "results.csv", index=False)


def run_paper(args, data: pd.DataFrame):
    """Author-like oracle feedback, NOT an annotation-budget experiment."""
    from project.adapter import apply_rules, build_rules, repair_rules

    output = args.output
    features = feature_frame(data)
    original_rules = build_rules(args.dataset)
    before_matrix = apply_rules(original_rules, features)
    before, label_detail = fit_weak_labels(before_matrix, args.label_model_epochs)
    truth = data.label.to_numpy()
    correct = np.flatnonzero((before != -1) & (before == truth))
    incorrect = np.flatnonzero((before != -1) & (before != truth))
    baseline = {**global_label_metrics(truth, before),
                "rule_stats": rule_stats(before_matrix), **label_detail}
    save_json(output / "baseline.json", baseline)
    save_json(output / "oracle_protocol.json", {
        "warning": "Full-corpus truth is used to find correct/wrong predictions; feedback size is NOT query cost.",
        "labels_examined_for_selection": int((before != -1).sum()),
        "full_corpus_labels_used_for_evaluation": len(data),
        "evaluation_is_transductive_and_includes_feedback": True,
        "n_correct_candidates": len(correct), "n_wrong_candidates": len(incorrect),
    })
    np.savez_compressed(output / "baseline_labels.npz", ids=features.id.to_numpy(dtype=str),
                        lf_matrix=before_matrix, weak_labels=before)
    rows = []
    for seed in args.seeds:
        for budget in args.budgets:
            run_dir = output / f"seed_{seed}" / f"feedback_{budget}"
            run_dir.mkdir(parents=True, exist_ok=True)
            n_wrong = budget // 2
            n_correct = budget - n_wrong
            if n_wrong > len(incorrect) or n_correct > len(correct):
                raise ValueError("Not enough correct/wrong predictions for the paper's 50/50 feedback sampling")
            # pandas.sample with identical random_state mirrors the author code.
            chosen_correct = pd.Series(correct).sample(n_correct, random_state=seed).to_numpy()
            chosen_wrong = pd.Series(incorrect).sample(n_wrong, random_state=seed).to_numpy()
            chosen = np.concatenate([chosen_correct, chosen_wrong])
            queried = data.iloc[chosen].copy().reset_index(drop=True)
            queried.to_csv(run_dir / "oracle_feedback.csv", index=False)
            repaired, diag = repair_rules(build_rules(args.dataset), queried,
                                          seed=seed, **repair_arguments(args))
            after_matrix = apply_rules(repaired, features)
            after, after_lm = fit_weak_labels(after_matrix, args.label_model_epochs)
            preservation = global_label_metrics(truth[chosen_correct], after[chosen_correct])
            fixed = global_label_metrics(truth[chosen_wrong], after[chosen_wrong])
            row = {"mode": "paper", "dataset": args.dataset, "seed": seed,
                   "feedback_size": budget, "fair_query_budget": False,
                   "before": baseline, "after": {**global_label_metrics(truth, after),
                                                     "rule_stats": rule_stats(after_matrix), **after_lm},
                   "confirm_preservation_all_selected": preservation["global_accuracy"],
                   "confirm_preservation_on_still_covered": preservation["accuracy_on_covered"],
                   "complaint_fix_all_selected": fixed["global_accuracy"],
                   "complaint_fix_on_still_covered": fixed["accuracy_on_covered"],
                   "lf_output_change_rate": float((before_matrix != after_matrix).mean()),
                   "weak_label_change_rate": float((before != after).mean()),
                   "repair": diag}
            save_json(run_dir / "diagnostics.json", row)
            np.savez_compressed(run_dir / "repaired_labels.npz", lf_matrix=after_matrix,
                                weak_labels=after)
            rows.append(row)
            save_results(output, rows)
            print(f"paper seed={seed} feedback={budget}: global accuracy "
                  f"{baseline['global_accuracy']:.4f} -> {row['after']['global_accuracy']:.4f}", flush=True)
    return rows


def run_budget(args, data: pd.DataFrame):
    from project.adapter import apply_rules, build_rules, repair_rules

    output = args.output
    features = feature_frame(data)
    train_index, test_index, excluded, split_method = partition_indices(
        features, data["split"].to_numpy() if "split" in data else None, args.split_seed)
    train = features.iloc[train_index].reset_index(drop=True)
    test = features.iloc[test_index].reset_index(drop=True)
    if max(args.budgets) > len(train):
        raise ValueError("Largest query budget exceeds the training pool")
    save_json(output / "split.json", {
        "split_seed": args.split_seed, "method": split_method,
        "train_ids": train.id.tolist(), "test_ids": test.id.tolist(),
        "train_rows": len(train), "test_rows": len(test),
        "train_unique_texts": train.text.nunique(), "test_unique_texts": test.text.nunique(),
        "stratified_using_labels": False,
        "removed_training_overlap_ids": features.iloc[excluded].id.tolist(),
        "records": data[["id", "raw_text_sha256", "clean_text_sha256"]].assign(
            partition=np.where(data.index.isin(train_index), "train",
                               np.where(data.index.isin(test_index), "test", "removed_training_overlap"))).to_dict(orient="records"),
    })
    # Curator sets up separate label stores; models receive neither this full
    # frame nor test labels. Only QueryOracle returns training labels.
    train_label_store = dict(zip(data.iloc[train_index].id,
                                 data.iloc[train_index].label))
    test_truth = data.iloc[test_index].label.to_numpy()
    del data
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000,
                                 lowercase=False, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train.text)
    x_test = vectorizer.transform(test.text)
    save_json(output / "features.json", {"fitted_rows": len(train),
                                         "vocabulary_size": len(vectorizer.vocabulary_),
                                         "fit_on_test": False})
    original_matrix = apply_rules(build_rules(args.dataset), train)
    original_weak, original_lm = fit_weak_labels(original_matrix, args.label_model_epochs)
    save_json(output / "baseline.json", {"rule_stats": rule_stats(original_matrix), **original_lm})
    np.savez_compressed(output / "train_baseline_labels.npz", ids=train.id.to_numpy(dtype=str),
                        lf_matrix=original_matrix, weak_labels=original_weak)
    # A single frozen zero-query weak baseline, represented at B=0 (not charged
    # the later methods' budgets). This horizontal reference is shared by seeds.
    weak_prediction, weak_detail = train_predict(x_train, x_test, original_weak, {}, "Weak")
    pending = [{"mode": "budget", "dataset": args.dataset, "seed": None,
                "budget": 0, "method": "Weak", "query_count": 0,
                **weak_detail, "_prediction": weak_prediction}]
    for seed in args.seeds:
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        order = random_order(train, seed)
        save_json(seed_dir / "query_order.json", {"policy": "uniform random without replacement",
                                                   "ids": train.iloc[order[:max(args.budgets)]].id.tolist()})
        oracle = QueryOracle(train_label_store, seed_dir / "query_ledger.jsonl", seed)
        for budget in args.budgets:
            run_dir = seed_dir / f"budget_{budget}"
            run_dir.mkdir(parents=True, exist_ok=True)
            selected_positions = order[:budget]
            selected = train.iloc[selected_positions].copy().reset_index(drop=True)
            revealed = oracle.query(selected.id.tolist(), purpose="shared_direct_weak_gold_and_rule_repair",
                                     checkpoint=budget)
            selected["label"] = selected.id.map(revealed).astype(int)
            gold = {int(position): revealed[str(train.iloc[position].id)]
                    for position in selected_positions}
            assert oracle.query_count == budget
            # Every checkpoint starts from fresh, original rules. Earlier
            # labels are reused at no extra cost; earlier repaired trees are not.
            repaired_rules, diag = repair_rules(build_rules(args.dataset), selected,
                                                seed=seed, **repair_arguments(args))
            repaired_matrix = apply_rules(repaired_rules, train)
            repaired_weak, repaired_lm = fit_weak_labels(repaired_matrix, args.label_model_epochs)
            save_json(run_dir / "repair.json", {"repair": diag,
                       "before_rule_stats": rule_stats(original_matrix),
                       "after_rule_stats": rule_stats(repaired_matrix),
                       "lf_output_change_rate": float((original_matrix != repaired_matrix).mean()),
                       "weak_label_change_rate": float((original_weak != repaired_weak).mean()),
                       **repaired_lm})
            np.savez_compressed(run_dir / "train_repaired_labels.npz", lf_matrix=repaired_matrix,
                                weak_labels=repaired_weak)
            for method in ["Direct", "Weak+Gold", "Repair+Gold"]:
                weak = repaired_weak if method == "Repair+Gold" else original_weak
                prediction, detail = train_predict(x_train, x_test, weak, gold, method)
                pending.append({"mode": "budget", "dataset": args.dataset,
                                "seed": seed, "budget": budget, "method": method,
                                "query_count": oracle.query_count, **detail,
                                "repair": diag if method == "Repair+Gold" else None,
                                "_prediction": prediction})
            print(f"budget seed={seed} B={budget}: trained Direct, Weak+Gold, Repair+Gold; "
                  f"unique queries={oracle.query_count}", flush=True)
            # Save predictions, but do not inspect test scores while methods are
            # being fitted. The evaluator is used only after all runs finish.
            for item in pending[-3:]:
                pd.DataFrame({"id": test.id, "prediction": item["_prediction"]}).to_csv(
                    run_dir / (item["method"].replace("+", "_") + "_test_predictions.csv"), index=False)
    rows = []
    for item in pending:
        prediction = item.pop("_prediction")
        rows.append({**item, **classification_metrics(test_truth, prediction, args.dataset)})
    save_results(output, rows)
    pd.DataFrame({"id": test.id, "prediction": weak_prediction}).to_csv(
        output / "Weak_test_predictions.csv", index=False)
    return rows


def environment_record():
    result = {"python": sys.version, "platform": platform.platform()}
    root = Path(__file__).resolve().parents[1]
    result["project_source_sha256"] = {
        str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [root / "project" / "adapter.py", root / "project" / "run_experiments.py",
                     root / "project" / "protocol.json"] if path.exists()
    }
    for name in ["numpy", "pandas", "scikit-learn", "snorkel", "torch", "pulp", "nltk"]:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    try:
        result["upstream_git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        result["upstream_git_commit"] = "unavailable"
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", choices=["sms", "agnews", "imdb"], default="sms")
    result.add_argument("--mode", choices=["paper", "budget"], required=True)
    result.add_argument("--budgets", type=int, nargs="+", default=[20, 50])
    result.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    result.add_argument("--data", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--time-limit", type=int, default=120)
    result.add_argument("--label-model-epochs", type=int, default=500)
    result.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    result.add_argument("--lf-acc-thresh", type=float, default=0.7)
    result.add_argument("--instance-acc-thresh", type=float, default=0.8)
    result.add_argument("--min-non-abstain-thresh", type=float, default=0.8)
    result.add_argument("--use-non-abstain", action="store_true", default=False)
    result.add_argument("--instance-acc-on-valid", action="store_true", default=False)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    args.budgets = sorted(set(args.budgets))
    args.seeds = list(dict.fromkeys(args.seeds))
    if not args.budgets or min(args.budgets) < 2:
        raise ValueError("Budgets must be at least 2")
    if args.time_limit < 1 or args.label_model_epochs < 1:
        raise ValueError("time-limit and label-model-epochs must be positive")
    for name in ["lf_acc_thresh", "instance_acc_thresh", "min_non_abstain_thresh"]:
        if not 0 <= getattr(args, name) <= 1:
            raise ValueError(f"{name} must be in [0,1]")
    args.data = repo_path(args.data)
    args.output = repo_path(args.output)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new/empty output directory to preserve prior runs and query ledgers")
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    try:
        import torch
        torch.set_num_threads(2)
    except ImportError:
        pass
    data, info = load_data(args.data)
    if args.mode == "paper" and "split" in data:
        info["paper_rows_excluded_official_test"] = int((data["split"] != "train").sum())
        data = data.loc[data["split"] == "train"].reset_index(drop=True)
        info["paper_scope"] = "official train partition only"
        info["paper_evaluation_rows"] = len(data)
    config = {"protocol_version": PROTOCOL_VERSION, "arguments": vars(args),
              "data": info, "environment": environment_record(),
              "label_model": {"seed": LABEL_MODEL_SEED, "epochs": args.label_model_epochs,
                               "tie_break": "argmax -> class 0", "all_abstain": "excluded"},
              "downstream": {"tfidf_max_features": 20000, "tfidf_ngrams": [1, 2],
                             "tfidf_min_df": 1, "tfidf_sublinear_tf": True,
                             "logreg_C": LOGREG_C, "solver": "liblinear", "max_iter": 1000,
                             "weights": "sum=1; mixed methods gold=.5 weak=.5 if both present"},
              "development_label_queries": 0,
              "development_note": "Defaults fixed before this run; synthetic tests only. External label access must be disclosed separately.",
              "initial_rule_provenance": "author example_tree_rules.py Witan-derived SMS/AG News rules; pre-existing asset cost excluded",
              "reproduction_scope": "paper mode follows author protocol on supplied CSV; not an exact published-score reproduction unless the data snapshot and all settings match",
              "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(args.output / "config.json", config)
    start = time.perf_counter()
    try:
        rows = run_paper(args, data) if args.mode == "paper" else run_budget(args, data)
    except Exception as error:
        save_json(args.output / "status.json", {"status": "failed", "error": repr(error),
                                                "elapsed_seconds": time.perf_counter() - start})
        raise
    save_json(args.output / "status.json", {"status": "completed", "result_rows": len(rows),
                                            "elapsed_seconds": time.perf_counter() - start})
    print(f"Saved {len(rows)} result rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
