"""Score four completed Snorkel exports and compare with the matched LR predictions."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
from collections import Counter
import math
from pathlib import Path
import statistics

import numpy as np

from project import summarize_representation as rep
from project import summarize_split_check as split_check
from project.encode_minilm import list_hash
from project.summarize_budget_v2 import require, save_json
from project.summarize_repair_sensitivity import read_json, sha256, write_csv


SPLITS = (split_check.OLD_SEED, split_check.NEW_SEED)
RATES = ("macro_f1", "global_accuracy", "coverage", "accuracy_on_covered", "recall_class_1")
LR_RATES = ("macro_f1", "global_accuracy", "recall_class_1")
TRANSITIONS = ("newly_covered_correct", "newly_covered_wrong", "old_wrong_to_correct",
               "old_correct_to_wrong", "lost_coverage_correct", "lost_coverage_wrong")


def binary_metrics(truth, pred):
    """Measure full-holdout quality and label coverage as separate quantities."""
    require(len(truth) > 0 and pred.shape == truth.shape and np.isin(truth, (0, 1)).all()
            and np.isin(pred, (-1, 0, 1)).all(), "Unexpected labels or empty holdout")
    counts = rep.scores(truth, pred)
    n_covered = int(np.count_nonzero(pred != -1))
    n_correct = int(np.count_nonzero(pred == truth))
    return {"test_rows": len(truth), "covered": n_covered, "abstained": len(truth) - n_covered,
            "correct": n_correct, "coverage": n_covered / len(truth),
            "global_accuracy": n_correct / len(truth),
            "accuracy_on_covered": n_correct / n_covered if n_covered else None,
            "recall_class_1": counts["recall_class_1"], "macro_f1": counts["macro_f1"]}


def transitions(truth, before, after):
    was_covered, now_covered = before != -1, after != -1
    was_correct, now_correct = before == truth, after == truth
    added, retained, lost = ~was_covered & now_covered, was_covered & now_covered, was_covered & ~now_covered
    masks = (added & now_correct, added & ~now_correct, retained & ~was_correct & now_correct,
             retained & was_correct & ~now_correct, lost & was_correct, lost & ~was_correct)
    result = {name: int(mask.sum()) for name, mask in zip(TRANSITIONS, masks, strict=True)}
    gained = result["newly_covered_correct"] + result["old_wrong_to_correct"]
    damaged = result["lost_coverage_correct"] + result["old_correct_to_wrong"]
    require(gained - damaged == int(now_correct.sum() - was_correct.sum()), "Transition identity failed")
    return result


def covered_agreement(snorkel, lr):
    covered = snorkel != -1
    numerator = int(np.sum(covered & (snorkel == lr)))
    denominator = int(np.sum(covered))
    return numerator, numerator / denominator if denominator else None


def sign(value):
    return int(value > rep.TOL) - int(value < -rep.TOL)


def direction(a, b):
    if a == b:
        return "both_tied" if a == 0 else "same_nonzero"
    return "one_tied" if a == 0 or b == 0 else "opposite"


def add_contrast(row, prefix, before, after, fields):
    for field in fields:
        a, b = before[field], after[field]
        row[f"{prefix}_original_{field}"] = a
        row[f"{prefix}_repaired_{field}"] = b
        row[f"{prefix}_delta_{field}"] = None if a is None or b is None else b - a


def verify_exports(roots):
    """Establish all 52 predictions and their train-replay boundaries before opening truth."""
    exports = {}
    expected_cells = {(None, 0)} | {(s, b) for s in rep.SEEDS for b in rep.BUDGETS}
    for root in roots:
        cfg = read_json(root / "config.json")
        status = read_json(root / "status.json")
        require(cfg["protocol_version"] == "2026-11-04-snorkel-holdout-v1"
                and cfg["test_used_for_fitting"] is False
                and status["status"] == "completed" and status["model_rows"] == 13
                and cfg["new_label_queries"] == cfg["rule_refits"] == 0, "Incomplete or modified protocol")
        key = cfg["split_seed"], cfg["dataset"]
        require(key not in exports, "Duplicate dataset/split export")
        source, data = repo_path(cfg["source_path"]), repo_path(cfg["data_path"])
        split = read_json(source / "split.json")
        source_cfg = read_json(source / "config.json")
        require(split["split_seed"] == key[0] and source_cfg["arguments"]["dataset"] == key[1]
                and source_cfg["protocol"]["label_model"] == cfg["label_model"]
                and list_hash(split["train_ids"]) == cfg["train_id_sha256"]
                and list_hash(split["test_ids"]) == cfg["test_id_sha256"],
                "Prediction source differs from export")
        for path, digest in cfg["input_sha256"].items():
            require(sha256(path) == digest, f"Upstream input changed since prediction: {path}")
        cells = {}
        for row in read_json(root / "predictions_manifest.json"):
            s, b = cell = row["seed"], row["budget"]
            require(cell in expected_cells and cell not in cells and (row["split_seed"], row["dataset"]) == key
                    and row["query_count"] == b and row["train_lf_parity"] is True
                    and row["train_label_parity"] is True, "Invalid export identity or training parity")
            if s is None:
                paid, method, path = [], "original", Path("original_test_predictions.csv")
            else:
                folder = Path(f"seed_{s}/budget_{b}")
                paid = read_json(source / folder / "paid_prefix.json")["entries"]
                require(row["repair_status"] == read_json(source / folder / "repair.json")["repair"]["status"],
                        "Different repair status from the matching training cell")
                method, path = "repaired", folder / "repaired_test_predictions.csv"
            require((row["train_rows"], row["test_rows"]) == (len(split["train_ids"]), len(split["test_ids"]))
                    and row["method"] == method and row["paid_ids_sha256"] == list_hash([e["id"] for e in paid])
                    and len(paid) == b and artifact_path(row["prediction_file"], root) == root / path
                    and row["prediction_sha256"] == sha256(root / path), "Export path, checksum or paid IDs differ")
            cells[cell] = row
        require(set(cells) == expected_cells, "Incomplete export grid")
        exports[key] = {"root": root, "source": source, "data": data, "cells": cells, "split": split}
    require(set(exports) == {(s, d) for s in SPLITS for d in rep.DATASETS}, "Expected all four completed exports")
    return exports


def validate_lr_sources(exports, original_lr, new_lr):
    old_cfg = read_json(original_lr / "config.json")
    data = {d: exports[SPLITS[0], d]["data"] for d in rep.DATASETS}
    old_sources = {d: exports[SPLITS[0], d]["source"] for d in rep.DATASETS}
    new_sources = {d: exports[SPLITS[1], d]["source"] for d in rep.DATASETS}
    for d in rep.DATASETS:
        require(old_sources[d] == repo_path(old_cfg["source_paths"][d])
                and data[d] == repo_path(old_cfg["data_paths"][d]) == exports[SPLITS[1], d]["data"],
                "LR and Snorkel corpora or reference runs differ")
    old = rep.validate(original_lr)
    new, _, _ = split_check.validate_new(new_sources, new_lr, old_sources, data, old_cfg["protocol"]["encoder"])
    # This existing verifier checks new paid IDs, C, source weights, prediction order, file hashes
    # where available and recomputed model scores. rep.validate already verifies the first split.
    for d in rep.DATASETS:
        split_check.score_partition(new, new_sources[d], new_lr, SPLITS[1], d, data[d])
    return {SPLITS[0]: old, SPLITS[1]: new}


def score_run(export, lr_rows, rep_path):
    cells = export["cells"]
    base = cells[None, 0]
    d, split_seed = base["dataset"], base["split_seed"]
    ids = export["split"]["test_ids"]
    truth = rep.heldout_labels(export["data"], ids)
    original = rep.predictions(artifact_path(base["prediction_file"], export["root"]), ids)
    base_score = binary_metrics(truth, original)
    identity = {"split_seed": split_seed, "dataset": d}
    scored = [{**identity, "seed": None, "budget": 0, "method": "original",
               "repair_status": None, **base_score}]
    paired = []
    for seed in rep.SEEDS:
        for budget in rep.BUDGETS:
            entry = cells[seed, budget]
            repaired = rep.predictions(artifact_path(entry["prediction_file"], export["root"]), ids)
            after = binary_metrics(truth, repaired)
            key = {**identity, "seed": seed, "budget": budget}
            scored.append({**key, "method": "repaired", "repair_status": entry["repair_status"], **after})
            row = {**key, "paid_ids_sha256": entry["paid_ids_sha256"], "repair_status": entry["repair_status"],
                   **transitions(truth, original, repaired)}
            add_contrast(row, "snorkel", base_score, after, RATES)
            for representation in rep.REPRESENTATIONS:
                lr_scores = []
                for method, stage, label_model in (("Weak+Gold", "original", original),
                                                   ("Repair+Gold", "repaired", repaired),
                                                   ("Direct", "direct", None)):
                    record = lr_rows[(d, representation, seed, budget, method)]
                    root = rep_path / d / representation
                    if representation == "tfidf" and split_seed == SPLITS[1]:
                        root = export["source"]
                    path = root / f"seed_{seed}/budget_{budget}/{method.replace('+', '_')}_test_predictions.csv"
                    predictions = rep.predictions(path, ids)
                    lr = rep.scores(truth, predictions)
                    require(all(math.isclose(record[k], v, abs_tol=rep.TOL, rel_tol=0) for k, v in lr.items()),
                            "LR predictions no longer reproduce registered scores")
                    lr["global_accuracy"] = lr["accuracy"]
                    if method == "Direct":
                        for metric in LR_RATES:
                            row[f"{representation}_direct_{metric}"] = lr[metric]
                            row[f"snorkel_repaired_minus_{representation}_direct_{metric}"] = after[metric] - lr[metric]
                        continue
                    lr_scores.append(lr)
                    num, frac = covered_agreement(label_model, predictions)
                    row[f"{representation}_{stage}_agree_covered_n"] = num
                    row[f"{representation}_{stage}_agree_covered_rate"] = frac
                add_contrast(row, representation, *lr_scores, LR_RATES)
                for metric in ("macro_f1", "global_accuracy"):
                    signs = [sign(row[f"{prefix}_delta_{metric}"]) for prefix in ("snorkel", representation)]
                    row[f"{representation}_{metric}_direction"] = direction(*signs)
            paired.append(row)
    return scored, paired


def summarize_groups(paired):
    summary = []
    for seed in SPLITS:
        for d in rep.DATASETS:
            for b in rep.BUDGETS:
                group = [r for r in paired if (r["split_seed"], r["dataset"], r["budget"]) == (seed, d, b)]
                require(len(group) == len(rep.SEEDS) and {r["seed"] for r in group} == set(rep.SEEDS),
                        "Incomplete per-seed pairs")
                row = {"split_seed": seed, "dataset": d, "budget": b, "query_seeds": len(group)}
                for field in group[0]:
                    if field not in TRANSITIONS and not field.startswith(("snorkel_", "tfidf_", "minilm_")):
                        continue
                    if field.endswith("_direction"):
                        counts = Counter(r[field] for r in group)
                        for name in ("same_nonzero", "opposite", "one_tied", "both_tied"):
                            row[f"{field}_{name}"] = counts[name]
                        continue
                    values = [r[field] for r in group]
                    defined = all(v is not None for v in values)
                    row[field + "_mean"] = statistics.mean(values) if defined else None
                    if "_delta_" in field or field.startswith("snorkel_repaired_minus_"):
                        row[field + "_sd"] = statistics.stdev(values) if defined else None
                        if field.startswith("snorkel_repaired_minus_"):
                            signs = Counter(sign(value) for value in values)
                            for s, name in ((1, "positive"), (-1, "negative"), (0, "tied")):
                                row[field + "_" + name] = signs[s]
                for representation in rep.REPRESENTATIONS:
                    for metric in ("global_accuracy", "macro_f1"):
                        signs = [sign(row[f"{p}_delta_{metric}_mean"]) for p in ("snorkel", representation)]
                        row[f"{representation}_{metric}_mean_direction"] = direction(*signs)
                summary.append(row)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs=4, required=True, help="Four completed inference directories")
    parser.add_argument("--original-lr", type=Path, default=Path("outputs/representation_20261104"))
    parser.add_argument("--new-lr", type=Path, default=Path("outputs/split_representation_20261104"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    original_lr, new_lr, output = [repo_path(p) for p in (args.original_lr, args.new_lr, args.output)]
    if output.exists():
        raise FileExistsError(f"Choose a new destination: {output}")
    roots = [repo_path(p) for p in args.runs]
    exports = verify_exports(roots)
    require(all(not output.is_relative_to(p) for p in [*roots, original_lr, new_lr,
                *(e["source"] for e in exports.values())]), "Report cannot be inside an immutable run")
    indexed = validate_lr_sources(exports, original_lr, new_lr)
    scores, pairs = [], []
    for s, lr_run in zip(SPLITS, (original_lr, new_lr), strict=True):
        for d in rep.DATASETS:
            local, paired = score_run(exports[s, d], indexed[s], lr_run)
            scores.extend(local)
            pairs.extend(paired)
    summary = summarize_groups(pairs)
    require((len(scores), len(pairs), len(summary)) == (52, 48, 16), "Incomplete score tables")
    output.mkdir(parents=True)
    for name, rows in (("snorkel_scores", scores), ("paired_changes", pairs), ("summary_by_budget", summary)):
        write_csv(output / (name + ".csv"), rows)
    save_json(output / "verification.json", {"snorkel_prediction_sets": len(scores),
              "paired_training_cells": len(pairs), "lr_paired_contrasts": 2 * len(pairs),
              "scored_lr_wg_rg_predictions": 4 * len(pairs), "scored_direct_predictions": 2 * len(pairs),
              "budget_summary_rows": len(summary),
              "new_queries": 0, "sign_zero_tolerance": rep.TOL,
              "holdout_files": {f"{s}/{d}": {
                  "source_split_sha256": sha256(e["source"] / "split.json"),
                  "data_sha256": sha256(e["data"]), "test_ids_sha256": list_hash(e["split"]["test_ids"]),
                  "manifest_sha256": sha256(e["root"] / "predictions_manifest.json")}
                  for (s, d), e in exports.items()},
              "lr_results_sha256": {str(s): sha256(p / "results.json") for s, p in
                                    zip(SPLITS, (original_lr, new_lr), strict=True)}})
    print(f"Verified and scored 52 label-model predictions and 96 paired LR contrasts in {output}")


if __name__ == "__main__":
    main()
