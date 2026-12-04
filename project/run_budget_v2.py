"""Unified, budget-controlled RuleCleaner experiments on the author release.

This is a development experiment, not an exact paper-score reproduction. Each
paid prefix is shared across methods. Direct-only CV never receives repaired
pseudo-labels; holdout metrics are computed only after all requested fits finish.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from project.adapter import apply_rules, build_rules
from project.budget_repair import repair_in_worker
from project.classifier_stability import (
    fit_model, read_paid_prefix, select_c_from_paid_gold, source_targets,
)
from project.prepare_data import AUTHOR_DATASETS
from project.portable_paths import repo_path, repo_relative
from project.run_experiments import (
    QueryOracle, classification_metrics, environment_record, feature_frame,
    fit_weak_labels, load_data, partition_indices, random_order, rule_stats,
    save_json, save_results,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path(__file__).with_name("budget_protocol_v2.json")
IMDB_PROTOCOL_PATH = Path(__file__).with_name("budget_protocol_imdb.json")
METHODS = ("Direct", "Weak+Gold", "Repair+Gold")
SOURCE_FILES = (
    "project/run_budget_v2.py", "project/budget_protocol_v2.json",
    "project/budget_repair.py", "project/adapter.py", "project/repair_worker.py",
    "project/classifier_stability.py", "project/replay_class_balanced.py",
    "project/run_experiments.py", "project/prepare_data.py",
    "project/portable_paths.py",
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol(dataset: str = "sms") -> dict:
    """Reject numeric protocol edits that this entrypoint would silently ignore."""
    path = IMDB_PROTOCOL_PATH if dataset == "imdb" else PROTOCOL_PATH
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if dataset not in protocol["datasets"]:
        raise ValueError(f"Dataset {dataset!r} is absent from the selected protocol")
    required = {
        ("split", "seed"): 20261012, ("split", "test_size"): 0.2,
        ("split", "labels_used_for_splitting"): False,
        ("features", "tfidf_max_features"): 20000,
        ("features", "tfidf_ngrams"): [1, 2], ("features", "tfidf_min_df"): 1,
        ("features", "tfidf_sublinear_tf"): True,
        ("label_model", "seed"): 123, ("label_model", "device"): "cpu",
        ("label_model", "epochs"): 500,
        ("repair", "solver_profile"): "author", ("repair", "solver_seconds"): 600,
        ("repair", "startup_seconds"): 60, ("repair", "repair_seconds"): 600,
        ("downstream", "max_iter"): 1000, ("downstream", "random_state"): 123,
        ("downstream", "C_candidates"): [100, 1000, 10000],
        ("downstream", "fallback_C"): 1000, ("downstream", "zero_query_Weak_C"): 1000,
        ("downstream", "gold_mass_if_both_sources_present"): 0.5,
        ("downstream", "weak_mass_if_both_sources_present"): 0.5,
        ("downstream", "only_source_mass"): 1.0,
        ("downstream", "total_weight"): 1.0,
        ("downstream", "gold_overrides_weak"): True,
        ("downstream", "one_row_per_training_id"): True,
        ("query_policy", "budgets_are_nested"): True,
        ("query_policy", "shared_across_methods"): True,
    }
    for (section, key), expected in required.items():
        if protocol.get(section, {}).get(key) != expected:
            raise ValueError(f"Protocol {section}.{key} is unsupported by this version")
    return protocol


def validate_data_manifest(path: Path, dataset: str) -> dict:
    """An author-release manifest and the actual prepared bytes must agree."""
    manifest_path = path.parent / f"{dataset}_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = AUTHOR_DATASETS[dataset]
    if (manifest.get("preparation_version") != "rulecleaner-author-data-v1"
            or manifest.get("source_csv_sha256") != spec["sha256"]
            or manifest.get("member") != spec["member"]
            or manifest.get("raw_rows") != spec["rows"]
            or manifest.get("csv_sha256") != file_sha256(path)):
        raise ValueError("Input or manifest differs from the prepared author dataset")
    return {"path": repo_relative(manifest_path), "sha256": file_sha256(manifest_path),
            "content": manifest}


def train_predict_balanced(x_train, x_test, weak, gold, method, c_value):
    """Fit one common classifier using only weak labels and the paid prefix."""
    if not np.isfinite(c_value) or c_value <= 0:
        raise ValueError("C must be finite and positive")
    if method == "Weak" and gold:
        raise ValueError("The zero-query Weak reference must receive no gold labels")
    positions, targets, weights, detail = source_targets(weak, gold, method, balance=True)
    if len(positions) != len(set(positions.tolist())):
        raise ValueError("A training sample must not be duplicated across sources")
    started = time.perf_counter()
    classes = np.unique(targets)
    warnings = []
    if len(classes) < 2:
        constant = int(classes[0]) if len(classes) else -1
        predicted = np.full(x_test.shape[0], constant, dtype=int)
        train_predicted = np.full(x_train.shape[0], constant, dtype=int)
        detail.update(classifier_status="one_class_constant" if len(classes) else "no_training_labels_abstain",
                      classifier_iterations=0, coefficient_l2_norm=None, intercept=None)
    else:
        model, warnings = fit_model(x_train[positions], targets, weights, c_value)
        predicted = model.predict(x_test).astype(int)
        train_predicted = model.predict(x_train).astype(int)
        detail.update(classifier_status="fitted_with_warnings" if warnings else "fitted",
                      classifier_iterations=int(model.n_iter_.max()),
                      coefficient_l2_norm=float(np.linalg.norm(model.coef_)),
                      intercept=model.intercept_.tolist())
    paid_recalls = {}
    for label in (0, 1):
        selected = [pos for pos, value in gold.items() if value == label]
        paid_recalls[str(label)] = {"count": len(selected), "training_recall":
                                   float(np.mean(train_predicted[selected] == label)) if selected else None}
    detail.update(C=float(c_value), class_balanced_within_source=True,
                  total_training_weight=float(weights.sum()), convergence_warnings=warnings,
                  train_prediction_positive_rate=float(np.mean(train_predicted == 1)),
                  train_prediction_abstain_rate=float(np.mean(train_predicted == -1)),
                  queried_gold_training_recall=paid_recalls, additional_training_queries=0,
                  classifier_seconds=time.perf_counter() - started)
    return predicted, detail


def write_summary(output: Path, rows: list[dict], cases: list[dict], dataset: str) -> None:
    recall_name = {"sms": "Spam recall", "agnews": "Business recall",
                   "imdb": "Positive review recall"}[dataset]
    lines = ["# Budget experiment results", "",
             "Weak is the zero-query reference. For each seed and budget the other three methods share the queried labels and C.",
             "", f"| Method | Seed | Queries | C | Macro-F1 | {recall_name} | Accuracy | Repair status |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        repair = row.get("repair") or {}
        lines.append(f"| {row['method']} | {row['seed'] if row['seed'] is not None else '—'} | "
                     f"{row['query_count']} | {row.get('C', '—')} | {row['macro_f1']:.4f} | "
                     f"{row['recall_class_1']:.4f} | {row['accuracy']:.4f} | {repair.get('status', '—')} |")
    lines += ["", "Repair+Gold minus Weak+Gold measures the gain from repair under the same annotation budget."]
    for row in rows:
        if row["method"] == "Repair+Gold":
            peer = next(r for r in rows if r["method"] == "Weak+Gold"
                        and r["seed"] == row["seed"] and r["budget"] == row["budget"])
            lines.append(f"- Seed {row['seed']}, budget {row['budget']}: macro-F1 difference "
                         f"{row['macro_f1'] - peer['macro_f1']:+.4f}.")
    lines += ["", "## Rule edits", "",
              "Up to two examples are selected by run order, original rule index and training query order. Test scores play no role in selection."]
    for index, case in enumerate(cases[:2], 1):
        example = case.get("queried_example") or {}
        lines += ["", f"### Case {index}: seed {case['seed']}, budget {case['budget']}, rule {case.get('rule_index', '—')}", "",
                  f"Example ID: `{example.get('id', 'unavailable')}`. Gold: `{example.get('gold_label', 'unavailable')}`. "
                  f"Rule output: `{example.get('before_rule_output', 'unavailable')}` → `{example.get('after_rule_output', 'unavailable')}`.",
                  "", "Labels: -1 = abstain. SMS 0/1 = ordinary/spam. AG News 0/1 = Technology/Business. IMDb 0/1 = negative/positive.",
                  "", "Text of the queried training example:", "", "```text",
                  str(example.get("text", "unavailable")).replace("```", "'''"), "```"]
        for heading, key in (("Rule path before repair", "before_path"), ("Rule path after repair", "after_path")):
            path = case.get(key) or {}
            steps = path.get("steps", [])
            lines += ["", heading + ":", ""]
            for step in steps[:8]:
                predicate = str(step.get("predicate", "unavailable")).replace("`", "'").replace("\n", " ")
                lines.append(f"- `{predicate}`: {'matched' if step.get('matched') else 'did not match'}.")
            if len(steps) > 8:
                lines.append(f"- See the case file for the remaining {len(steps) - 8} conditions.")
            if not steps:
                lines.append("- No conditions recorded. The case file contains the complete rule.")
            lines.append(f"- Output: `{path.get('output', 'unavailable')}`.")
        lines += ["", "[Complete rules and examples](rule_cases.json)."]
    if not cases:
        lines += ["", "No changed rule examples available. See the solver and execution status in repair.json."]
    lines += ["", "## Interpretation", "",
              "A single budget and seed illustrate the workflow. Compare multiple seeds and budgets and retain partial repairs and fallbacks.",
              "", "Direct-only grouped cross-validation on the queried labels selects one C for all three paid methods. Weak uses C=1000.",
              "", "SMS and AG News test scores were inspected during development. These runs evaluate the project workflow rather than reproducing every paper result.", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def run_budget(args, data: pd.DataFrame, protocol: dict) -> list[dict]:
    """Curator boundary: methods receive feature frames and paid labels only."""
    output = args.output
    if "split" in data:
        raise ValueError("V2 author-corpus protocol creates its own grouped split; no supplied split is accepted")
    features = feature_frame(data)
    train_index, test_index, excluded, split_method = partition_indices(
        features, split_seed=protocol["split"]["seed"])
    train = features.iloc[train_index].reset_index(drop=True)
    test = features.iloc[test_index].reset_index(drop=True)
    if max(args.budgets) > len(train):
        raise ValueError("Largest budget exceeds the training pool")
    if set(train.id) & set(test.id) or set(train.text) & set(test.text):
        raise ValueError("Train/test ID or cleaned-text overlap")
    save_json(output / "split.json", {
        "split_seed": protocol["split"]["seed"], "method": split_method,
        "train_ids": train.id.tolist(), "test_ids": test.id.tolist(),
        "train_rows": len(train), "test_rows": len(test),
        "train_unique_texts": train.text.nunique(), "test_unique_texts": test.text.nunique(),
        "stratified_using_labels": False,
        "removed_training_overlap_ids": features.iloc[excluded].id.tolist(),
        "records": data[["id", "raw_text_sha256", "clean_text_sha256"]].assign(
            partition=np.where(data.index.isin(train_index), "train", "test")).to_dict(orient="records"),
    })
    train_label_store = dict(zip(data.iloc[train_index].id, data.iloc[train_index].label))
    test_truth = data.iloc[test_index].label.to_numpy(copy=True)
    del data
    settings = protocol["features"]
    vectorizer = TfidfVectorizer(ngram_range=tuple(settings["tfidf_ngrams"]),
                               min_df=settings["tfidf_min_df"], max_features=settings["tfidf_max_features"],
                               lowercase=False, sublinear_tf=settings["tfidf_sublinear_tf"])
    x_train = vectorizer.fit_transform(train.text)
    x_test = vectorizer.transform(test.text)
    train_groups = np.array([hashlib.sha256(text.encode("utf-8")).hexdigest() for text in train.text])
    save_json(output / "features.json", {"fitted_rows": len(train),
              "vocabulary_size": len(vectorizer.vocabulary_), "fit_on_test": False,
              "paid_cv_features": "Transductive over outer training texts; no test text in fitting"})
    original_matrix = apply_rules(build_rules(args.dataset), train)
    original_weak, original_lm = fit_weak_labels(original_matrix, args.label_model_epochs)
    save_json(output / "baseline.json", {"rule_stats": rule_stats(original_matrix), **original_lm})
    np.savez_compressed(output / "train_baseline_labels.npz", ids=train.id.to_numpy(dtype=str),
                        lf_matrix=original_matrix, weak_labels=original_weak)
    weak_prediction, weak_detail = train_predict_balanced(
        x_train, x_test, original_weak, {}, "Weak", protocol["downstream"]["zero_query_Weak_C"])
    pd.DataFrame({"id": test.id, "prediction": weak_prediction}).to_csv(output / "Weak_test_predictions.csv", index=False)
    save_json(output / "Weak_training.json", weak_detail)
    pending = [{"mode": "budget", "protocol_version": protocol["protocol_version"],
                "dataset": args.dataset, "seed": None, "budget": 0, "method": "Weak",
                "query_count": 0, **weak_detail, "_prediction": weak_prediction}]
    cases = []
    repairs = protocol["repair"]
    parameters = {key: repairs[key] for key in ("lf_acc_thresh", "instance_acc_thresh",
                  "min_non_abstain_thresh", "instance_acc_on_valid", "use_non_abstain")}
    for seed in args.seeds:
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        order = random_order(train, seed)
        order_ids = train.iloc[order[:max(args.budgets)]].id.tolist()
        save_json(seed_dir / "query_order.json", {"policy": "uniform random without replacement", "ids": order_ids})
        ledger = seed_dir / "query_ledger.jsonl"
        oracle = QueryOracle(train_label_store, ledger, seed)
        for budget in args.budgets:
            run_dir = seed_dir / f"budget_{budget}"
            run_dir.mkdir(parents=True, exist_ok=True)
            ids = order_ids[:budget]
            oracle.query(ids, purpose="shared_direct_weak_gold_repair_and_paid_cv", checkpoint=budget)
            if oracle.query_count != budget:
                raise ValueError("Unique query count differs from this budget")
            paid = read_paid_prefix(ledger, budget, train.id.tolist(), expected_order=ids)
            save_json(run_dir / "paid_prefix.json", {"query_count": budget, "entries": paid})
            gold = {row["position"]: row["label"] for row in paid}
            selection = select_c_from_paid_gold(
                x_train, train_groups, paid, seed=seed,
                candidates=protocol["downstream"]["C_candidates"],
                fallback_c=protocol["downstream"]["fallback_C"])
            save_json(run_dir / "C_selection.json", selection)
            selected_c = selection["selected_C"]
            queried = train.iloc[[row["position"] for row in paid]].copy().reset_index(drop=True)
            queried["label"] = [row["label"] for row in paid]
            queried.to_csv(run_dir / "queried_feedback.csv", index=False)
            repaired_rules, diag = repair_in_worker(
                args.dataset, queried, seed=seed, output=run_dir / "repair_execution",
                solver_profile=args.solver_profile, solver_seconds=args.solver_seconds,
                startup_seconds=args.startup_seconds, repair_seconds=args.repair_seconds,
                parameters=parameters)
            repaired_matrix = apply_rules(repaired_rules, train)
            repaired_weak, repaired_lm = fit_weak_labels(repaired_matrix, args.label_model_epochs)
            save_json(run_dir / "repair.json", {"repair": diag,
                "before_rule_stats": rule_stats(original_matrix), "after_rule_stats": rule_stats(repaired_matrix),
                "lf_output_change_rate": float((original_matrix != repaired_matrix).mean()),
                "weak_label_change_rate": float((original_weak != repaired_weak).mean()), **repaired_lm})
            np.savez_compressed(run_dir / "train_repaired_labels.npz", ids=train.id.to_numpy(dtype=str),
                                lf_matrix=repaired_matrix, weak_labels=repaired_weak)
            local_cases = [{**case, "dataset": args.dataset, "seed": seed, "budget": budget}
                           for case in diag.get("modification_examples", [])]
            save_json(run_dir / "rule_cases.json", local_cases)
            cases.extend(local_cases)
            for method in METHODS:
                weak = repaired_weak if method == "Repair+Gold" else original_weak
                prediction, detail = train_predict_balanced(x_train, x_test, weak, gold, method, selected_c)
                prefix = method.replace("+", "_")
                pd.DataFrame({"id": test.id, "prediction": prediction}).to_csv(
                    run_dir / f"{prefix}_test_predictions.csv", index=False)
                save_json(run_dir / f"{prefix}_training.json", {**detail,
                          "paid_ids": ids, "C_selection_status": selection.get("status")})
                pending.append({"mode": "budget", "protocol_version": protocol["protocol_version"],
                    "dataset": args.dataset, "seed": seed, "budget": budget, "method": method,
                    "query_count": oracle.query_count, **detail,
                    "C_selection_status": selection.get("status"),
                    "repair": diag if method == "Repair+Gold" else None, "_prediction": prediction})
            print(f"v2 seed={seed} B={budget}: fitted three methods with C={selected_c}; "
                  f"queries={oracle.query_count}; repair={diag.get('status')}", flush=True)
    # No metric call occurs above this boundary; all predictions already exist.
    save_json(output / "evaluation_boundary.json", {
        "all_requested_fits_completed": True, "requested_budgets": args.budgets,
        "requested_seeds": args.seeds, "fitted_method_count": len(pending),
        "evaluated_after_all_fits": True, "test_labels_used_for_selection_or_tuning": False})
    rows = []
    for item in pending:
        prediction = item.pop("_prediction")
        rows.append({**item, **classification_metrics(test_truth, prediction, args.dataset)})
    save_results(output, rows)
    save_json(output / "rule_cases.json", cases)
    write_summary(output, rows, cases, args.dataset)
    return rows


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", choices=["sms", "agnews", "imdb"], default="sms")
    result.add_argument("--budgets", type=int, nargs="+", default=[50])
    result.add_argument("--seeds", type=int, nargs="+", default=[1])
    result.add_argument("--data", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--solver-profile", choices=["author", "project"], default="author")
    result.add_argument("--solver-seconds", type=float, default=600)
    result.add_argument("--startup-seconds", type=float, default=60)
    result.add_argument("--repair-seconds", type=float, default=600)
    result.add_argument("--label-model-epochs", type=int, default=500)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    args.budgets = sorted(set(args.budgets))
    args.seeds = list(dict.fromkeys(args.seeds))
    if not args.budgets or min(args.budgets) < 2 or not args.seeds or min(args.seeds) < 0:
        raise ValueError("Budgets must be at least 2 and seeds must be nonnegative")
    if args.label_model_epochs < 1 or any(not np.isfinite(getattr(args, key)) or getattr(args, key) <= 0
                                         for key in ("solver_seconds", "startup_seconds", "repair_seconds")):
        raise ValueError("Epochs and time limits must be finite and positive")
    args.data, args.output = repo_path(args.data), repo_path(args.output)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new/empty output directory; previous results and query ledgers are preserved")
    protocol = load_protocol(args.dataset)
    protocol_path = IMDB_PROTOCOL_PATH if args.dataset == "imdb" else PROTOCOL_PATH
    manifest = validate_data_manifest(args.data, args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    save_json(args.output / "status.json", {"status": "running"})
    try:
        logging.basicConfig(level=logging.WARNING)
        import torch
        torch.set_num_threads(2)
        data, info = load_data(args.data)
        if "split" in data:
            raise ValueError("Author-corpus v2 input must not contain a supplied split")
        source_paths = [ROOT / path for path in SOURCE_FILES] + sorted((ROOT / "rulecleaner_src").glob("*.py"))
        if args.dataset == "imdb":
            source_paths.append(IMDB_PROTOCOL_PATH)
        environment = environment_record()
        environment["repository_git_commit"] = environment.pop("upstream_git_commit", "unavailable")
        config = {"protocol_version": protocol["protocol_version"], "mode": "budget",
            "arguments": vars(args), "data": info, "data_manifest": manifest,
            "protocol": protocol, "environment": environment,
            "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): file_sha256(path) for path in source_paths},
            "runtime_overrides": {key: getattr(args, key) for key in (
                "solver_profile", "solver_seconds", "startup_seconds", "repair_seconds", "label_model_epochs")},
            "development_label_queries": 0,
            "development_note": "Exploratory development; earlier SMS/AG test results inspected. No new free validation labels.",
            "started_utc": datetime.now(timezone.utc).isoformat()}
        save_json(args.output / "config.json", config)
        (args.output / "protocol_snapshot.json").write_bytes(protocol_path.read_bytes())
        rows = run_budget(args, data, protocol)
        save_json(args.output / "status.json", {"status": "completed", "result_rows": len(rows),
                  "elapsed_seconds": time.perf_counter() - started,
                  "repair_statuses": [row["repair"].get("status") for row in rows if row.get("repair")]})
        print(f"Saved {len(rows)} results and SUMMARY.md to {args.output}", flush=True)
        return rows
    except BaseException as exc:
        save_json(args.output / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                  "elapsed_seconds": time.perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
