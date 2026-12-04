"""Two-policy selection pilot with frozen v2 downstream behavior.

The selector never receives labels or test features. Acquisition records precede
oracle reveals, each policy has its own shared ledger, and evaluation follows
all requested fits. The existing v2 runner and protocol remain unchanged.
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
from project.classifier_stability import read_paid_prefix, select_c_from_paid_gold
from project.query_selection import FrozenRuleSelector
from project.portable_paths import repo_path
from project.run_budget_v2 import (
    SOURCE_FILES as BASE_SOURCE_FILES, PROTOCOL_PATH as BASE_PROTOCOL_PATH,
    load_protocol as load_base_protocol, file_sha256, train_predict_balanced,
    validate_data_manifest,
)
from project.run_experiments import (
    QueryOracle, classification_metrics, environment_record, feature_frame,
    fit_weak_labels, load_data, partition_indices, random_order, rule_stats,
    save_json, save_results,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path(__file__).with_name("selection_protocol_v3.json")
POLICIES = ("random", "disagreement_diversity")
METHODS = ("Direct", "Weak+Gold", "Repair+Gold")
SOURCE_FILES = (*BASE_SOURCE_FILES, "project/run_selection_v3.py",
                "project/query_selection.py", "project/selection_protocol_v3.json")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_protocol():
    selection = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    base = load_base_protocol()
    if (selection["base_protocol_sha256"] != file_sha256(BASE_PROTOCOL_PATH)
            or selection["base_protocol_version"] != base["protocol_version"]):
        raise ValueError("Frozen v2 protocol checksum/version differs")
    if selection["implemented_policies"] != list(POLICIES):
        raise ValueError("Unsupported selection policies in protocol")
    for key, expected in {"cold_start": 20, "batch_size": 10,
                          "uncovered_fraction": .2, "candidate_limit": 2000,
                          "label_adaptive": False}.items():
        if selection["selection"].get(key) != expected:
            raise ValueError(f"Unsupported selection protocol setting: {key}")
    return selection, base


def normalize_request(args):
    args.budgets = sorted(set(args.budgets))
    args.seeds = list(dict.fromkeys(args.seeds))
    args.policies = list(dict.fromkeys(args.policies))
    if not args.budgets or min(args.budgets) < 20:
        raise ValueError("Selection budgets must be at least the shared cold start of 20")
    if not args.seeds or min(args.seeds) < 0:
        raise ValueError("At least one nonnegative seed is required")
    if not args.policies or any(policy not in POLICIES for policy in args.policies):
        raise ValueError("Only random and disagreement_diversity are implemented")


def configure_compute(args, base):
    # No runtime overrides: these are the frozen v2 defaults for both policies.
    for name in ("solver_profile", "solver_seconds", "startup_seconds", "repair_seconds"):
        setattr(args, name, base["repair"][name])
    args.label_model_epochs = base["label_model"]["epochs"]


def commit_acquisition(seed_dir, oracle, choice, paid_ids, train_ids, *, policy,
                       seed, checkpoint, batch_index, requested_size):
    """Persist a label-free decision before its first oracle reveal."""
    selected_ids = list(choice["selected_ids"])
    positions = [int(pos) for pos in choice["selected_positions"]]
    if (len(selected_ids) != len(positions) or len(set(selected_ids)) != len(selected_ids)
            or set(selected_ids) & set(paid_ids)
            or any(pos < 0 or pos >= len(train_ids) for pos in positions)
            or [train_ids[pos] for pos in positions] != selected_ids):
        raise ValueError("Selector returned duplicate, already-paid or invalid IDs/positions")
    record = {**choice["record"], "policy": policy, "seed": seed,
              "batch_index": batch_index, "checkpoint": checkpoint,
              "paid_ids_before": list(paid_ids), "paid_count_before": len(paid_ids),
              "requested_size": requested_size, "selected_ids": selected_ids,
              "selected_positions": positions, "selected_count": len(selected_ids),
              "selection_completed_utc": utc_now(), "saved_before_query": True,
              "status": "selected" if len(selected_ids) == requested_size else "budget_unreachable"}
    path = seed_dir / "acquisition" / f"batch_{batch_index:03d}.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite acquisition record: {path}")
    save_json(path, record)
    if len(selected_ids) != requested_size:
        raise ValueError("Selector could not fill the requested batch; decision saved, no extra labels queried")
    if oracle.query_count != len(paid_ids):
        raise ValueError("Oracle ledger and paid prefix differ before acquisition")
    oracle.query(selected_ids, purpose="shared_direct_weak_gold_repair_and_paid_cv", checkpoint=checkpoint)
    if oracle.query_count != len(paid_ids) + len(selected_ids):
        raise ValueError("Acquisition did not charge exactly one per newly selected ID")
    save_json(seed_dir / "acquisition" / f"receipt_{batch_index:03d}.json", {
        "batch_index": batch_index, "selection_record_sha256": file_sha256(path),
        "query_completed_utc": utc_now(), "cumulative_unique_queries": oracle.query_count,
        "selected_ids": selected_ids})
    return list(paid_ids) + selected_ids


def write_summary(output, rows, dataset, policies):
    recall = "Spam recall" if dataset == "sms" else "Business recall"
    weak = next(row for row in rows if row["method"] == "Weak")
    lines = ["# Budget comparison of two query strategies", "",
             "This pilot compares random sampling and disagreement plus diversity using the original, frozen rules.",
             "Both policies start with the same 20 random IDs. The three paid methods share the query ledger and C within each policy.",
             "Weak is fitted once. Its zero-query reference is repeated in each policy table.", ""]
    for policy in policies:
        lines += [f"## {policy}", "",
                  f"| Method | Seed | Budget | Queries | C | Macro-F1 | {recall} | Repair status |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for row in [weak] + [r for r in rows if r.get("policy") == policy]:
            repair = row.get("repair") or {}
            lines.append(f"| {row['method']} | {row['seed'] if row['seed'] is not None else '—'} | "
                         f"{row['budget']} | {row['query_count']} | {row['C']} | {row['macro_f1']:.4f} | "
                         f"{row['recall_class_1']:.4f} | {repair.get('status', '—')} |")
        lines.append("")
    if set(POLICIES) <= set(policies):
        lines += ["## Matched policy comparison", "",
                  "Each entry is macro-F1 under disagreement plus diversity minus macro-F1 under random sampling. The runs start from identical labels at budget 20.", "",
                  "| Method | Seed | Budget | Macro-F1 difference |", "|---|---:|---:|---:|"]
        lookup = {(r.get("policy"), r["seed"], r["budget"], r["method"]): r for r in rows}
        for row in rows:
            if row.get("policy") == "disagreement_diversity":
                peer = lookup[("random", row["seed"], row["budget"], row["method"])]
                lines.append(f"| {row['method']} | {row['seed']} | {row['budget']} | {row['macro_f1'] - peer['macro_f1']:+.4f} |")
    lines += ["", "This development pilot uses a previously inspected test set. A small run with one seed checks the workflow.",
              "Test metrics are computed after fitting all requested policies, seeds and budgets. Partial repairs and fallbacks are retained.",
              "Grouped cross-validation on the current queried labels selects the Direct C, which all three methods share.",
              "Disagreement plus diversity selects with text, original rule votes and previously selected IDs. It has no access to gold labels.",
              "", "[Query and evaluation records](evaluation_boundary.json) · [Rule examples](rule_cases.json)", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def run_selection(args, data: pd.DataFrame, selection_protocol: dict, base_protocol: dict) -> list[dict]:
    """Curator boundary: methods receive feature frames and paid labels only."""
    normalize_request(args)
    configure_compute(args, base_protocol)
    protocol = base_protocol
    output = args.output
    if "split" in data:
        raise ValueError("V3 author-corpus protocol creates its own grouped split; no supplied split is accepted")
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
    pending = [{"mode": "selection_budget", "protocol_version": selection_protocol["protocol_version"],
                "dataset": args.dataset, "policy": None, "seed": None, "budget": 0, "method": "Weak",
                "query_count": 0, **weak_detail, "_prediction": weak_prediction}]
    cases = []
    repairs = protocol["repair"]
    parameters = {key: repairs[key] for key in ("lf_acc_thresh", "instance_acc_thresh",
                  "min_non_abstain_thresh", "instance_acc_on_valid", "use_non_abstain")}
    for policy in args.policies:
        for seed in args.seeds:
            seed_dir = output / f"policy_{policy}" / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            order = random_order(train, seed)
            selector = FrozenRuleSelector(train.id.tolist(), x_train, original_matrix,
                                          seed=seed, policy=policy, random_order=order)
            ledger = seed_dir / "query_ledger.jsonl"
            oracle = QueryOracle(train_label_store, ledger, seed)
            ids, batch_index = [], 0
            for budget in args.budgets:
                run_dir = seed_dir / f"budget_{budget}"
                run_dir.mkdir(parents=True, exist_ok=True)
                while len(ids) < budget:
                    if not ids:
                        selected_positions = order[:selection_protocol["selection"]["cold_start"]].tolist()
                        choice = {"selected_positions": selected_positions,
                                  "selected_ids": train.iloc[selected_positions].id.tolist(),
                                  "record": {"phase": "shared_random_cold_start", "paid_ids_before": [],
                                             "random_seed": seed, "shared_across_policies": True}}
                        requested_size = selection_protocol["selection"]["cold_start"]
                    else:
                        requested_size = min(selection_protocol["selection"]["batch_size"], budget - len(ids))
                        choice = selector.select(ids.copy(), requested_size, batch_index=batch_index)
                    ids = commit_acquisition(seed_dir, oracle, choice, ids, train.id.tolist(),
                                             policy=policy, seed=seed, checkpoint=budget,
                                             batch_index=batch_index, requested_size=requested_size)
                    batch_index += 1
                    save_json(seed_dir / "query_order.json", {"policy": policy, "ids": ids,
                              "batch_count": batch_index, "complete": len(ids) == max(args.budgets)})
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
                local_cases = [{**case, "dataset": args.dataset, "policy": policy, "seed": seed, "budget": budget}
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
                    pending.append({"mode": "selection_budget", "protocol_version": selection_protocol["protocol_version"],
                        "dataset": args.dataset, "policy": policy, "seed": seed, "budget": budget, "method": method,
                        "query_count": oracle.query_count, **detail,
                        "C_selection_status": selection.get("status"),
                        "repair": diag if method == "Repair+Gold" else None, "_prediction": prediction})
                print(f"v3 policy={policy} seed={seed} B={budget}: fitted three methods with C={selected_c}; "
                      f"queries={oracle.query_count}; repair={diag.get('status')}", flush=True)
    # No metric call occurs above this boundary; all predictions already exist.
    save_json(output / "evaluation_boundary.json", {
        "all_requested_fits_completed": True, "requested_policies": args.policies,
        "requested_budgets": args.budgets,
        "requested_seeds": args.seeds, "fitted_method_count": len(pending),
        "evaluated_after_all_fits": True, "test_labels_used_for_selection_or_tuning": False})
    rows = []
    for item in pending:
        prediction = item.pop("_prediction")
        rows.append({**item, **classification_metrics(test_truth, prediction, args.dataset)})
    save_results(output, rows)
    save_json(output / "rule_cases.json", cases)
    write_summary(output, rows, args.dataset, args.policies)
    return rows

def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", choices=["sms", "agnews"], default="sms")
    result.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    result.add_argument("--budgets", type=int, nargs="+", default=[20, 50])
    result.add_argument("--seeds", type=int, nargs="+", default=[1])
    result.add_argument("--data", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    normalize_request(args)
    args.data, args.output = repo_path(args.data), repo_path(args.output)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new/empty output directory; prior artifacts and ledgers are preserved")
    selection, base = load_protocol()
    configure_compute(args, base)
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
            raise ValueError("Author-corpus selection protocol rejects a supplied split")
        source_paths = [ROOT / path for path in SOURCE_FILES] + sorted((ROOT / "rulecleaner_src").glob("*.py"))
        environment = environment_record()
        environment["repository_git_commit"] = environment.pop("upstream_git_commit", "unavailable")
        config = {"protocol_version": selection["protocol_version"], "mode": "selection_budget",
                  "arguments": vars(args), "data": info, "data_manifest": manifest,
                  "protocol": selection, "base_protocol": base, "environment": environment,
                  "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): file_sha256(path) for path in source_paths},
                  "compute_settings": {key: getattr(args, key) for key in
                      ("solver_profile", "solver_seconds", "startup_seconds", "repair_seconds", "label_model_epochs")},
                  "development_label_queries": 0,
                  "development_note": "Exploratory development; prior SMS/AG holdout results inspected. No free validation labels.",
                  "started_utc": utc_now()}
        save_json(args.output / "config.json", config)
        (args.output / "protocol_snapshot.json").write_bytes(PROTOCOL_PATH.read_bytes())
        (args.output / "base_protocol_snapshot.json").write_bytes(BASE_PROTOCOL_PATH.read_bytes())
        rows = run_selection(args, data, selection, base)
        save_json(args.output / "status.json", {"status": "completed", "result_rows": len(rows),
                  "elapsed_seconds": time.perf_counter() - started,
                  "repair_statuses": [row["repair"]["status"] for row in rows if row.get("repair")]})
        print(f"Saved {len(rows)} selection results and SUMMARY.md to {args.output}", flush=True)
        return rows
    except BaseException as exc:
        save_json(args.output / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                  "elapsed_seconds": time.perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
