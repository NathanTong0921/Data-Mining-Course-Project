"""Replay four historical tree timeouts without new oracle/test-label access.

Re-solve each historical MILP once and freeze its target. The historical full
target was not saved: matching objectives/column summaries do NOT establish
elementwise identity with that old solution. The paired trace comparison uses
one identical newly frozen target and identical copied rule objects.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path
import pickle
import sys
import time

import numpy as np
import pandas as pd

from project.adapter import (_clear_feedback, _matrix_requirement_summary, _solve,
                             apply_rules, build_rules)
from project.repair_worker import atomic_json, atomic_pickle, supervise, tree_fingerprint
from project.run_experiments import clean_text, fit_weak_labels, rule_stats


CASES = [("sms", "budget", 1), ("sms", "budget", 3),
         ("agnews", "budget", 2), ("agnews", "paper", 1)]


def read_json(path):
    return json.loads(repo_path(path).read_text(encoding="utf-8"))


def sha_file(path):
    return hashlib.sha256(repo_path(path).read_bytes()).hexdigest()


def load_features_only(path, expected_sha):
    """Never parse the source CSV's gold label column, including test labels."""
    path = repo_path(path)
    if sha_file(path) != expected_sha:
        raise ValueError(f"Source CSV SHA mismatch: {path}")
    raw = pd.read_csv(path, dtype={"id": str, "text": str},
                      usecols=lambda column: column in {"id", "text", "split"})
    if raw[["id", "text"]].isna().any().any() or raw.id.duplicated().any():
        raise ValueError("Missing features or duplicate source IDs")
    raw["text"] = raw.text.map(clean_text)
    raw = raw.loc[raw.text.notna()].reset_index(drop=True)
    raw["cid"] = np.arange(len(raw), dtype=int)
    return raw


def recover_case(root, dataset, mode, seed):
    source = root / "outputs" / f"{dataset}_{mode}"
    config = read_json(source / "config.json")
    features = load_features_only(root / "data" / f"{dataset}.csv",
                                  config["data"]["source_sha256"])
    if mode == "budget":
        split = read_json(source / "split.json")
        pool = features.set_index("id", drop=False).loc[split["train_ids"]].reset_index(drop=True)
        ledger = [json.loads(line) for line in (source / f"seed_{seed}" /
                   "query_ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(ledger) < 150:
            raise ValueError("Historical ledger has fewer than 150 revealed labels")
        prefix = ledger[:150]
        ids = [str(row["id"]) for row in prefix]
        if len(set(ids)) != 150 or any(row["cumulative_unique_queries"] != i + 1
                                      for i, row in enumerate(prefix)):
            raise ValueError("Historical ledger is not a unique cumulative prefix")
        if ids != read_json(source / f"seed_{seed}" / "query_order.json")["ids"][:150]:
            raise ValueError("Ledger order differs from historical query order")
        queried = pool.set_index("id", drop=False).loc[ids, ["id", "cid", "text"]].reset_index(drop=True)
        queried["label"] = [int(row["label"]) for row in prefix]
        old_path = source / f"seed_{seed}" / "budget_150" / "repair.json"
        label_origin = source / f"seed_{seed}" / "query_ledger.jsonl"
    else:
        pool = features.loc[features["split"] == "train"].reset_index(drop=True)
        label_origin = source / f"seed_{seed}" / "feedback_150" / "oracle_feedback.csv"
        queried = pd.read_csv(label_origin, dtype={"id": str, "text": str},
                              usecols=["id", "cid", "text", "label"])
        if len(queried) != 150 or queried.id.duplicated().any():
            raise ValueError("Unexpected historical oracle feedback IDs")
        check = pool.set_index("id", drop=False).loc[queried.id]
        if check.text.tolist() != queried.text.tolist() or check.cid.tolist() != queried.cid.tolist():
            raise ValueError("Paper feedback texts/cids differ from current verified data")
        old_path = source / f"seed_{seed}" / "feedback_150" / "diagnostics.json"
    if not queried.label.isin([0, 1]).all():
        raise ValueError("Historical labels must be binary")
    return pool[["id", "cid", "text"]].copy(), queried[["id", "cid", "text", "label"]].copy(), \
        read_json(old_path)["repair"], config, {
            "config": (source / "config.json").relative_to(root).as_posix(),
            "config_sha256": sha_file(source / "config.json"),
            "labels": label_origin.relative_to(root).as_posix(), "labels_sha256": sha_file(label_origin),
            "old_diagnostic": old_path.relative_to(root).as_posix(), "old_diagnostic_sha256": sha_file(old_path)}


def run_case(root, output, dataset, mode, seed, repair_protocol):
    case = f"{dataset}_{mode}_seed_{seed}_b150"
    destination = output / case
    destination.mkdir()
    pool, queried, old, config, sources = recover_case(root, dataset, mode, seed)
    if old.get("status") != "fallback_original" or "RepairDeadlineExceeded" not in old.get("error", ""):
        raise ValueError(f"Expected historical timeout: {case}")
    rules = build_rules(dataset)
    originals, repaired = deepcopy(rules), deepcopy(rules)
    for rule in originals + repaired:
        _clear_feedback(rule)
    before = apply_rules(originals, queried)
    parameters = old["parameters"]
    if repair_protocol["cbc_seconds"] != old["solver"]["time_limit_seconds"]:
        raise ValueError("Protocol would change the historical CBC time limit")
    target, solver = _solve(before, queried.label, time_limit=repair_protocol["cbc_seconds"],
                             seed=seed, parameters=parameters)
    if target is None:
        atomic_json(destination / "solver.json", solver)
        raise RuntimeError(f"Replayed MILP has no validated target: {case}")
    requirements = _matrix_requirement_summary(target, queried.label, parameters)
    same_objective = bool(np.isclose(solver["objective_flips"], old["solver"]["objective_flips"]))
    same_summary = requirements == old["query_requirements_solver_target"]
    np.save(destination / "frozen_target.npy", target, allow_pickle=False)
    np.save(destination / "before_query_outputs.npy", before, allow_pickle=False)
    queried.to_csv(destination / "queried_feedback.csv", index=False)
    atomic_pickle(destination / "initial_rules.pkl", repaired)
    atomic_json(destination / "initial_tree_fingerprint.json", tree_fingerprint(repaired))
    payload_path = destination / "payload.pkl"
    atomic_pickle(payload_path, {"rules": repaired, "queried": queried,
                                "target": target, "before": before, "seed": seed})
    manifest = {"case": case, "dataset": dataset, "mode": mode, "seed": seed, "query_count": 150,
                "pool_rows": len(pool), "source_csv_sha256": config["data"]["source_sha256"],
                "sources": sources, "initial_rules_sha256": sha_file(destination / "initial_rules.pkl"),
                "frozen_target_sha256": sha_file(destination / "frozen_target.npy"),
                "payload_sha256": sha_file(payload_path), "parameters": parameters, "solver": solver,
                "historical_objective": old["solver"]["objective_flips"],
                "historical_objective_matches": same_objective,
                "historical_target_summary_matches": same_summary,
                "historical_full_target_identity_verified": False,
                "target_identity_note": "Historical full target was not saved; only objective and summary can be compared.",
                "query_requirements_solver_target": requirements,
                "test_labels_parsed": False, "new_label_queries": 0,
                "historical_trace_seconds": old["repair_seconds"]}
    atomic_json(destination / "manifest.json", manifest)
    # An input/solver discrepancy is evidence requiring inspection, not a reason
    # to silently continue and call the runtime comparison controlled.
    if not same_objective or not same_summary:
        raise RuntimeError(f"Historical MILP summary mismatch: inspect {destination / 'manifest.json'}")
    runs = []
    paired = repair_protocol["paired_trace_case"]
    variants = [False, True] if (dataset, mode, seed) == (paired["dataset"], paired["mode"], paired["seed"]) else [False]
    for traced in variants:
        run_dir = destination / ("trace" if traced else "no_trace")
        run_dir.mkdir()
        command = [sys.executable, "-X", "utf8", "-m", "project.repair_worker",
                   "--payload", repo_relative(payload_path, root=root), "--output", repo_relative(run_dir, root=root)]
        if traced:
            command.append("--trace")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        print(f"START {case} {'trace' if traced else 'no_trace'}", flush=True)
        watch = supervise(command, run_dir, cwd=root, env=env,
                          startup_timeout=repair_protocol["worker_startup_seconds"],
                          repair_timeout=repair_protocol["paired_trace_seconds"] if traced else repair_protocol["tree_watchdog_seconds"])
        row = {"case": case, "trace": traced, "watchdog": watch}
        if watch["status"] == "completed":
            detail = read_json(run_dir / "result.json")
            with (run_dir / "rules.pkl").open("rb") as handle:
                new_rules = pickle.load(handle)
            matrix = apply_rules(new_rules, pool)
            weak, lm = fit_weak_labels(matrix, n_epochs=500)
            np.savez_compressed(run_dir / "pool_labels.npz", ids=pool.id.to_numpy(dtype=str),
                                lf_matrix=matrix, weak_labels=weak)
            detail.update(pool_rule_stats=rule_stats(matrix), **lm,
                          lf_matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
                          weak_labels_sha256=hashlib.sha256(weak.tobytes()).hexdigest(),
                          label_model_seed=123, label_model_epochs=500,
                          query_requirements_after=_matrix_requirement_summary(
                              apply_rules(new_rules, queried), queried.label, parameters))
            atomic_json(run_dir / "diagnostics.json", detail)
            row["result"] = detail
        runs.append(row)
        print(f"END {case} trace={traced}: {watch['status']}", flush=True)
    comparison = None
    if len(runs) == 2 and all("result" in row for row in runs):
        left, right = (row["result"] for row in runs)
        comparison = {"tree_fingerprint_equal": left["tree_sha256"] == right["tree_sha256"],
                      "query_outputs_equal": left["query_outputs_sha256"] == right["query_outputs_sha256"],
                      "pool_lf_matrix_equal": left["lf_matrix_sha256"] == right["lf_matrix_sha256"],
                      "pool_weak_labels_equal": left["weak_labels_sha256"] == right["weak_labels_sha256"],
                      "trace_over_no_trace_tree_time_ratio": right["tree_seconds"] / left["tree_seconds"],
                      "timing_repetitions": 1,
                      "timing_note": "One sequential pair, descriptive timing only; not a repeated performance benchmark."}
        atomic_json(destination / "trace_comparison.json", comparison)
    return {"case": case, "manifest": manifest, "runs": runs, "trace_comparison": comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("outputs/stability_20261020/repairs"))
    args = parser.parse_args()
    root = repo_path(args.repo_root)
    output = repo_path(args.output, root=root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing results: {output}")
    protocol_path = root / "project" / "stability_protocol_20261020.json"
    protocol = read_json(protocol_path)
    repair_protocol = protocol["repair_diagnostics"]
    cases = [(case["dataset"], case["mode"], case["seed"]) for case in repair_protocol["cases"]]
    if cases != CASES or any(case["budget"] != 150 for case in repair_protocol["cases"]):
        raise ValueError("This diagnostic runner is restricted to the four declared historical timeout cases")
    output.mkdir(parents=True, exist_ok=True)
    # Preserve the exact preregistered bytes as well as their digest.
    (output / "protocol_snapshot.json").write_bytes(protocol_path.read_bytes())
    atomic_json(output / "source_snapshot.json", {
        "protocol_sha256": sha_file(protocol_path), "python": sys.version,
        "files": {path.relative_to(root).as_posix(): sha_file(path) for path in [
            root / "project" / "stability_repairs.py", root / "project" / "repair_worker.py",
            root / "project" / "adapter.py", root / "project" / "run_experiments.py",
            root / "rulecleaner_src" / "LFRepair.py", root / "rulecleaner_src" / "lf_solver.py",
            root / "rulecleaner_src" / "TreeRules.py", root / "rulecleaner_src" / "example_tree_rules.py"]}})
    started = time.perf_counter()
    rows = []
    try:
        for case in cases:
            rows.append(run_case(root, output, *case, repair_protocol))
            atomic_json(output / "results.json", rows)
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "error": repr(error),
                                              "completed_cases": len(rows)})
        raise
    failed = sum(run["watchdog"]["status"] != "completed" for row in rows for run in row["runs"])
    atomic_json(output / "status.json", {"status": "completed" if not failed else "completed_with_failures",
                                          "cases": len(rows), "tree_runs": 5, "failed_tree_runs": failed,
                                          "new_label_queries": 0, "test_metrics_computed": False,
                                          "elapsed_seconds": time.perf_counter() - started})
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
