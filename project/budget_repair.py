"""Repair original rules with only paid feedback in a supervised tree worker.

CBC and tree repair are separate stages. The complete validated MILP target is
frozen before the worker starts; a partial tree result is retained and reported.
Invalid solver/worker results fall back to the untouched original rules.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd

from project.adapter import (_UPSTREAM_LOCK, _clear_feedback, _matrix_requirement_summary,
                             _solve, apply_rules, build_rules, tree_node_count)
from project.repair_worker import atomic_json, atomic_pickle, supervise, tree_fingerprint
from project.portable_paths import repo_path, repo_relative


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARAMETERS = dict(lf_acc_thresh=.7, instance_acc_thresh=.8,
                          min_non_abstain_thresh=.8,
                          instance_acc_on_valid=False, use_non_abstain=False)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validated_inputs(queried, parameters, limits, solver_profile):
    if set(queried.columns) != {"id", "cid", "text", "label"}:
        raise ValueError("Pass only paid id, cid, text and label columns to repair")
    if queried.empty or queried.isna().any().any():
        raise ValueError("Paid feedback must be nonempty with no missing values")
    if queried.id.duplicated().any() or queried.cid.duplicated().any():
        raise ValueError("Paid feedback IDs and runtime cids must be unique")
    if not queried.label.isin([0, 1]).all():
        raise ValueError("Paid feedback labels must be binary")
    if not queried.text.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Paid feedback text must be nonempty strings")
    if solver_profile not in {"author", "project"}:
        raise ValueError("Unknown CBC solver profile")
    if any(not math.isfinite(float(value)) or value <= 0 for value in limits):
        raise ValueError("Solver, startup and repair limits must be finite and positive")
    settings = dict(DEFAULT_PARAMETERS)
    if parameters is not None:
        if set(parameters) - set(settings):
            raise ValueError("Unknown repair parameter")
        settings.update(parameters)
    for key in ("lf_acc_thresh", "instance_acc_thresh", "min_non_abstain_thresh"):
        value = float(settings[key])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Repair thresholds must be in [0,1]")
        settings[key] = value
    for key in ("instance_acc_on_valid", "use_non_abstain"):
        if not isinstance(settings[key], bool):
            raise ValueError("Repair constraint flags must be booleans")
    frame = queried[["id", "cid", "text", "label"]].copy(deep=True).reset_index(drop=True)
    frame["id"] = frame.id.astype(str)
    if frame.id.duplicated().any():
        raise ValueError("Paid IDs must remain unique after string conversion")
    frame["label"] = frame.label.astype(int)
    return frame, settings


def decision_path(rule, row):
    """Read a rule path without mutating its feedback or predicate history."""
    steps, seen = [], set()
    node = rule.root
    while node is not None and hasattr(node, "pred"):
        if id(node) in seen:
            raise ValueError("Cycle in rule decision path")
        seen.add(id(node))
        matched = bool(node.pred.evaluate(row))
        steps.append({"predicate": str(node.pred), "matched": matched,
                      "branch": "right" if matched else "left"})
        node = node.right if matched else node.left
    if node is None or not hasattr(node, "label"):
        raise ValueError("Rule decision path did not end in a label")
    return {"steps": steps, "output": int(node.label)}


def _examples(originals, repaired, frame, before, after):
    """First changed rule indices, then first changed paid row; no test input."""
    examples = []
    for index, (old, new) in enumerate(zip(originals, repaired)):
        if tree_fingerprint([old])["sha256"] == tree_fingerprint([new])["sha256"]:
            continue
        changed = np.flatnonzero(before[:, index] != after[:, index])
        if not len(changed):
            continue
        position = int(changed[0])
        row = frame.iloc[position]
        examples.append({"rule_index": index, "before": str(old), "after": str(new),
                         "actual_nodes_before": tree_node_count(old),
                         "actual_nodes_after": tree_node_count(new),
                         "query_rows_changed": int(len(changed)),
                         "before_path": decision_path(old, row),
                         "after_path": decision_path(new, row),
                         "queried_example": {"id": str(row.id), "text": row.text,
                             "gold_label": int(row.label),
                             "before_rule_output": int(before[position, index]),
                             "after_rule_output": int(after[position, index])},
                         "selection": "First changed rule and first changed paid row in recorded order"})
        if len(examples) == 2:
            break
    return examples


def repair_in_worker(dataset, queried, *, seed, output: Path, solver_profile="author",
                     solver_seconds=600, startup_seconds=60, repair_seconds=600,
                     parameters=None):
    """Return repaired (or fallback original) rules and complete diagnostics.

No full training frame, unqueried gold labels, or test examples are accepted.
Every call starts from the original rule set, including cumulative budgets.
"""
    frame, settings = _validated_inputs(queried, parameters,
                                       (solver_seconds, startup_seconds, repair_seconds), solver_profile)
    originals = build_rules(dataset)
    for rule in originals:
        _clear_feedback(rule)
    output = repo_path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite repair artifacts: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    before = apply_rules(originals, frame)
    nodes = [tree_node_count(rule) for rule in originals]
    info = {"status": "started", "dataset": dataset, "seed": int(seed),
            "query_count": len(frame), "queried_ids": frame.id.tolist(),
            "rule_count": len(originals), "parameters": settings,
            "solver_profile": solver_profile, "solver_seconds": float(solver_seconds),
            "worker_startup_seconds": float(startup_seconds),
            "repair_time_limit_seconds": float(repair_seconds),
            "repair_strategy": "upstream_information_gain_gini",
            "execution": "Separate untraced tree process; independently validated CBC target",
            "nodes_before": nodes, "nodes_before_total": sum(nodes),
            "nodes_after": nodes.copy(), "nodes_after_total": sum(nodes),
            "target_match_rate": None, "target_mismatch_count": None,
            "requested_flip_realization_rate": None, "actual_output_flips": 0,
            "modification_examples": [], "worker": None,
            "query_requirements_before": _matrix_requirement_summary(before, frame.label, settings)}
    info["query_requirements_after"] = info["query_requirements_before"]
    frame.to_csv(output / "queried_feedback.csv", index=False)
    np.save(output / "before.npy", before, allow_pickle=False)
    atomic_pickle(output / "initial_rules.pkl", originals)
    atomic_json(output / "initial_tree_fingerprint.json", tree_fingerprint(originals))
    with _UPSTREAM_LOCK:
        target, solver = _solve(before, frame.label, time_limit=solver_seconds, seed=seed,
                                parameters=settings, solver_profile=solver_profile)
    info["solver"] = solver
    atomic_json(output / "solver.json", solver)

    def finish(rules, *, fallback_reason=None):
        if fallback_reason is not None:
            info.update(status="fallback_original", fallback_reason=fallback_reason)
        after = apply_rules(rules, frame)
        info["actual_output_flips"] = int(np.count_nonzero(after != before))
        info["query_requirements_after"] = _matrix_requirement_summary(after, frame.label, settings)
        info["nodes_after"] = [tree_node_count(rule) for rule in rules]
        info["nodes_after_total"] = sum(info["nodes_after"])
        if target is not None:
            matching, requested = after == target, target != before
            info["target_match_rate"] = float(matching.mean())
            info["target_mismatch_count"] = int(np.count_nonzero(~matching))
            info["requested_flip_realization_rate"] = float(matching[requested].mean()) if requested.any() else 1.0
        np.save(output / "actual_query_outputs.npy", after, allow_pickle=False)
        atomic_pickle(output / "effective_rules.pkl", rules)
        info["effective_tree_sha256"] = tree_fingerprint(rules)["sha256"]
        info["total_seconds"] = time.perf_counter() - started
        atomic_json(output / "diagnostics.json", info)
        return rules, info

    if target is None or not solver.get("valid"):
        target = None
        return finish(originals, fallback_reason="invalid_or_missing_solver_solution")
    target = np.asarray(target)
    if target.shape != before.shape or not np.isin(target, [-1, 0, 1]).all():
        target = None
        return finish(originals, fallback_reason="invalid_solver_target_shape_or_values")
    target = target.astype(np.int8)
    info["requested_output_flips"] = int(np.count_nonzero(target != before))
    info["query_requirements_solver_target"] = _matrix_requirement_summary(target, frame.label, settings)
    if not info["query_requirements_solver_target"]["all_requirements_met"]:
        return finish(originals, fallback_reason="solver_target_requirements_not_met")
    np.save(output / "target.npy", target, allow_pickle=False)
    payload_path = output / "payload.pkl"
    atomic_pickle(payload_path, {"rules": deepcopy(originals), "queried": frame,
                                "target": target, "before": before, "seed": int(seed)})
    artifacts = ["target.npy", "before.npy", "queried_feedback.csv", "initial_rules.pkl", "payload.pkl"]
    manifest = {"dataset": dataset, "seed": int(seed), "paid_count": len(frame),
                "paid_ids": frame.id.tolist(), "parameters": settings,
                "solver_profile": solver_profile, "solver": solver,
                "artifact_sha256": {name: file_sha256(output / name) for name in artifacts},
                "worker_contains_only_paid_examples": True,
                "target_frozen_before_worker": True,
                "source_sha256": {name: file_sha256(ROOT / "project" / name)
                                  for name in ("adapter.py", "budget_repair.py", "repair_worker.py")}}
    atomic_json(output / "manifest.json", manifest)
    info["manifest"] = repo_relative(output / "manifest.json")
    info["artifact_sha256"] = manifest["artifact_sha256"]
    worker_dir = output / "worker"
    command = [sys.executable, "-X", "utf8", "-m", "project.repair_worker",
               "--payload", repo_relative(payload_path), "--output", repo_relative(worker_dir)]
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    repair_started = time.perf_counter()
    try:
        watch = supervise(command, worker_dir, cwd=ROOT, env=env,
                          startup_timeout=startup_seconds, repair_timeout=repair_seconds)
        info["worker"] = watch
        info["repair_seconds"] = time.perf_counter() - repair_started
        if watch["status"] != "completed":
            return finish(originals, fallback_reason="tree_worker_" + watch["status"])
        detail = json.loads((worker_dir / "result.json").read_text(encoding="utf-8"))
        with (worker_dir / "rules.pkl").open("rb") as handle:
            repaired = pickle.load(handle)
        if len(repaired) != len(originals):
            raise ValueError("Tree worker returned a different number of rules")
        after = apply_rules(repaired, frame)
        saved_after = np.load(worker_dir / "query_outputs.npy", allow_pickle=False)
        if not np.array_equal(after, saved_after):
            raise ValueError("Worker rules do not reproduce its saved query outputs")
        if tree_fingerprint(repaired)["sha256"] != detail["tree_sha256"]:
            raise ValueError("Worker rules do not match the saved tree fingerprint")
        mismatches = int(np.count_nonzero(after != target))
        if mismatches != detail["target_mismatch_count"]:
            raise ValueError("Worker target realization count is inconsistent")
        info["status"] = "repaired" if mismatches == 0 else "partial_target_realization"
        info["tree_seconds"] = detail["tree_seconds"]
        info["worker_result"] = detail
        info["modification_examples"] = _examples(originals, repaired, frame, before, after)
        return finish(repaired)
    except Exception as error:
        info["error"] = f"{type(error).__name__}: {error}"
        info["repair_seconds"] = time.perf_counter() - repair_started
        return finish(originals, fallback_reason="tree_worker_error")
