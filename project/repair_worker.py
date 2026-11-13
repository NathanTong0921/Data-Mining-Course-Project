"""Isolated tree-only worker and portable external deadline supervision.

CBC never runs in this worker. Pickles are trusted, locally generated inputs;
do not pass downloaded/untrusted pickle files to this utility.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
from project.portable_paths import repo_path, repo_relative


def command_provenance(command):
    """Persist known locator fields only, never a machine-specific executable.

    Arbitrary subprocess code/arguments are hashed, not string-rewritten. Repair
    commands have a known schema and can be represented by a portable template.
    The template is evidence only; callers always build a fresh runtime command.
    """
    digest = hashlib.sha256(json.dumps(list(command), ensure_ascii=False).encode()).hexdigest()
    result = {'executed_command_sha256': digest}
    if '-m' in command and command[command.index('-m') + 1] == 'project.repair_worker':
        template = list(command)
        template[0] = 'python'
        for flag in ('--payload', '--output'):
            if flag in template:
                position = template.index(flag) + 1
                template[position] = repo_relative(template[position])
        result.update(command_template=template, command_path_base='repository',
                      command_note='Use the current Python interpreter and checkout; never execute historical command metadata.')
    else:
        result['command_note'] = 'Generic subprocess arguments retained only as a digest; no replay command is persisted.'
    return result


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_pickle(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def tree_fingerprint(rules):
    """Ordered semantic structure, excluding process-local rule IDs/feedback."""
    def node_value(node):
        if hasattr(node, "pred"):
            return {"predicate": str(node.pred), "left": node_value(node.left),
                    "right": node_value(node.right)}
        return {"label": int(node.label)}
    structures = [node_value(rule.root) for rule in rules]
    digest = hashlib.sha256(json.dumps(structures, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()
    return {"sha256": digest, "trees": structures}


def supervise(command, output, *, startup_timeout=60.0, repair_timeout=600.0,
              cwd=None, env=None):
    """Wait for ready.json, release go.json, then enforce a wall-clock deadline.

The worker must not spawn descendants. A timeout kills and reaps the worker;
result presence never overrides a timeout or nonzero process exit status.
"""
    output = repo_path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("ready.json", "go.json", "result.json", "watchdog.json", "worker.log"):
        if (output / name).exists():
            raise FileExistsError(f"Refusing to overwrite worker artifact: {output / name}")
    started = time.perf_counter()
    stage_started = None
    info = {"status": "starting", "startup_limit_seconds": startup_timeout,
            "repair_limit_seconds": repair_timeout, **command_provenance(command)}
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
        info["pid"] = process.pid
        try:
            while True:
                elapsed = time.perf_counter() - started
                if (output / "ready.json").exists():
                    # Ready is atomically committed only after imports/input prep.
                    json.loads((output / "ready.json").read_text(encoding="utf-8"))
                    info["startup_seconds"] = elapsed
                    stage_started = time.perf_counter()
                    atomic_json(output / "go.json", {"released": True})
                    break
                if process.poll() is not None:
                    info["status"] = "failed_before_ready"
                    break
                if elapsed > startup_timeout:
                    info["status"] = "startup_timeout"
                    break
                time.sleep(0.025)
            if stage_started is not None:
                try:
                    process.wait(timeout=repair_timeout)
                except subprocess.TimeoutExpired:
                    info["status"] = "repair_timeout"
                else:
                    info["status"] = "completed" if process.returncode == 0 else "worker_failed"
                    if info["status"] == "completed" and not (output / "result.json").exists():
                        info["status"] = "missing_result"
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            info["returncode"] = process.returncode
            info["process_reaped"] = True
            info["total_seconds"] = time.perf_counter() - started
            if stage_started is not None:
                info["stage_wall_seconds"] = time.perf_counter() - stage_started
            atomic_json(output / "watchdog.json", info)
    return info


def run_tree_worker(payload_path, output, use_trace=False):
    import numpy as np
    from project.adapter import _repair_module, apply_rules, tree_node_count

    output = repo_path(output)
    with repo_path(payload_path).open("rb") as handle:
        payload = pickle.load(handle)
    rules, frame, target = payload["rules"], payload["queried"], payload["target"]
    module = _repair_module()
    book = {}
    for index, rule in enumerate(rules):
        feedback = frame.copy(deep=True)
        feedback["expected_label"] = target[:, index]
        book[index] = {"rule": rule, "user_input": feedback}
    per_rule = []
    original_fix = module.fix_violations

    def timed_fix(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original_fix(*args, **kwargs)
        finally:
            per_rule.append({"rule_index": len(per_rule),
                             "fix_violations_seconds": time.perf_counter() - start})

    def no_debugger(*args, **kwargs):
        raise RuntimeError("Upstream tree-size guard attempted to enter pdb")

    event_count = 0

    def trace_upstream(current_frame, event, arg):
        nonlocal event_count
        if not current_frame.f_code.co_filename.endswith("LFRepair.py"):
            return None
        event_count += 1
        # Preserve the old callback/clock workload. Only the parent enforces
        # the deadline; there is no hidden 120-second exception in this run.
        if event_count % 200 == 0:
            time.perf_counter()
        return trace_upstream

    atomic_json(output / "ready.json", {"ready": True, "pid": os.getpid()})
    wait_started = time.perf_counter()
    while not (output / "go.json").exists():
        if time.perf_counter() - wait_started > 65:
            raise TimeoutError("Parent did not release worker")
        time.sleep(0.01)
    random.seed(int(payload["seed"]))
    old_trace = sys.gettrace()
    started = time.perf_counter()
    try:
        if use_trace:
            sys.settrace(trace_upstream)
        with patch.object(module, "fix_violations", timed_fix), \
             patch.object(module, "pdb", SimpleNamespace(set_trace=no_debugger)), \
             open(os.devnull, "w") as sink, redirect_stdout(sink):
            module.fix_rules_with_solver_input(book, num_class=2,
                                              repair_strategy="information_gain")
        tree_seconds = time.perf_counter() - started
    finally:
        sys.settrace(old_trace)
    rules = [book[index]["rule"] for index in range(len(rules))]
    query_after = apply_rules(rules, frame)
    matching = query_after == target
    requested = target != payload["before"]
    fingerprint = tree_fingerprint(rules)
    atomic_pickle(output / "rules.pkl", rules)
    atomic_json(output / "tree_fingerprint.json", fingerprint)
    np.save(output / "query_outputs.npy", query_after, allow_pickle=False)
    atomic_json(output / "result.json", {
        "status": "repaired" if matching.all() else "partial_target_realization",
        "trace": use_trace, "trace_events": event_count,
        "internal_time_limit": None, "tree_seconds": tree_seconds,
        "per_rule_timing": per_rule, "target_match_rate": float(matching.mean()),
        "target_mismatch_count": int(np.count_nonzero(~matching)),
        "requested_flip_realization_rate": float(matching[requested].mean()) if requested.any() else 1.0,
        "actual_output_flips": int(np.count_nonzero(query_after != payload["before"])),
        "nodes_after": [tree_node_count(rule) for rule in rules],
        "nodes_after_total": sum(tree_node_count(rule) for rule in rules),
        "tree_sha256": fingerprint["sha256"],
        "query_outputs_sha256": hashlib.sha256(query_after.tobytes()).hexdigest(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    args.payload, args.output = repo_path(args.payload), repo_path(args.output)
    try:
        run_tree_worker(args.payload, args.output, args.trace)
    except BaseException as error:
        atomic_json(args.output / "error.json", {"error": repr(error)})
        raise


if __name__ == "__main__":
    main()
