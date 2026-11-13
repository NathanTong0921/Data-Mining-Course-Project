"""Run the unchanged v2 budget experiment on a second grouped split."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time

from project import run_budget_v2 as v2
from project.run_experiments import environment_record, load_data, save_json


VERSION = "2026-11-04-split-robustness-v1"
SPLIT_SEED = 20261104
BASE_SHA = "da6c28c7a478b18ee3d6eca8587fcf941d8b30397a4d7590ba091a8b667eaa79"
BUDGETS = [20, 50, 100, 150]
SEEDS = [1, 2, 3]
SETTINGS = {"solver_profile": "author", "solver_seconds": 600, "startup_seconds": 60,
            "repair_seconds": 600, "label_model_epochs": 500}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_protocol():
    if v2.file_sha256(v2.PROTOCOL_PATH) != BASE_SHA:
        raise ValueError("The base v2 protocol differs from the frozen original bytes")
    protocol = v2.load_protocol()
    protocol["protocol_version"] = VERSION
    protocol["split"]["seed"] = SPLIT_SEED
    return protocol


def check_reference(root, dataset, manifest):
    """Use only historical provenance and partition IDs, never predictions or scores."""
    config = read_json(root / "config.json")
    if (read_json(root / "status.json")["status"] != "completed"
            or v2.file_sha256(root / "protocol_snapshot.json") != BASE_SHA
            or config["protocol"] != v2.load_protocol()
            or config["arguments"]["dataset"] != dataset
            or config["arguments"]["budgets"] != BUDGETS or config["arguments"]["seeds"] != SEEDS
            or config["runtime_overrides"] != SETTINGS
            or config["data_manifest"]["content"] != manifest["content"]):
        raise ValueError("Reference is not a completed original v2 grid for these author data")
    paths = [v2.ROOT / path for path in v2.SOURCE_FILES] + sorted((v2.ROOT / "rulecleaner_src").glob("*.py"))
    hashes = {p.relative_to(v2.ROOT).as_posix(): v2.file_sha256(p) for p in paths}
    if not all(source_compatible(p, h) for p, h in config["source_sha256"].items()):
        raise ValueError("Budget implementation differs from the original v2 run")
    hashes["project/run_split_budget.py"] = v2.file_sha256(Path(__file__))
    return config["data"], hashes


def split_overlap(old, new):
    if old["split_seed"] != 20261012 or new["split_seed"] != SPLIT_SEED:
        raise ValueError("Unexpected split seeds")
    prev_train, prev_test = set(old["train_ids"]), set(old["test_ids"])
    train, test = set(new["train_ids"]), set(new["test_ids"])
    if (prev_train & prev_test or train & test or prev_train | prev_test != train | test
            or prev_test == test or not train or not test):
        raise ValueError("Inconsistent corpus or unchanged test partition")
    return {"original_seed": old["split_seed"], "new_seed": new["split_seed"],
            "old_train_new_train": len(prev_train & train), "old_train_new_test": len(prev_train & test),
            "old_test_new_train": len(prev_test & train), "old_test_new_test": len(prev_test & test)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("sms", "agnews"))
    for name in ("data", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    args.data, args.reference, args.output = (repo_path(p) for p in (args.data, args.reference, args.output))
    if args.output.is_relative_to(args.reference):
        raise ValueError("New run must be outside the original reference")
    args.budgets, args.seeds = BUDGETS.copy(), SEEDS.copy()
    vars(args).update(SETTINGS)
    protocol = split_protocol()
    manifest = v2.validate_data_manifest(args.data, args.dataset)
    original_data, sources = check_reference(args.reference, args.dataset, manifest)
    reference_hashes = {name: v2.file_sha256(args.reference / name)
                        for name in ("config.json", "protocol_snapshot.json", "split.json", "status.json")}
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        save_json(args.output / "status.json", {"status": "running"})
        import torch
        torch.set_num_threads(2)
        logging.basicConfig(level=logging.WARNING)
        data, info = load_data(args.data)
        if info != original_data or "split" in data:
            raise ValueError("Author corpus or cleaning differs from the reference")
        environment = environment_record()
        environment["repository_git_commit"] = environment.pop("upstream_git_commit", "unavailable")
        config = {"protocol_version": VERSION, "mode": "budget", "arguments": vars(args),
                  "data": info, "data_manifest": manifest, "protocol": protocol,
                  "environment": environment, "source_sha256": sources, "runtime_overrides": SETTINGS,
                  "reference_path": repo_relative(args.reference), "reference_sha256": reference_hashes,
                  "development_label_queries": 0, "started_utc": datetime.now(timezone.utc).isoformat(),
                  "development_note": "Grouped re-split of the same corpus. Fresh query orders, weak labels, repairs and paid-only CV."}
        save_json(args.output / "config.json", config)
        save_json(args.output / "protocol_snapshot.json", protocol)
        rows = v2.run_budget(args, data, protocol)
        overlap = split_overlap(read_json(args.reference / "split.json"), read_json(args.output / "split.json"))
        save_json(args.output / "split_overlap.json", overlap)
        for name, expected in reference_hashes.items():
            if v2.file_sha256(args.reference / name) != expected:
                raise ValueError(f"Reference changed during run: {name}")
        for name, expected in sources.items():
            if v2.file_sha256(v2.ROOT / name) != expected:
                raise ValueError(f"Source changed during run: {name}")
        save_json(args.output / "status.json", {"status": "completed", "result_rows": len(rows),
                  "elapsed_seconds": time.perf_counter() - started, "split_seed": SPLIT_SEED,
                  "repair_statuses": [r["repair"]["status"] for r in rows if r.get("repair")]})
        return rows
    except BaseException as exc:
        save_json(args.output / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                  "elapsed_seconds": time.perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
