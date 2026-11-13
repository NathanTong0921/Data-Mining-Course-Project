"""Verify rule outputs on the paid feedback and report repair costs for both splits."""
from __future__ import annotations
from project.portable_paths import repo_path

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from project.run_split_budget import BUDGETS, SEEDS, SPLIT_SEED, read_json
from project.summarize_budget_v2 import require


def cell_record(folder, dataset, split_seed, seed, budget):
    paid = read_json(folder / "paid_prefix.json")["entries"]
    paid_ids = [e["id"] for e in paid]
    repair = read_json(folder / "repair.json")["repair"]
    require(repair["queried_ids"] == paid_ids and len(set(paid_ids)) == budget
            and (repair["dataset"], repair["seed"], repair["query_count"]) == (dataset, seed, budget),
            f"Different paid samples in repair at {folder}")
    artifacts = folder / "repair_execution"
    before, after = [np.load(artifacts / name, allow_pickle=False)
                     for name in ("before.npy", "actual_query_outputs.npy")]
    require(before.shape == after.shape == (budget, repair["rule_count"]) and
            int(np.count_nonzero(before != after)) == repair["actual_output_flips"],
            f"Saved rule outputs disagree with diagnostics at {folder}")
    status = repair["status"]
    mismatch = None
    if status == "fallback_original":
        require(repair.get("fallback_reason") and np.array_equal(before, after),
                f"Invalid fallback at {folder}")
    else:
        target = np.load(artifacts / "target.npy", allow_pickle=False)
        require(target.shape == after.shape and repair["solver"]["valid"], f"Invalid target at {folder}")
        mismatch = int(np.count_nonzero(target != after))
        expected = "partial_target_realization" if mismatch else "repaired"
        require(mismatch == repair["target_mismatch_count"] and status == expected,
                f"Repair status disagrees with target comparison at {folder}")
    seconds = repair["total_seconds"]
    require(math.isfinite(seconds) and seconds >= 0, f"Invalid repair time at {folder}")
    return {"dataset": dataset, "split_seed": split_seed, "seed": seed, "budget": budget,
            "paid_class_1": sum(e["label"] == 1 for e in paid), "repair_status": status,
            "fallback_reason": repair.get("fallback_reason"), "target_mismatches": mismatch,
            "paid_rule_outputs": before.size, "changed_outputs": repair["actual_output_flips"],
            "repair_seconds": seconds}


def collect_diagnostics(sources):
    rows = []
    for key, split_seed in (("original", 20261012), ("new", SPLIT_SEED)):
        for dataset in ("sms", "agnews"):
            root = sources[key][dataset]
            config = read_json(root / "config.json")
            require(read_json(root / "status.json")["status"] == "completed"
                    and config["protocol"]["split"]["seed"] == split_seed
                    and config["arguments"]["dataset"] == dataset, f"Wrong split or dataset at {root}")
            for seed in SEEDS:
                for budget in BUDGETS:
                    rows.append(cell_record(root / f"seed_{seed}" / f"budget_{budget}",
                                            dataset, split_seed, seed, budget))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dataset in ("sms", "agnews"):
        parser.add_argument(f"--{dataset}-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New CSV file")
    args = parser.parse_args()
    current = {d: repo_path(getattr(args, f"{d}_input")) for d in ("sms", "agnews")}
    original = {d: repo_path(read_json(root / "config.json")["reference_path"]) for d, root in current.items()}
    rows = collect_diagnostics({"original": original, "new": current})
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} repairs on their original paid feedback.")


if __name__ == "__main__":
    main()
