"""Reproduce the post-fit SMS audit in Appendix B and the poster from v2 training caches."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import statistics
from tempfile import TemporaryDirectory

import numpy as np

from project.classifier_stability import read_json, read_paid_prefix, sha256
from project.portable_paths import repo_path
from project.replay_class_balanced import cache_labels
from project.summarize_repair_mechanism import write_csv


BUDGET = 100
SEEDS = (1, 2, 3)
KEYWORDS = re.compile(r"\b(?:prize|claim)\b", re.IGNORECASE)


def audit_seed(seed, original, repaired, gold, keyword_matches, paid_positions):
    """Count correct weak labels in the two originally covered spam cohorts."""
    covered_spam = (original != -1) & (gold == 1)
    covered_spam[paid_positions] = False
    rows = []
    for group, mask in (("covered spam", covered_spam),
                        ("covered spam with prize or claim", covered_spam & keyword_matches)):
        n = int(mask.sum())
        if n == 0:
            raise ValueError(f"Empty audit group for seed {seed}: {group}")
        rows.append({"seed": seed, "group": group, "n": n,
                     "original_spam": int((original[mask] == 1).sum()),
                     "repaired_spam": int((repaired[mask] == 1).sum())})
    return rows


def summarize(rows):
    summary = []
    for group in dict.fromkeys(row["group"] for row in rows):
        seeds = [row for row in rows if row["group"] == group]
        item = {"group": group, "seeds": len(seeds)}
        for column in ("original_spam", "repaired_spam"):
            item[f"{column}_mean_pct"] = 100 * statistics.mean(row[column] / row["n"] for row in seeds)
        summary.append(item)
    return summary


def run(source, data, output):
    source, data, output = repo_path(source), repo_path(data), repo_path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    config = read_json(source / "config.json")
    split = read_json(source / "split.json")
    if config["arguments"]["dataset"] != "sms" or split["split_seed"] != 20261012:
        raise ValueError("The report uses SMS split 20261012")
    if sha256(data) != config["data"]["source_sha256"]:
        raise ValueError("SMS data checksum differs from the recorded run")
    train_ids = split["train_ids"]
    if len(set(train_ids)) != len(train_ids) or set(train_ids).intersection(split["test_ids"]):
        raise ValueError("Invalid saved training/test ID partition")
    with data.open(encoding="utf-8-sig", newline="") as stream:
        training_ids = set(train_ids)
        training = {row["id"]: row for row in csv.DictReader(stream) if row["id"] in training_ids}
    gold = np.array([int(training[key]["label"]) for key in train_ids])
    keyword_matches = np.array([bool(KEYWORDS.search(training[key]["text"])) for key in train_ids])
    original, shape = cache_labels(source / "train_baseline_labels.npz", train_ids, with_ids=True)

    rows = []
    for seed in SEEDS:
        seed_dir = source / f"seed_{seed}"
        cell = seed_dir / f"budget_{BUDGET}"
        paid = read_paid_prefix(seed_dir / "query_ledger.jsonl", BUDGET, train_ids)
        if read_json(cell / "paid_prefix.json") != {"query_count": BUDGET, "entries": paid}:
            raise ValueError(f"Paid snapshot differs from seed {seed}'s query ledger")
        repaired, _ = cache_labels(cell / "train_repaired_labels.npz", train_ids, shape, with_ids=True)
        rows.extend(audit_seed(seed, original, repaired, gold, keyword_matches,
                               [row["position"] for row in paid]))
    summary = summarize(rows)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "audit"
        staging.mkdir()
        write_csv(staging / "training_spam_audit.csv", rows)
        write_csv(staging / "summary.csv", summary)
        staging.rename(output)
    for group in summary:
        print(f"{group['group']}: {group['original_spam_mean_pct']:.1f}% -> "
              f"{group['repaired_spam_mean_pct']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/sms_budget_v2_random_s123_20261102"),
                        help="Full SMS v2 run or its restored historical inputs")
    parser.add_argument("--data", type=Path, default=Path("data/sms.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/sms_training_audit"))
    args = parser.parse_args()
    run(args.source, args.data, args.output)


if __name__ == "__main__":
    main()
