"""Pool the paired A2 results for the report's budget curves and poster counts."""
import argparse
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from project.portable_paths import repo_path
from project.summarize_label_efficiency import read_rows, write_csv


DEFAULT_INPUT = "reports/robustness_extension_20261110/paired_changes.csv"
TIE_TOLERANCE = 1e-12  # A2 uses this tolerance on the original 0–1 F1 scale.


def summarize(rows):
    protocol = json.loads(repo_path("project/evidence_extension_protocol.json").read_text(encoding="utf-8"))["A2"]
    datasets, splits, seeds, budgets = (protocol[k] for k in ("datasets", "split_seeds", "seeds", "budgets"))
    expected = set(product(datasets, splits, seeds, budgets))
    cells = {}
    for row in rows:
        key = (row["dataset"], int(row["split_seed"]), int(row["seed"]), int(row["budget"]))
        if row["policy"] != protocol["policy"] or key not in expected:
            raise ValueError(f"Unexpected policy or A2 grid condition: {key}, {row['policy']}")
        if key in cells:
            raise ValueError(f"Duplicate A2 grid condition: {key}")
        cells[key] = row
    missing = expected - cells.keys()
    if missing:
        raise ValueError(f"Incomplete A2 grid: missing {len(missing)} conditions, including {min(missing)}")

    scores, directions = [], []
    for dataset, rep in product(datasets, protocol["lr_representations"]):
        differences = []
        for budget in budgets:
            values = {name: [] for name in ("direct", "original", "repaired", "delta")}
            for split, seed in product(splits, seeds):
                key = (dataset, split, seed, budget)
                direct, original, repaired, delta = (
                    float(cells[key][f"{rep}_{name}_macro_f1"]) for name in values
                )
                if not all(0 <= f1 <= 1 for f1 in (direct, original, repaired)):
                    raise ValueError(f"Invalid {rep} macro-F1 at {key}")
                if not math.isclose(delta, repaired - original, rel_tol=0, abs_tol=TIE_TOLERANCE):
                    raise ValueError(f"Inconsistent {rep} paired delta at {key}")
                for name, value in zip(values, (direct, original, repaired, delta), strict=True):
                    values[name].append(value)
            differences.extend(values["delta"])
            scores.append({
                "dataset": dataset, "representation": rep, "budget": budget, "settings": len(values["delta"]),
                **{f"{name}_macro_f1_points": 100 * mean(v) for name, v in values.items()},
            })
        positive = sum(v > TIE_TOLERANCE for v in differences)
        negative = sum(v < -TIE_TOLERANCE for v in differences)
        directions.append({
            "dataset": dataset, "representation": rep, "settings": len(differences),
            "positive": positive, "tie": len(differences) - positive - negative, "negative": negative,
        })
    return scores, directions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT), help="A2 paired_changes.csv")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two CSV tables")
    args = parser.parse_args()
    output = repo_path(args.output)
    if output.exists():
        parser.error("--output must be a new directory")
    scores, counts = summarize(read_rows(repo_path(args.input)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "tables"
        staged.mkdir()
        write_csv(staged / "scores_by_budget.csv", scores)
        write_csv(staged / "repair_direction_counts.csv", counts)
        staged.rename(output)
    print(f"Wrote {len(scores)} budget means and {len(counts)} direction counts to {output}")


if __name__ == "__main__":
    main()
