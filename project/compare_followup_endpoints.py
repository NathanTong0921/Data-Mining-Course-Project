"""Compare the fresh A2 endpoint scores with the published November 16 ablation."""
import argparse
from itertools import product
import json
from pathlib import Path

import pandas as pd


def compare(source: Path, reference: Path) -> pd.DataFrame:
    prior = pd.read_csv(reference / "model_scores.csv")
    prior = prior.loc[prior.weighting.eq("class_balanced") & prior.arm.isin(["original", "full"])].copy()
    prior["method"] = prior.arm.map({"original": "Weak+Gold", "full": "Repair+Gold"})
    keys = ["dataset", "split_seed", "seed", "budget", "representation", "method"]
    fields = keys + ["paid_ids_sha256", "C", "macro_f1"]
    runs = []
    for dataset, split in product(["agnews", "imdb"], [20261012, 20261104]):
        run = source / f"{dataset}_{split}"
        status = json.loads((run / "status.json").read_text())
        if status.get("status") != "completed" or status.get("cells") != 5:
            raise ValueError(f"Incomplete budget-100 run: {run}")
        frame = pd.read_csv(run / "results.csv")
        runs.append(frame.loc[frame.method.isin(["Weak+Gold", "Repair+Gold"]), fields])
    comparison = prior[fields].merge(pd.concat(runs), how="outer", on=keys, validate="one_to_one",
                                    suffixes=("_nov16", "_fresh"), indicator=True)
    if len(comparison) != 80 or not comparison["_merge"].eq("both").all():
        raise ValueError("Incomplete paired endpoint grid")
    if not comparison.paid_ids_sha256_nov16.eq(comparison.paid_ids_sha256_fresh).all():
        raise ValueError("Paid label sets differ across runs")
    comparison["delta_f1_pp"] = 100 * (comparison.macro_f1_fresh - comparison.macro_f1_nov16)
    return comparison.drop(columns=["_merge", "paid_ids_sha256_nov16", "paid_ids_sha256_fresh"]).sort_values(keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/followup_a2"))
    parser.add_argument("--reference", type=Path, default=Path("reports/downstream_repair_ablation_20261116"))
    parser.add_argument("--output", type=Path, default=Path("reports/repair_followup/endpoint_comparison.csv"))
    args = parser.parse_args()
    table = compare(args.source, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
