"""Summarize measured stage times for completed experiments and frozen encoders."""
import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(inputs, encoders, output):
    runs = []
    for folder in inputs:
        split = json.loads((folder / "split.json").read_text(encoding="utf-8"))
        timing = pd.read_csv(folder / "timings.csv")
        timing["dataset"] = split["dataset"]
        timing["split_seed"] = split["split_seed"]
        timing["policy"] = split["policy"]
        runs.append(timing)
    records = pd.concat(runs, ignore_index=True)
    keys = ["dataset", "split_seed", "policy", "budget", "stage", "ruleset", "representation", "method"]
    records = records.reindex(columns=[*keys, "seed", "seconds"])
    means = records.groupby(keys, dropna=False).seconds.agg(
        measurements="size", mean_seconds="mean", total_seconds="sum").reset_index()
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    records.to_csv(output / "stage_seconds.csv", index=False)
    means.to_csv(output / "stage_means.csv", index=False)
    encoder_rows = []
    for folder in encoders:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        encoder_rows.append({"directory": folder.name, "device": manifest["device"],
                             "texts": sum(len(p["ids"]) for p in manifest["partitions"].values()),
                             "encoding_seconds": manifest["seconds"]})
    if encoder_rows:
        pd.DataFrame(encoder_rows).to_csv(output / "encoder_seconds.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Completed experiment directories")
    parser.add_argument("--encoder", type=Path, nargs="+", default=[], help="Frozen feature directories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in args.input}) != len(args.input):
        parser.error("Each experiment directory can be included only once.")
    summarize(args.input, args.encoder, args.output)


if __name__ == "__main__":
    main()
