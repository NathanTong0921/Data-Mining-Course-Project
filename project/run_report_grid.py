"""Run the report's full paired study or the separate 100-label follow-up."""
import argparse
import json
from itertools import product
from pathlib import Path
import subprocess
import sys

from project.portable_paths import repo_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("main", "followup"))
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory for the per-dataset, per-split runs")
    parser.add_argument("--resume", action="store_true",
                        help="Continue matching checkpoints after an interruption")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    protocol = json.loads((root / "project/evidence_extension_protocol.json").read_text(encoding="utf-8"))["A2"]
    datasets = protocol["datasets"] if args.study == "main" else ["agnews", "imdb"]
    budgets = protocol["budgets"] if args.study == "main" else [100]
    destination = repo_path(args.output, root=root)
    if destination.exists() and any(destination.iterdir()) and not args.resume:
        parser.error("Use a new output directory, or --resume for a matching interrupted run.")
    for dataset, split in product(datasets, protocol["split_seeds"]):
        run_dir = destination / f"{dataset}_{split}"
        cmd = [sys.executable, "-X", "utf8", "-m", "project.run_robustness_extension",
               "--dataset", dataset, "--split-seed", str(split),
               "--seeds", *map(str, protocol["seeds"]), "--budgets", *map(str, budgets),
               "--output", str(run_dir.relative_to(root))]
        if args.study == "followup":
            cmd.append("--force-fresh")
        if args.resume:
            cmd.append("--resume")
        print(f"Running {args.study}: {dataset}, split {split}", flush=True)
        subprocess.run(cmd, cwd=root, check=True)


if __name__ == "__main__":
    main()
