"""Run the requested datasets, splits and query policies as one study."""
import argparse
from pathlib import Path
import subprocess
import sys

from project.selection import BUDGET_POLICIES, ORACLE_POLICIES


def call(module, *args, python=sys.executable):
    subprocess.run([str(python), "-m", module, *(str(arg) for arg in args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=["sms", "agnews", "imdb"], default=["sms", "agnews", "imdb"])
    p.add_argument("--splits", nargs="+", type=int, default=[20261012, 20261104])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--budgets", nargs="+", type=int, default=[20, 50, 100, 150])
    p.add_argument("--policies", nargs="+", choices=[*BUDGET_POLICIES, *ORACLE_POLICIES], default=["random"])
    p.add_argument("--representations", nargs="+", choices=["tfidf", "minilm"], default=["tfidf"])
    p.add_argument("--encoder-python", default=sys.executable, help="Python with the encoder dependencies")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--model", type=Path, help="Local MiniLM snapshot, if available")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runs = args.output / "runs"
    for dataset in args.datasets:
        data = args.data_dir / (dataset + ".csv")
        common = ["--dataset", dataset, "--data", data, "--seeds", *args.seeds, "--budgets", *args.budgets]
        vectors = []
        if "minilm" in args.representations:
            split = args.output / "features" / dataset / "split"
            dest = split.parent / "vectors"
            call("project.experiment", *common, "--split-seed", args.splits[0], "--split-only", "--output", split)
            local = ["--model", args.model] if args.model else []
            call("project.encode_minilm", "--data", data, "--split", split / "split.json",
                 "--output", dest, "--device", args.device, *local, python=args.encoder_python)
            vectors = ["--embeddings", dest]
        for split_seed in args.splits:
            for policy in args.policies:
                cell = runs / dataset / str(split_seed) / policy
                call("project.experiment", *common, "--split-seed", split_seed, "--policy", policy,
                     "--representations", *args.representations, *vectors, "--output", cell)
    call("project.summarize", "--input", runs, "--output", args.output / "summary")


if __name__ == "__main__":
    main()
