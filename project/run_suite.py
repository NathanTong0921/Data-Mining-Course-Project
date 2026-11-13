"""Run the predeclared CPU reproduction suite with bounded process parallelism."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-sms-paper", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    log_dir = ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    sources = [ROOT / "project" / name for name in ("adapter.py", "run_experiments.py", "prepare_data.py", "protocol.json")]
    snapshot = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    (ROOT / "outputs" / "source_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    jobs = [(dataset, mode) for dataset in ("sms", "agnews") for mode in ("paper", "budget")
            if not (args.exclude_sms_paper and dataset == "sms" and mode == "paper")]

    def run(job):
        dataset, mode = job
        name = f"{dataset}_{mode}"
        output = ROOT / "outputs" / name
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {output}; choose a fresh output or run experiments directly")
        command = [sys.executable, "-X", "utf8", "-m", "project.run_experiments",
                   "--dataset", dataset, "--mode", mode, "--budgets", "20", "50", "100", "150",
                   "--seeds", "1", "2", "3", "--data", f"data/{dataset}.csv", "--output", repo_relative(output)]
        started = time.monotonic()
        print(f"START {name}", flush=True)
        with (log_dir / f"{name}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        result = {"job": name, "returncode": process.returncode, "seconds": time.monotonic() - started,
                  "command_template": ["python", *command[1:]], "source_sha256": snapshot}
        (log_dir / f"{name}.status.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"END {name}: returncode={process.returncode}, seconds={result['seconds']:.1f}", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 2))) as pool:
        results = [future.result() for future in as_completed([pool.submit(run, job) for job in jobs])]
    if any(result["returncode"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
