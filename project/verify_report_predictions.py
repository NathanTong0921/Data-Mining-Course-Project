"""Re-score the published A2 test predictions against the three prepared corpora."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd

from project.portable_paths import repo_path
from project.restore_replay_inputs import publish
from project.run_budget_v2 import validate_data_manifest
from project.run_experiments import feature_frame, grouped_split, load_data
from project.run_robustness_extension import summarize as pair_conditions
from project.summarize_label_efficiency import integral, read_rows, write_csv
from project.summarize_report_main import summarize as pool_conditions
from project.verify_robustness_extension import metrics


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/robustness_extension_20261110"
PAIR_KEYS = ("dataset", "split_seed", "seed", "budget", "policy")


def build_bundle(target, rows):
    if target.exists():
        raise FileExistsError(f"Use a new bundle filename: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archived = set()
        staged = Path(tmp) / "predictions.zip"
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as package:
            for row in rows:
                digest = row["prediction_sha256"]
                if digest in archived:
                    continue
                path = repo_path(row["prediction_file"], must_exist=True)
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != digest:
                    raise ValueError(f"Prediction file differs from the published digest: {path}")
                info = zipfile.ZipInfo(digest + ".csv")  # deterministic timestamp
                package.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED)
                archived.add(digest)
        publish(staged, target)
    print(f"Packaged {len(archived)} distinct prediction files for {len(rows)} scored conditions.")


def score_saved_csv(payload, digest, test):
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Changed prediction file: {digest}")
    frame = pd.read_csv(io.BytesIO(payload), dtype={"id": str})
    if list(frame.columns) != ["id", "prediction"] or frame.id.to_list() != test.id.to_list():
        raise ValueError("Prediction IDs/order differ from the reconstructed holdout")
    truth, predicted = test.label.to_numpy(), frame.prediction.to_numpy()
    scores = metrics(truth, predicted)
    covered = int(np.count_nonzero(predicted != -1))
    correct = int(np.count_nonzero(predicted == truth))
    scores.update(test_rows=len(test), covered=covered, abstained=len(test)-covered,
                  correct=correct, accuracy_on_covered=correct/covered if covered else None)
    return scores


def compare_number(actual, expected, description):
    if actual is None and expected in (None, ""):
        return
    if actual is None or expected in (None, "") or not math.isclose(
            float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{description}: computed {actual}, published {expected}")


def verify(bundle, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    model_records = read_rows(REPORT / "model_scores.csv")
    protocol = json.loads((ROOT / "project/evidence_extension_protocol.json").read_text(encoding="utf-8"))["A2"]
    # One original Snorkel per split and seven routes for each paid condition.
    expected_models = len(protocol["datasets"]) * len(protocol["split_seeds"]) + 7 * protocol["paired_settings"]
    if len(model_records) != expected_models:
        raise ValueError("Published model records contain an incomplete grid")
    pairs = []
    data_digests = {}
    with zipfile.ZipFile(bundle) as package:
        file_names = [r["prediction_sha256"] + ".csv" for r in model_records]
        if len(package.namelist()) != len(set(file_names)) or set(package.namelist()) != set(file_names):
            raise ValueError("Prediction bundle must contain exactly the files named by the published hashes")
        for dataset in protocol["datasets"]:
            path = ROOT / "data" / f"{dataset}.csv"
            data_digests[dataset] = validate_data_manifest(path, dataset)["content"]["csv_sha256"]
            corpus, _ = load_data(path)
            features = feature_frame(corpus)
            for split in protocol["split_seeds"]:
                _, test_indices = grouped_split(features, split)
                test = corpus.iloc[test_indices]
                group = []
                cache = {}
                rows = [r for r in model_records if r["dataset"] == dataset and integral(r["split_seed"]) == split]
                base = [r for r in rows if r["representation"] == "snorkel" and r["method"] == "original"]
                if len(base) != 1 or base[0]["budget"] != "0" or base[0]["seed"]:
                    raise ValueError("Missing or duplicated original-rule baseline")
                for row in rows:
                    digest = row["prediction_sha256"]
                    if digest not in cache:
                        cache[digest] = score_saved_csv(package.read(digest + ".csv"), digest, test)
                    actual = cache[digest]
                    for name in actual:
                        if name in row:
                            compare_number(actual[name], row[name], f"{dataset}/{split}/{digest}/{name}")
                    group.append({**row, **actual, "split_seed": split, "budget": integral(row["budget"]),
                                  "seed": integral(row["seed"]) if row["seed"] else None,
                                  "query_count": integral(row["query_count"])})
                split_pairs, _ = pair_conditions(group)
                pairs.extend(split_pairs)

    published = read_rows(REPORT / "paired_changes.csv")
    by_key = {tuple(str(p[k]) for k in PAIR_KEYS): p for p in pairs}
    wanted = {tuple(p[k] for k in PAIR_KEYS) for p in published}
    if len(published) != len(wanted) or set(by_key) != wanted or len(by_key) != len(pairs):
        raise ValueError("Reconstructed pair IDs differ from the published paired table")
    for row in published:
        actual = by_key[tuple(row[k] for k in PAIR_KEYS)]
        for name, value in row.items():
            if name not in PAIR_KEYS:
                compare_number(actual[name], value, f"paired {name}")
    scores, directions = pool_conditions(pairs)
    with bundle.open("rb") as stream:
        bundle_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    status = {"status": "passed", "scored_model_records": len(model_records), "recomputed_pairs": len(pairs),
              "distinct_prediction_files": len(set(file_names)), "prepared_data_sha256": data_digests,
              "predictions_bundle_sha256": bundle_digest,
              "metrics_source": "Published predictions re-scored against full held-out labels; no model refitting."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "verified"
        staged.mkdir()
        write_csv(staged / "paired_changes.csv", pairs)
        write_csv(staged / "scores_by_budget.csv", scores)
        write_csv(staged / "repair_direction_counts.csv", directions)
        (staged / "verification.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    print(f"Verified {len(model_records)} test predictions and {len(pairs)} paired conditions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-bundle", type=Path, help="Package the original model files into a new ZIP")
    mode.add_argument("--output", type=Path, help="Write freshly scored tables into a new folder")
    parser.add_argument("--bundle", type=Path, default=ROOT / "RuleCleaner_test_predictions.zip")
    args = parser.parse_args()
    if args.build_bundle:
        build_bundle(args.build_bundle, read_rows(REPORT / "model_scores.csv"))
    else:
        verify(args.bundle, repo_path(args.output))


if __name__ == "__main__":
    main()
