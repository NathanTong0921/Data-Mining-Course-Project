"""Re-score a completed single-dataset representation and Snorkel comparison."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path

import argparse
from pathlib import Path
import statistics

from project import run_repair_sensitivity as replay
from project.encode_minilm import list_hash
from project.summarize_budget_v2 import require, validate_run
from project.summarize_snorkel_holdout import binary_metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "representation", "snorkel", "data", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    source, representation, snorkel, data, output = (
        repo_path(getattr(args, name))
        for name in ("source", "representation", "snorkel", "data", "output"))
    checked = validate_run(source, [20, 50, 100, 150], [1, 2, 3])
    dataset = checked["dataset"]
    split = replay.read_json(source / "split.json")
    ids = split["test_ids"]
    roots = {"lr": representation, "snorkel": snorkel}
    manifests = {}
    fingerprints = {}
    for kind, root in roots.items():
        config = replay.read_json(root / "config.json")
        status = replay.read_json(root / "status.json")
        require(status["status"] == "completed",
                f"Incomplete {kind} run")
        require(config["new_label_queries"] == 0, "Unexpected additional queries")
        if kind == "lr":
            require(status["result_rows"] == 74
                    and config["protocol"] == replay.read_json(root / "protocol_snapshot.json"),
                    "Incomplete LR results or changed protocol")
            fingerprints[repo_relative(root / "protocol_snapshot.json")] = replay.sha(root / "protocol_snapshot.json")
        else:
            require(status["model_rows"] == 13 and config["test_id_sha256"] == list_hash(ids)
                    and config["test_used_for_fitting"] is False, "Changed Snorkel test boundary")
        source_path = (config["source_paths"][dataset] if kind == "lr" else config["source_path"])
        data_path = (config["data_paths"][dataset] if kind == "lr" else config["data_path"])
        require(repo_path(source_path) == source and repo_path(data_path) == data,
                "Models came from different source runs or data")
        for path, digest in config["input_sha256"].items():
            require(replay.sha(path) == digest, f"Changed input {path}")
            fingerprints[repo_relative(path)] = digest
        manifests[kind] = replay.read_json(root / "predictions_manifest.json")
        for name in ("config.json", "status.json", "predictions_manifest.json"):
            fingerprints[repo_relative(root / name)] = replay.sha(root / name)
    expected_cells = {(s, b) for s in (1, 2, 3) for b in (20, 50, 100, 150)}
    lr_expected = {(None, 0, "Weak", r) for r in ("tfidf", "minilm")}
    lr_expected |= {(s, b, m, r) for s, b in expected_cells
                    for m in replay.METHODS for r in ("tfidf", "minilm")}
    sn_expected = {(None, 0, "original")} | {(s, b, "repaired") for s, b in expected_cells}
    predictions = {}
    for kind, root in roots.items():
        seen = set()
        for row in manifests[kind]:
            require(row["dataset"] == dataset, "Unexpected dataset")
            key = (row["seed"], row["budget"], row["method"])
            if kind == "lr":
                key += (row["representation"],)
            else:
                require(row["test_rows"] == len(ids) and row["train_rows"] == split["train_rows"]
                        and row["train_lf_parity"] and row["train_label_parity"],
                        "Unverified training replay or different sample counts")
            require(key not in seen, "Duplicate prediction cell")
            seen.add(key)
            path = artifact_path(row["prediction_file"], root)
            require(replay.sha(path) == row["prediction_sha256"], "Prediction hash mismatch")
            fingerprints[repo_relative(path)] = row["prediction_sha256"]
            predictions[(kind, *key)] = replay.prediction_values(path, ids)
            paid = []
            if row["budget"]:
                folder = source / f"seed_{row['seed']}" / f"budget_{row['budget']}"
                paid = [x["id"] for x in replay.read_json(folder / "paid_prefix.json")["entries"]]
            require(row["query_count"] == len(paid) == row["budget"]
                    and row["paid_ids_sha256"] == list_hash(paid), "Unmatched paid labels")
        require(seen == (lr_expected if kind == "lr" else sn_expected), "Incomplete prediction grid")
    # Only open held-out truth after every expected saved prediction is verified.
    truth = replay.read_test_truth(data, ids)
    metrics = {key: binary_metrics(truth, values) for key, values in predictions.items()}
    results_path = representation / "results.json"
    fingerprints[repo_relative(results_path)] = replay.sha(results_path)
    seen_results = set()
    for row in replay.read_json(results_path):
        key = ("lr", row["seed"], row["budget"], row["method"], row["representation"])
        require(row["dataset"] == dataset and key[1:] in lr_expected and key not in seen_results,
                "Unexpected or duplicate LR result")
        seen_results.add(key)
        require(abs(metrics[key]["macro_f1"] - row["macro_f1"]) < 1e-12,
                "Independent score differs from saved LR result")
    require({key[1:] for key in seen_results} == lr_expected, "Incomplete LR saved score grid")
    paired = []
    for seed, budget in sorted(expected_cells):
        row = {"dataset": dataset, "split_seed": split["split_seed"], "seed": seed, "budget": budget}
        before = metrics[("snorkel", None, 0, "original")]
        after = metrics[("snorkel", seed, budget, "repaired")]
        for metric in ("macro_f1", "coverage", "global_accuracy", "recall_class_1"):
            row[f"snorkel_original_{metric}"] = before[metric]
            row[f"snorkel_repaired_{metric}"] = after[metric]
            row[f"snorkel_delta_{metric}"] = after[metric] - before[metric]
        for rep in ("tfidf", "minilm"):
            for label, method in (("direct", "Direct"), ("original", "Weak+Gold"), ("repaired", "Repair+Gold")):
                row[f"{rep}_{label}_macro_f1"] = metrics[("lr", seed, budget, method, rep)]["macro_f1"]
            row[f"{rep}_delta_macro_f1"] = row[f"{rep}_repaired_macro_f1"] - row[f"{rep}_original_macro_f1"]
        paired.append(row)
    summary = []
    for budget in (20, 50, 100, 150):
        subset = [r for r in paired if r["budget"] == budget]
        row = {"dataset": dataset, "split_seed": split["split_seed"], "budget": budget, "query_seeds": 3}
        for field in sorted(subset[0].keys() - {"dataset", "split_seed", "seed", "budget"}):
            values = [r[field] for r in subset]
            row[field + "_mean"] = statistics.mean(values)
            row[field + "_sd"] = statistics.stdev(values)
        summary.append(row)
    for path, digest in fingerprints.items():
        require(replay.sha(path) == digest, f"Changed input during scoring {path}")
    output.mkdir(parents=True, exist_ok=False)
    replay.write_csv(output / "paired_changes.csv", paired)
    replay.write_csv(output / "summary_by_budget.csv", summary)
    replay.save_json(output / "verification.json", {
        "status": "passed", "dataset": dataset, "test_rows": len(ids),
        "lr_predictions": len(lr_expected), "snorkel_predictions": len(sn_expected),
        "paid_prefixes": len(expected_cells), "new_label_queries": 0,
        "source_path": repo_relative(source), "input_sha256": fingerprints,
        "scorer_sha256": replay.sha(__file__)})
    print(f"Verified {len(predictions)} predictions and {len(paired)} matched comparisons.", flush=True)


if __name__ == "__main__":
    main()
