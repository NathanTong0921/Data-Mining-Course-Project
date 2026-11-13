"""Replay trusted local rule artifacts and predict with train-fitted Snorkel on held-out text.

This step takes no evaluation labels. Scoring is a separate operation after all fits.
"""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, source_compatible

import argparse
import hashlib
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from project import run_budget_v2 as v2
from project import run_split_budget as resplit
from project.adapter import apply_rules, build_rules
from project.classifier_stability import read_paid_prefix, validate_saved_query_prefix
from project.encode_minilm import file_hash, list_hash, split_texts
from project.repair_worker import tree_fingerprint
from project.run_experiments import LABEL_MODEL_SEED, environment_record, grouped_split, save_json
from project.summarize_budget_v2 import Inputs, require


def feature_partitions(data_path, source, split, config):
    parts = split_texts(data_path, source / "split.json")
    ordered = [r["id"] for r in split["records"]]
    texts = {sid: text for ids, values in parts.values() for sid, text in zip(ids, values, strict=True)}
    # The original loader assigned cid *after* cleaning and *before* splitting the corpus.
    corpus = pd.DataFrame({"id": ordered, "cid": range(len(ordered)), "text": [texts[sid] for sid in ordered]})
    encoded = corpus[["id", "text"]].to_json(orient="records", force_ascii=False).encode("utf-8")
    require(hashlib.sha256(encoded).hexdigest() == config["data"]["cleaned_id_text_sha256"],
            "Cleaned corpus order differs from the budget run")
    frames = {}
    for part, positions in zip(("train", "test"), grouped_split(corpus, split["split_seed"]), strict=True):
        frames[part] = corpus.iloc[positions].reset_index(drop=True)
        require(frames[part].id.tolist() == split[part + "_ids"], f"Grouped {part} IDs differ")
    return frames


def hard_labels(model, matrix):
    covered = np.any(matrix != -1, axis=1)
    prediction = np.full(len(matrix), -1, dtype=int)
    if model is not None and covered.any():
        probabilities = model.predict_proba(L=matrix)
        require(probabilities.shape == (len(matrix), 2) and np.isfinite(probabilities).all(),
                "Invalid Snorkel probabilities")
        prediction[covered] = np.argmax(probabilities[covered], axis=1)
    return prediction


def refit_training_model(matrix, expected, epochs):
    from snorkel.labeling.model import LabelModel

    model = None
    if np.any(matrix != -1):
        model = LabelModel(cardinality=2, verbose=False, device="cpu")
        # Mirror run_experiments.fit_weak_labels, including all-abstaining training rows.
        model.fit(L_train=matrix, n_epochs=epochs, seed=LABEL_MODEL_SEED, log_freq=epochs)
    require(np.array_equal(hard_labels(model, matrix), expected),
            "Refitted Snorkel training predictions differ from main-experiment weak labels")
    return model


def predict_cell(source, output, frames, hashes, dataset, split_seed, seed, budget, paid_ids,
                 rules, status, epochs):
    is_original = seed is None
    relative_dir = Path() if is_original else Path(f"seed_{seed}/budget_{budget}")
    method = "original" if is_original else "repaired"
    train, test = frames["train"], frames["test"]
    cache = source / relative_dir / ("train_baseline_labels.npz" if is_original else "train_repaired_labels.npz")
    hashes[repo_relative(cache)] = file_hash(cache)
    with np.load(cache, allow_pickle=False) as saved:
        require(saved["ids"].tolist() == train.id.tolist(), "Cached training ID order differs")
        matrix = saved["lf_matrix"].astype(int)
        labels = saved["weak_labels"]
    require(np.array_equal(matrix, apply_rules(rules, train)), "Training LF matrix differs from saved rules")
    model = refit_training_model(matrix, labels, epochs)
    test_matrix = apply_rules(rules, test)
    prediction = hard_labels(model, test_matrix.astype(int))
    folder = output / relative_dir
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{method}_test_predictions.csv"
    pd.DataFrame({"id": test.id, "prediction": prediction}).to_csv(path, index=False)
    lf_path = folder / f"{method}_test_lfs.npz"
    np.savez_compressed(lf_path, ids=test.id.to_numpy(dtype=str), lf_matrix=test_matrix, weak_labels=prediction)
    print(f"{dataset} split={split_seed} seed={seed} budget={budget}: training parity OK", flush=True)
    return {"dataset": dataset, "split_seed": split_seed, "seed": seed, "budget": budget,
            "method": method, "query_count": budget, "paid_ids_sha256": list_hash(paid_ids),
            "repair_status": status, "train_lf_parity": True, "train_label_parity": True,
            "tree_sha256": tree_fingerprint(rules)["sha256"], "train_rows": len(train),
            "test_rows": len(test), "n_lfs": len(rules), "fit_status": "fitted" if model else "no_training_coverage",
            "prediction_file": path.relative_to(output).as_posix(), "prediction_sha256": file_hash(path),
            "test_lf_file": lf_path.relative_to(output).as_posix(), "test_lf_sha256": file_hash(lf_path)}


def run(source, data, output):
    files = Inputs(source)
    config, status = files.read("config.json"), files.read("status.json")
    split = files.read("split.json")
    dataset, split_seed = config["arguments"]["dataset"], split["split_seed"]
    require(split_seed in (20261012, resplit.SPLIT_SEED) and dataset in ("sms", "agnews", "imdb")
            and (dataset != "imdb" or split_seed == 20261012),
            "Unexpected dataset or split")
    protocol = v2.load_protocol(dataset) if split_seed == 20261012 else resplit.split_protocol()
    require(files.read("protocol_snapshot.json") == config["protocol"] == protocol and
            status["status"] == "completed" and status["result_rows"] == 37 and
            config["arguments"]["budgets"] == resplit.BUDGETS and config["arguments"]["seeds"] == resplit.SEEDS
            and config["runtime_overrides"] == resplit.SETTINGS, "Expected a completed full budget run")
    manifest = v2.validate_data_manifest(data, dataset)
    require(manifest["content"] == config["data_manifest"]["content"], "Different author data")
    hashes = {repo_relative(data): manifest["content"]["csv_sha256"], repo_relative(manifest["path"]): manifest["sha256"]}
    historical_sources = dict(config["source_sha256"])
    require(all(source_compatible(p, h) for p, h in historical_sources.items()), "Unknown historical source change")
    source_hashes = {p: file_hash(repo_path(p)) for p in historical_sources}
    for path in (Path(__file__), Path(__file__).with_name("encode_minilm.py"),
                 Path(__file__).with_name("summarize_budget_v2.py"),
                 Path(__file__).with_name("run_split_budget.py")):
        key = path.relative_to(v2.ROOT).as_posix()
        source_hashes.setdefault(key, file_hash(path))
    for key, digest in source_hashes.items():
        require(source_compatible(key, digest), f"Source code differs: {key}")
    frames = feature_partitions(data, source, split, config)
    train_ids = frames["train"].id.tolist()
    original = build_rules(dataset)
    initial_hash = tree_fingerprint(original)["sha256"]
    epochs = protocol["label_model"]["epochs"]
    rows = [predict_cell(source, output, frames, hashes, dataset, split_seed, None, 0, [],
                         original, None, epochs)]
    for seed in resplit.SEEDS:
        seed_dir = Path(f"seed_{seed}")
        order = files.read(seed_dir / "query_order.json")["ids"]
        validate_saved_query_prefix(order, train_ids, max(resplit.BUDGETS), seed)
        ledger = source / seed_dir / "query_ledger.jsonl"
        hashes[repo_relative(ledger)] = file_hash(ledger)
        for budget in resplit.BUDGETS:
            cell = seed_dir / f"budget_{budget}"
            paid = read_paid_prefix(ledger, budget, train_ids, expected_order=order[:budget])
            require(files.read(cell / "paid_prefix.json")["entries"] == paid, "Wrong paid prefix")
            repair = files.read(cell / "repair.json")["repair"]
            require((repair["dataset"], repair["seed"], repair["query_count"], repair["queried_ids"]) ==
                    (dataset, seed, budget, order[:budget]), "Different feedback used by the repair")
            artifacts = cell / "repair_execution"
            require(files.read(artifacts / "initial_tree_fingerprint.json")["sha256"] == initial_hash,
                    "Original rules changed between cells")
            tree_path = source / artifacts / "effective_rules.pkl"
            hashes[repo_relative(tree_path)] = file_hash(tree_path)
            with tree_path.open("rb") as handle:
                rules = pickle.load(handle)
            require(tree_fingerprint(rules)["sha256"] == repair["effective_tree_sha256"],
                    "Saved rules differ from the main-experiment repair")
            rows.append(predict_cell(source, output, frames, hashes, dataset, split_seed, seed, budget,
                                     order[:budget], rules, repair["status"], epochs))
    hashes.update({repo_relative(source / name): value for name, value in files.hashes.items()})
    for key, digest in hashes.items():
        require(file_hash(repo_path(key)) == digest, f"Experiment input changed: {key}")
    for key, digest in source_hashes.items():
        require(source_compatible(key, digest), f"Implementation changed: {key}")
    save_json(output / "predictions_manifest.json", rows)
    save_json(output / "config.json", {"protocol_version": "2026-11-04-snorkel-holdout-v1",
              "source_path": repo_relative(source), "data_path": repo_relative(data), "dataset": dataset, "split_seed": split_seed,
              "label_model": protocol["label_model"], "source_sha256": source_hashes, "input_sha256": hashes,
              "new_label_queries": 0, "rule_refits": 0, "test_used_for_fitting": False,
              "train_id_sha256": list_hash(train_ids), "test_id_sha256": list_hash(frames["test"].id.tolist()),
              "environment": environment_record()})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    source, data, output = (repo_path(p) for p in (args.source, args.data, args.output))
    require(not output.is_relative_to(source), "Use a new directory outside the source run")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    save_json(output / "status.json", {"status": "running"})
    try:
        import torch
        torch.set_num_threads(2)
        rows = run(source, data, output)
        save_json(output / "status.json", {"status": "completed", "model_rows": len(rows),
                  "elapsed_seconds": time.perf_counter() - started})
    except BaseException as exc:
        save_json(output / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
