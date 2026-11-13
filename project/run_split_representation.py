"""Fit the frozen MiniLM comparison using supervision generated on the second split."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from project import run_repair_sensitivity as replay
from project import run_representation as rep
from project import run_split_budget as split_run
from project.classifier_stability import read_paid_prefix, validate_saved_query_prefix
from project.encode_minilm import list_hash, split_texts
from project.replay_class_balanced import cache_labels
from project.run_budget_v2 import validate_data_manifest
from project.run_experiments import environment_record, save_json
from project.summarize_budget_v2 import Inputs, require


DATASETS = ("sms", "agnews")


def feature_frames(data_path, split_path):
    # Verifies per-ID raw/cleaned text hashes, complete partitions and group disjointness.
    return {part: pd.DataFrame({"id": ids, "text": texts})
            for part, (ids, texts) in split_texts(data_path, split_path).items()}


def reindex_vectors(old_frames, matrices, new_frames):
    """Match frozen vectors by ID and text even when a row changes partition."""
    old = pd.concat([old_frames[p] for p in ("train", "test")], ignore_index=True)
    new = pd.concat([new_frames[p] for p in ("train", "test")], ignore_index=True)
    require(old.id.is_unique and new.id.is_unique and set(old.id) == set(new.id),
            "Duplicate, missing or unexpected ID in vector remap")
    source = old.set_index("id")
    require(source.loc[new.id, "text"].tolist() == new.text.tolist(),
            "Same ID refers to different cleaned text")
    require(all(m.shape[0] == len(old_frames[p]) for m, p in zip(matrices, ("train", "test"), strict=True)),
            "Source vectors differ in length from their partitions")
    rows = np.concatenate(matrices)
    return [rows[source.index.get_indexer(new_frames[p].id)] for p in ("train", "test")]


def load_current(dataset, folder, data_path, old_folder, inputs):
    """Open only frozen settings, training caches and paid labels from the new split."""
    files = Inputs(folder)
    config = files.read("config.json")
    source_protocol = split_run.split_protocol()
    require(config["protocol_version"] == split_run.VERSION
            and files.read("protocol_snapshot.json") == config["protocol"] == source_protocol,
            "Unexpected second-split budget protocol")
    status = files.read("status.json")
    require(status["status"] == "completed" and status["result_rows"] == 37
            and status["split_seed"] == split_run.SPLIT_SEED, "Incomplete second-split grid")
    args = config["arguments"]
    require(args["dataset"] == dataset and args["budgets"] == split_run.BUDGETS and args["seeds"] == split_run.SEEDS
            and config["runtime_overrides"] == split_run.SETTINGS and config["development_label_queries"] == 0,
            "Unexpected dataset, query grid or training settings")
    manifest = validate_data_manifest(data_path, dataset)
    require(manifest["content"] == config["data_manifest"]["content"], "Changed author corpus")
    inputs[repo_relative(data_path)] = manifest["content"]["csv_sha256"]
    inputs[repo_relative(manifest["path"])] = manifest["sha256"]
    old_split_path = old_folder / "split.json"
    inputs[repo_relative(old_split_path)] = replay.sha(old_split_path)
    require(config["reference_sha256"]["split.json"] == inputs[repo_relative(old_split_path)],
            "Old split differs from the recorded reference")
    split = files.read("split.json")
    require(files.read("split_overlap.json") == split_run.split_overlap(replay.read_json(old_split_path), split),
            "Old/new partition overlap differs from source")
    frames = feature_frames(data_path, folder / "split.json")
    train_ids = frames["train"].id.tolist()
    baseline_path = folder / "train_baseline_labels.npz"
    inputs[repo_relative(baseline_path)] = replay.sha(baseline_path)
    original, shape = cache_labels(baseline_path, train_ids, with_ids=True)

    cells = {}
    for seed in split_run.SEEDS:
        seed_dir = Path(f"seed_{seed}")
        order = files.read(seed_dir / "query_order.json")["ids"]
        validate_saved_query_prefix(order, train_ids, max(split_run.BUDGETS), seed)
        ledger = folder / seed_dir / "query_ledger.jsonl"
        inputs[repo_relative(ledger)] = replay.sha(ledger)
        for budget in split_run.BUDGETS:
            cell_dir = seed_dir / f"budget_{budget}"
            paid = read_paid_prefix(ledger, budget, train_ids, expected_order=order[:budget])
            require(files.read(cell_dir / "paid_prefix.json")["entries"] == paid, "Paid prefix differs from ledger")
            c_selection = files.read(cell_dir / "C_selection.json")
            require(c_selection["paid_ids"] == order[:budget] and c_selection["paid_count"] == budget
                    and c_selection["new_label_queries"] == 0
                    and c_selection["selected_C"] in source_protocol["downstream"]["C_candidates"],
                    "Selected C did not use the new paid prefix")
            repair = files.read(cell_dir / "repair.json")["repair"]
            require(repair["queried_ids"] == order[:budget] and repair["dataset"] == dataset
                    and repair["seed"] == seed and repair["query_count"] == budget,
                    "Rule repair identity differs from the new cell")
            cache = folder / cell_dir / "train_repaired_labels.npz"
            inputs[repo_relative(cache)] = replay.sha(cache)
            repaired, _ = cache_labels(cache, train_ids, expected_shape=shape, with_ids=True)
            cells[(seed, budget)] = {"paid": paid, "repaired": repaired, "source_selected_C": c_selection["selected_C"],
                                     "repair_status": repair["status"]}
    inputs.update({repo_relative(folder / p): h for p, h in files.hashes.items()})
    return {**frames, "dataset": dataset, "split": split, "source": folder, "config": config,
            "data_path": data_path, "original": original, "cells": cells}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for d in DATASETS:
        for key in (f"{d}-input", f"old-{d}-input", f"{d}-data"):
            parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True, help="Root of the original frozen MiniLM exports")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = repo_path(args.output)
    sources = {d: repo_path(getattr(args, f"{d}_input")) for d in DATASETS}
    old_sources = {d: repo_path(getattr(args, f"old_{d}_input")) for d in DATASETS}
    data = {d: repo_path(getattr(args, f"{d}_data")) for d in DATASETS}
    for source in (*sources.values(), *old_sources.values(), repo_path(args.vectors)):
        require(not root.is_relative_to(source), "Use a separate output folder")
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    save_json(root / "status.json", {"status": "running", "started_utc": replay.utc()})
    try:
        encoder = replay.read_json(rep.PROTOCOL)["encoder"]
        protocol = {"protocol_version": "2026-11-04-split-minilm-v1", "budget_protocol_version": split_run.VERSION,
                    "split_seed": split_run.SPLIT_SEED, "encoder": encoder, "representation": "minilm",
                    "datasets": list(DATASETS), "budgets": split_run.BUDGETS, "seeds": split_run.SEEDS,
                    "methods": ["Weak", *replay.METHODS], "model_rows": 74,
                    "C_policy": "Use each new TF-IDF paid-CV C, shared across queried arms; Weak C=1000"}
        save_json(root / "protocol_snapshot.json", protocol)
        inputs, prepared, pending, alignment = {}, {}, [], {}
        matrices = {}
        for d in DATASETS:
            current = load_current(d, sources[d], data[d], old_sources[d], inputs)
            prepared[d] = current
            old = feature_frames(data[d], old_sources[d] / "split.json")
            old_item = {**old, "source": old_sources[d], "data_path": data[d]}
            original = rep.load_vectors(repo_path(args.vectors) / d, old_item, encoder, inputs)
            matrices[d] = reindex_vectors(old, original, current)
            alignment[d] = {p: {"rows": len(current[p]), "ordered_ids_sha256": list_hash(current[p].id.tolist()),
                                "ordered_texts_sha256": list_hash(current[p].text.tolist())} for p in ("train", "test")}
        historical_sources = prepared["sms"]["config"]["source_sha256"].copy()
        require(historical_sources == prepared["agnews"]["config"]["source_sha256"], "Mixed budget implementations")
        require(all(source_compatible(p, h) for p, h in historical_sources.items()), "Unknown historical source change")
        source_hashes = {p: replay.sha(repo_path(p)) for p in historical_sources}
        for filename in ("run_split_representation.py", "run_representation.py", "encode_minilm.py",
                         "run_repair_sensitivity.py", "summarize_budget_v2.py", rep.PROTOCOL.name):
            rel = f"project/{filename}"
            source_hashes[rel] = replay.sha(replay.ROOT / rel)
        for rel, digest in source_hashes.items():
            require(replay.sha(replay.ROOT / rel) == digest, f"Source changed: {rel}")
        save_json(root / "config.json", {"protocol": protocol, "outer_split_seed": split_run.SPLIT_SEED,
                  "source_paths": {d: repo_relative(p) for d, p in sources.items()}, "data_paths": {d: repo_relative(p) for d, p in data.items()}, "input_sha256": inputs, "source_sha256": source_hashes,
                  "arguments": vars(args), "environment": environment_record(), "new_label_queries": 0,
                  "rule_refits": 0, "label_model_refits": 0, "new_C_selections": 0, "vector_alignment": alignment})
        for d in DATASETS:
            pending.extend(rep.fit_representation(prepared[d], "minilm", matrices[d], root))
        save_json(root / "predictions_manifest.json", pending)
        rows = replay.evaluate(pending, prepared, protocol, root)
        for path, digest in inputs.items():
            require(replay.sha(path) == digest, f"Source input changed: {path}")
        for rel, digest in source_hashes.items():
            require(replay.sha(replay.ROOT / rel) == digest, f"Source changed: {rel}")
        save_json(root / "results.json", rows)
        save_json(root / "status.json", {"status": "completed", "result_rows": len(rows), "new_label_queries": 0,
                  "split_seed": split_run.SPLIT_SEED, "elapsed_seconds": time.perf_counter() - started,
                  "completed_utc": replay.utc()})
        return rows
    except BaseException as exc:
        save_json(root / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
