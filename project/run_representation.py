"""Compare two shared text representations on exactly the same v2 supervision."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, source_compatible

import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from project import run_repair_sensitivity as replay
from project.encode_minilm import ASSET_SHA256, list_hash
from project.run_budget_v2 import train_predict_balanced
from project.run_experiments import environment_record, save_json
from project.summarize_budget_v2 import require


PROTOCOL = Path(__file__).with_name("representation_protocol.json")


def comparison_protocol(dataset=None):
    protocol = replay.read_json(PROTOCOL)
    require(protocol["base_protocol_sha256"] == replay.BASE_SHA and
            protocol["representations"] == ["tfidf", "minilm"] and
            protocol["methods"] == ["Weak", *replay.METHODS], "Unexpected comparison protocol")
    if dataset is not None:
        require(dataset in ("sms", "agnews", "imdb"), "Unsupported representation dataset")
        protocol["protocol_version"] = f"2026-11-06-representation-{dataset}-v1"
        protocol["datasets"] = [dataset]
        protocol["model_rows"] = 2 * (1 + len(protocol["seeds"]) * len(protocol["budgets"]) * len(replay.METHODS))
        protocol["evaluation"] = ("Save all predictions and verify every TF-IDF prediction against the source run "
                                  "before scoring. Verify source and feature fingerprints and exact row order. "
                                  "External encoder pretraining overlap is unknown. Label budget excludes "
                                  "pretraining and rule-authoring cost.")
        if dataset == "imdb":
            protocol["base_protocol_sha256"] = replay.sha(PROTOCOL.with_name("budget_protocol_imdb.json"))
    return protocol


def load_vectors(folder, item, spec, fingerprints):
    """Refuse mismatched data, row orders, encoder assets or feature bytes."""
    manifest_path = folder / "manifest.json"
    manifest = replay.read_json(manifest_path)
    fingerprints[repo_relative(manifest_path)] = replay.sha(manifest_path)
    require(manifest["status"] == "completed" and manifest["new_label_queries"] == 0
            and manifest["fine_tuned"] is False and
            source_compatible(PROTOCOL.with_name("encode_minilm.py"), manifest["exporter_sha256"]),
            "Incomplete or incompatible frozen encoder export")
    for key in ("model_id", "revision", "max_length", "pooling", "dimension", "dtype"):
        require(manifest[key] == spec[key], f"Unexpected encoder {key}")
    require(manifest["model_sha256"] == ASSET_SHA256 and
            manifest["model_sha256"]["model.safetensors"] == spec["weights_sha256"],
            "Encoder file hashes differ from the pinned snapshot")
    require(manifest["data_sha256"] == replay.sha(item["data_path"])
            and manifest["split_sha256"] == replay.sha(item["source"] / "split.json"),
            "Encoder inputs differ from v2")
    arrays = []
    for name in ("train", "test"):
        frame, part = item[name], manifest["partitions"][name]
        ids = frame.id.tolist()
        require(part["ids"] == ids and part["ids_sha256"] == list_hash(ids)
                and part["texts_sha256"] == list_hash(frame.text.tolist()),
                f"{name} vector rows differ from v2 IDs or cleaned texts")
        require(part["file"] == f"{name}.npy", "Unexpected feature file name")
        path = folder / part["file"]
        fingerprints[repo_relative(path)] = replay.sha(path)
        require(fingerprints[repo_relative(path)] == part["sha256"], "Embedding checksum mismatch")
        vectors = np.load(path, allow_pickle=False, mmap_mode="r")
        require(list(vectors.shape) == part["shape"] == [len(ids), spec["dimension"]]
                and vectors.dtype == np.float32 and np.isfinite(vectors).all()
                and np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-5),
                "Invalid dense embedding matrix")
        arrays.append(vectors)
    return arrays


def fit_representation(item, representation, matrices, output):
    dataset = item["dataset"]
    x_train, x_test = matrices
    pending = []
    jobs = [(None, 0, "Weak")] + [
        (seed, budget, method) for seed, budget in item["cells"] for method in replay.METHODS]
    for seed, budget, method in jobs:
        cell = item["cells"].get((seed, budget))
        paid = [] if cell is None else cell["paid"]
        gold = {entry["position"]: entry["label"] for entry in paid}
        c_value = 1000 if cell is None else cell["source_selected_C"]
        weak = cell["repaired"] if method == "Repair+Gold" else item["original"]
        prediction, detail = train_predict_balanced(x_train, x_test, weak, gold, method, c_value)
        require(detail["n_gold"] == budget and detail["additional_training_queries"] == 0,
                "Training label count changed")
        folder = output / dataset / representation
        if cell is not None:
            folder = folder / f"seed_{seed}" / f"budget_{budget}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{method.replace('+', '_')}_test_predictions.csv"
        pd.DataFrame({"id": item["test"].id, "prediction": prediction}).to_csv(path, index=False)
        pending.append({**detail, "dataset": dataset, "seed": seed, "budget": budget, "method": method,
                        "representation": representation, "query_count": budget, "source_selected_C": c_value,
                        "paid_ids_sha256": list_hash([entry["id"] for entry in paid]),
                        "repair_status": cell["repair_status"] if method == "Repair+Gold" else None,
                        "prediction_file": path.relative_to(output).as_posix(),
                        "prediction_sha256": replay.sha(path)})
    print(f"{dataset} {representation}: {len(pending)} predictions saved", flush=True)
    return pending


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sms", "agnews", "imdb"))
    for name in ("input", "data", "vectors"):
        parser.add_argument("--" + name, type=Path)
    for dataset in ("sms", "agnews"):
        for name in ("input", "data", "vectors"):
            parser.add_argument(f"--{dataset}-{name}", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    generic = (args.input, args.data, args.vectors)
    legacy = [getattr(args, f"{d}_{n}") for d in ("sms", "agnews") for n in ("input", "data", "vectors")]
    if args.dataset:
        if not all(generic) or any(legacy):
            parser.error("--dataset requires --input, --data and --vectors without dataset-prefixed arguments")
        paths = {args.dataset: dict(zip(("input", "data", "vectors"), generic))}
    else:
        if any(generic) or not all(legacy):
            parser.error("Supply --dataset and its paths, or all legacy --sms-* and --agnews-* paths")
        paths = {d: {n: getattr(args, f"{d}_{n}") for n in ("input", "data", "vectors")}
                 for d in ("sms", "agnews")}
    protocol = comparison_protocol(args.dataset)
    output = repo_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    save_json(output / "status.json", {"status": "running", "started_utc": replay.utc()})
    try:
        if args.dataset is None:
            shutil.copyfile(PROTOCOL, output / "protocol_snapshot.json")
        else:
            save_json(output / "protocol_snapshot.json", protocol)
        prepared = {d: replay.prepare_dataset(d, paths[d]["input"], paths[d]["data"], protocol)
                    for d in protocol["datasets"]}
        first = next(iter(prepared.values()))
        require(all(item["config"]["source_sha256"] == first["config"]["source_sha256"]
                    for item in prepared.values()),
                "Different v2 source implementations")
        inputs = {p: h for item in prepared.values() for p, h in item["input_sha256"].items()}
        historical_sources = dict(first["config"]["source_sha256"])
        require(all(source_compatible(p, h) for p, h in historical_sources.items()), "Unknown historical source change")
        sources = {p: replay.sha(repo_path(p)) for p in historical_sources}
        for path in (PROTOCOL, Path(__file__), Path(replay.__file__), PROTOCOL.with_name("encode_minilm.py"),
                     PROTOCOL.with_name("summarize_budget_v2.py")):
            sources[path.relative_to(replay.ROOT).as_posix()] = replay.sha(path)
        dense = {d: load_vectors(repo_path(paths[d]["vectors"]), item,
                                 protocol["encoder"], inputs) for d, item in prepared.items()}
        save_json(output / "config.json", {"protocol": protocol, "source_sha256": sources, "input_sha256": inputs,
                  "source_paths": {d: repo_relative(i["source"]) for d, i in prepared.items()},
                  "data_paths": {d: repo_relative(i["data_path"]) for d, i in prepared.items()},
                  "historical_source_sha256": historical_sources,
                  "arguments": vars(args), "environment": environment_record(), "new_label_queries": 0,
                  "rule_refits": 0, "label_model_refits": 0, "new_C_selections": 0})
        pending = []
        for dataset, item in prepared.items():
            settings = item["config"]["protocol"]["features"]
            word = TfidfVectorizer(ngram_range=tuple(settings["tfidf_ngrams"]), lowercase=False,
                                   min_df=settings["tfidf_min_df"], max_features=settings["tfidf_max_features"],
                                   sublinear_tf=settings["tfidf_sublinear_tf"])
            matrices = word.fit_transform(item["train"].text), word.transform(item["test"].text)
            pending.extend(fit_representation(item, "tfidf", matrices, output))
            pending.extend(fit_representation(item, "minilm", dense[dataset], output))
        save_json(output / "predictions_manifest.json", pending)
        parity = replay.verify_parity([r for r in pending if r["representation"] == "tfidf"], prepared, output)
        rows = replay.evaluate(pending, prepared, protocol, output)
        for path, digest in inputs.items():
            require(replay.sha(path) == digest, f"Source input changed: {path}")
        for path, digest in sources.items():
            require(replay.sha(replay.ROOT / path) == digest, f"Source code changed: {path}")
        save_json(output / "results.json", rows)
        save_json(output / "status.json", {"status": "completed", "result_rows": len(rows),
                  "elapsed_seconds": time.perf_counter() - started, "completed_utc": replay.utc(),
                  "new_label_queries": 0, "v2_prediction_parities": len(parity)})
        return rows
    except BaseException as exc:
        save_json(output / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
