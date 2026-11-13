"""Export frozen, local MiniLM features in the saved v2 split order."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import time
from pathlib import Path

import numpy as np


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
DIMENSION = 384
MAX_LENGTH = 256
# SHA256 of files from the pinned Hugging Face revision.
ASSET_SHA256 = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
}


def file_hash(path):
    digest = hashlib.sha256()
    with repo_path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_hash(values):
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def clean_text(text):
    # Same literal-space test as the v2 author cleaner, including empty fields.
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9\s\.,!?;:'\"]", " ", text)
    return None if len(text.lower().strip().split(" ")) <= 2 else text.lower()


def split_texts(path, split_path):
    split = json.loads(split_path.read_text(encoding="utf-8"))
    ids = {key: split[f"{key}_ids"] for key in ("train", "test")}
    all_ids = ids["train"] + ids["test"]
    records = {row["id"]: row for row in split["records"]}
    if (not all(ids.values()) or len(set(all_ids)) != len(all_ids)
            or len(records) != len(split["records"]) or set(all_ids) != set(records)):
        raise ValueError("Expected nonempty, disjoint, unique split IDs covering all saved records")
    texts, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        id_col, text_col = header.index("id"), header.index("text")
        for row in reader:
            sample_id, raw = row[id_col], row[text_col]
            if not sample_id or sample_id in seen:
                raise ValueError("Missing or duplicate source ID")
            seen.add(sample_id)
            text = clean_text(raw)
            if text is None:
                continue
            record = records.get(sample_id)
            if (not record or record["raw_text_sha256"] != hashlib.sha256(raw.encode()).hexdigest()
                    or record["clean_text_sha256"] != hashlib.sha256(text.encode()).hexdigest()):
                raise ValueError(f"Split record disagrees with source text: {sample_id}")
            texts[sample_id] = text
    if set(texts) != set(records):
        raise ValueError("Cleaned corpus differs from split")
    parts = {}
    for part, order in ids.items():
        if any(records[key]["partition"] != part for key in order):
            raise ValueError(f"Saved partition disagrees with {part} IDs")
        parts[part] = (order, [texts[key] for key in order])
    if set(parts["train"][1]) & set(parts["test"][1]):
        raise ValueError("Cleaned text overlaps train and test")
    return parts


def verify_snapshot(path):
    actual = {name: file_hash(path / name) for name in ASSET_SHA256}
    if actual != ASSET_SHA256:
        raise ValueError(f"Model files differ from {MODEL_ID}@{REVISION}")
    if any((path / name).exists() for name in ("added_tokens.json", "adapter_config.json")):
        raise ValueError("Unexpected tokenizer extension or model adapter")
    return actual


def encode_partition(texts, path, tokenizer, model, device, batch_size, torch):
    matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(texts), DIMENSION))
    indices = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            encoded = tokenizer([texts[i] for i in batch], padding=True, truncation=True,
                                max_length=MAX_LENGTH, return_tensors="pt").to(device)
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            embeddings = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            if (embeddings.dtype != np.float32 or embeddings.shape != (len(batch), DIMENSION)
                    or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5, rtol=0)):
                raise ValueError("Encoder produced invalid embeddings")
            matrix[batch] = embeddings
            if (start // batch_size + 1) % 100 == 0:
                print(f"{path.stem}: {start + len(batch)}/{len(texts)} rows", flush=True)
    matrix.flush()
    del matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    for key in ("data", "split", "model", "output"):
        setattr(args, key, repo_path(getattr(args, key)))
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")
    started = time.perf_counter()
    model_path = args.model.resolve(strict=True)
    assets = verify_snapshot(model_path)
    parts = split_texts(args.data, args.split)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_num_threads(min(8, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
                                              use_fast=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True).float().to(args.device).eval()
    model.requires_grad_(False)
    args.output.mkdir(parents=True)
    partitions = {}
    for name, (ids, texts) in parts.items():
        path = args.output / (name + ".npy")
        encode_partition(texts, path, tokenizer, model, args.device, args.batch_size, torch)
        partitions[name] = {"ids": ids, "ids_sha256": list_hash(ids), "texts_sha256": list_hash(texts),
                            "shape": [len(ids), DIMENSION], "file": path.name, "sha256": file_hash(path)}
        print(f"Saved {name}: {len(ids)} x {DIMENSION}", flush=True)
    manifest = {"status": "completed", "model_id": MODEL_ID, "revision": REVISION, "model_sha256": assets,
                "dimension": DIMENSION, "max_length": MAX_LENGTH, "pooling": "attention_mask_mean_l2",
                "dtype": "float32", "device": args.device, "batch_size": args.batch_size,
                "data_sha256": file_hash(args.data), "split_sha256": file_hash(args.split),
                "exporter_sha256": file_hash(__file__), "partitions": partitions,
                "new_label_queries": 0, "fine_tuned": False, "seconds": time.perf_counter() - started,
                "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": str(torch.__version__), "transformers": transformers.__version__,
                            "cuda": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
                            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None}}
    temporary = args.output / "manifest.partial.json"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output / "manifest.json")


if __name__ == "__main__":
    main()
