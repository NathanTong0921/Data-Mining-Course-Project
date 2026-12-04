"""Encode the cleaned texts with frozen all-MiniLM-L6-v2, or measure token lengths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from project.text import clean_text


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MAX_LENGTH = 256


def read_texts(data, split):
    order = json.loads(split.read_text(encoding="utf-8"))
    texts = {}
    with data.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            text = clean_text(row["text"])
            if text is not None:
                texts[row["id"]] = text
    ids = order["train_ids"] + order["test_ids"]
    if len(ids) != len(set(ids)) or set(ids) != set(texts):
        raise ValueError("Split IDs must cover each cleaned input exactly once")
    return {part: (order[part + "_ids"], [texts[i] for i in order[part + "_ids"]])
            for part in ("train", "test")}


def encode(texts, model, tokenizer, device, batch_size):
    import torch
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    matrix = np.empty((len(texts), 384), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in rows], padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1).to(hidden.dtype)
            means = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            matrix[rows] = torch.nn.functional.normalize(means, dim=1).cpu().numpy()
    return matrix


def token_lengths(parts, tokenizer, output):
    per_part = {}
    for name, (_, texts) in parts.items():
        lengths = []
        for start in range(0, len(texts), 128):
            tokens = tokenizer(texts[start:start + 128], truncation=False, padding=False, verbose=False)
            lengths.extend(map(len, tokens.input_ids))
        per_part[name] = lengths
    groups = {**per_part, "corpus": per_part["train"] + per_part["test"]}
    result = {name: {"rows": len(values), "exceed_256_tokens": sum(x > MAX_LENGTH for x in values),
                     "exceed_256_fraction": float(np.mean(np.array(values) > MAX_LENGTH)),
                     "median_tokens": float(np.median(values))}
              for name, values in groups.items()}
    (output / "token_lengths.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Local copy of the pinned Hugging Face snapshot")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lengths-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size")
    from transformers import AutoModel, AutoTokenizer
    parts = read_texts(args.data, args.split)
    model_source = args.model or MODEL_ID
    source_args = ({"local_files_only": True} if args.model else {"revision": REVISION})
    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=True, **source_args)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.lengths_only:
        token_lengths(parts, tokenizer, args.output)
        return
    import torch
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_num_threads(min(8, torch.get_num_threads()))
    started = perf_counter()
    model = AutoModel.from_pretrained(model_source, use_safetensors=True, **source_args).float().to(args.device).eval()
    model.requires_grad_(False)
    records = {}
    for part, (ids, texts) in parts.items():
        vectors = encode(texts, model, tokenizer, args.device, args.batch_size)
        np.save(args.output / (part + ".npy"), vectors, allow_pickle=False)
        text_bytes = json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode()
        records[part] = {"ids": ids, "texts_sha256": hashlib.sha256(text_bytes).hexdigest()}
    manifest = {"model": MODEL_ID, "revision": REVISION if not args.model else None,
                "device": args.device, "seconds": perf_counter() - started, "partitions": records}
    (args.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    main()
