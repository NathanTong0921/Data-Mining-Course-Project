"""Count untruncated MiniLM input tokens on the saved train/test texts."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

from project.encode_minilm import ASSET_SHA256, MAX_LENGTH, MODEL_ID, REVISION, file_hash, split_texts
from project.portable_paths import repo_path


def summarize(lengths):
    count = sum(length > MAX_LENGTH for length in lengths)
    return {
        "rows": len(lengths),
        "exceed_256_tokens": count,
        "exceed_256_fraction": count / len(lengths),
        "median_tokens": statistics.median(lengths),
        "mean_tokens": statistics.mean(lengths),
        "max_tokens": max(lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared corpus CSV")
    parser.add_argument("--split", type=Path, required=True, help="Matching budget run's split.json")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Pinned MiniLM tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    data, split, tokenizer_path, output = map(repo_path, (args.data, args.split, args.tokenizer, args.output))
    if output.exists():
        parser.error("--output must name a new file")
    tokenizer_bytes = tokenizer_path.read_bytes()
    tokenizer_hash = hashlib.sha256(tokenizer_bytes).hexdigest()
    if tokenizer_hash != ASSET_SHA256["tokenizer.json"]:
        raise ValueError(f"Tokenizer differs from {MODEL_ID}@{REVISION}")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    lengths = {}
    for part, (_, texts) in split_texts(data, split).items():
        lengths[part] = []
        for start in range(0, len(texts), 128):
            encodings = tokenizer.encode_batch(texts[start:start + 128], add_special_tokens=True)
            lengths[part].extend(len(encoding.ids) for encoding in encodings)
    report = {
        "model_id": MODEL_ID, "revision": REVISION, "max_length": MAX_LENGTH,
        "includes_special_tokens": True, "truncation_for_audit": False, "new_label_queries": 0,
        "data_sha256": file_hash(data), "split_sha256": file_hash(split),
        "tokenizer_sha256": tokenizer_hash,
        "partitions": {part: summarize(values) for part, values in lengths.items()},
        "corpus": summarize(lengths["train"] + lengths["test"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f'{report["corpus"]["exceed_256_tokens"]} of {report["corpus"]["rows"]} texts exceed {MAX_LENGTH} tokens.')


if __name__ == "__main__":
    main()
