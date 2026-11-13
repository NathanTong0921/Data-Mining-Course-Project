"""Prepare the pinned datasets released with RuleCleaner (Zenodo 15589178).

Source content, labels and CSV row order are preserved. The experiment runner
applies the author's cleaner and creates its own held-out budget-experiment split.
The published CSV order is not asserted to be the historical SQL query order.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import urllib.request
import uuid
import zlib
from project.portable_paths import repo_path, repo_relative


ROOT = Path(__file__).resolve().parents[1]
RECORD_URL = "https://zenodo.org/records/15589178"
ARCHIVE_URL = "https://zenodo.org/api/records/15589178/files/RuleCleanerDatasets.zip/content"
ARCHIVE_SIZE = 206452780
ARCHIVE_MD5 = "ba1b88ee3f6f3d130f66dd8f5cbee911"
# Fixed member metadata from the archive's ZIP central directory. SHA256 also
# validates offline inputs and protects against silent upstream replacement.
AUTHOR_DATASETS = {
    "agnews": {
        "name": "AG News, Business/Sci-Tech subset",
        "member": "RuleCleanerDatasets/agnews.csv",
        "header_offset": 14844655, "compressed_size": 5313352,
        "size": 15647008, "crc32": 2001592482,
        "sha256": "15ed8e2e98e34748f7e781d939768139ea37d7de249bdfae675183ab41c523da",
        "rows": 60000, "class_counts": {0: 30000, 1: 30000},
        "labels": {"Technology": 0, "Business": 1},
    },
    "sms": {
        "name": "SMS Spam Collection",
        "member": "RuleCleanerDatasets/spam.csv",
        "header_offset": 206238015, "compressed_size": 211962,
        "size": 520965, "crc32": 1886712493,
        "sha256": "5315ff49031a0cd45722972da30d42d73c37f37fd2d9e67500d240a21240a377",
        "rows": 5572, "class_counts": {0: 4825, 1: 747},
        "labels": {"ham": 0, "spam": 1},
    },
    "imdb": {
        "name": "IMDb movie review sentiment",
        "member": "RuleCleanerDatasets/imdb.csv",
        "header_offset": 163526521, "compressed_size": 24633256,
        "size": 65093960, "crc32": 3052528477,
        "sha256": "e8cc36cdeb7e8343d8c8e73cd393765b60b4e6e89008d4ca912fa0c24bd9066b",
        "rows": 50000, "class_counts": {0: 25000, 1: 25000},
        "labels": {"negative": 0, "positive": 1},
    },
}


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "RuleCleaner-course-project/2.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def fetch_range(start: int, end: int) -> bytes:
    """Fetch an inclusive, bounded archive range; reject a full-body fallback."""
    if not 0 <= start <= end < ARCHIVE_SIZE:
        raise ValueError("Archive byte range is out of bounds")
    expected_size = end - start + 1
    expected_header = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
    request = urllib.request.Request(ARCHIVE_URL, headers={
        "User-Agent": "RuleCleaner-course-project/2.0",
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
    })
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected_header:
            raise ValueError("Server did not return the exact requested ZIP byte range")
        payload = response.read(expected_size + 1)
    if len(payload) != expected_size:
        raise ValueError("Incomplete or oversized ZIP byte range")
    return payload


def validate_source(payload: bytes, spec: dict) -> None:
    if (len(payload) != spec["size"] or zlib.crc32(payload) != spec["crc32"]
            or sha256(payload) != spec["sha256"]):
        raise ValueError("Author CSV differs from the pinned size, CRC32 or SHA256")


def download_author_csv(spec: dict) -> bytes:
    """Retrieve only one fixed ZIP member, then verify its uncompressed bytes."""
    offset = spec["header_offset"]
    header = fetch_range(offset, offset + 29)
    signature, _, flags, compression, _, _, _, _, _, name_size, extra_size = struct.unpack(
        "<4s5H3I2H", header)
    if signature != b"PK\x03\x04" or flags & 1 or compression != 8:
        raise ValueError("Unexpected or encrypted author ZIP member header")
    metadata = fetch_range(offset + 30, offset + 29 + name_size + extra_size)
    if metadata[:name_size].decode("utf-8") != spec["member"]:
        raise ValueError("ZIP member name differs from the pinned dataset")
    data_start = offset + 30 + name_size + extra_size
    compressed = bytearray()
    stop = data_start + spec["compressed_size"]
    for start in range(data_start, stop, 1024 * 1024):
        compressed.extend(fetch_range(start, min(start + 1024 * 1024, stop) - 1))
    inflater = zlib.decompressobj(-zlib.MAX_WBITS)
    payload = inflater.decompress(compressed, spec["size"] + 1)
    if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise ValueError("Incomplete or oversized compressed author CSV")
    validate_source(payload, spec)
    return payload


def parse_author_rows(payload: bytes, dataset: str) -> list[dict]:
    """Map the author's schema without cleaning, sorting, or reconstructing text."""
    spec = AUTHOR_DATASETS[dataset]
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    required = {"content", "cid", "class"}
    if dataset == "imdb":
        required.add("fold")
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Author {dataset} CSV must contain {sorted(required)}")
    rows, seen = [], set()
    for source_index, row in enumerate(reader):
        cid, content, label = row["cid"], row["content"], row["class"]
        if None in row or cid is None or not cid.isdigit() or cid in seen:
            raise ValueError(f"Invalid or duplicate author cid at source row {source_index}")
        if content is None or not content.strip() or label not in ("0", "1"):
            raise ValueError(f"Invalid author content/class at source row {source_index}")
        # AG's label field is a category name; class is the binary target.
        if "label" in row and row["label"] in spec["labels"]:
            if spec["labels"][row["label"]] != int(label):
                raise ValueError(f"Inconsistent author label/class at source row {source_index}")
        seen.add(cid)
        rows.append({"id": f"author_{dataset}_{cid}", "text": content,
                     "label": int(label), "author_cid": cid})
        if dataset == "imdb":
            if row["fold"] not in ("0", "1"):
                raise ValueError(f"Invalid author fold at source row {source_index}")
            rows[-1]["author_fold"] = row["fold"]
    if not rows:
        raise ValueError("Author dataset is empty")
    return rows


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def install_prepared(data_dir: Path, dataset: str, csv_payload: bytes,
                     manifest: dict) -> Path | None:
    """Back up both existing artifacts before installing a changed dataset."""
    data_dir.mkdir(parents=True, exist_ok=True)
    destinations = {data_dir / f"{dataset}.csv": csv_payload,
                    data_dir / f"{dataset}_manifest.json":
                    (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")}
    if all(path.exists() and path.read_bytes() == payload for path, payload in destinations.items()):
        return None
    existing = [path for path in destinations if path.exists()]
    backup = None
    if existing:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = data_dir / "backups" / f"{stamp}_{dataset}_{uuid.uuid4().hex[:8]}"
        backup.mkdir(parents=True, exist_ok=False)
        for path in existing:
            shutil.copy2(path, backup / path.name)
        record = {"reason": "Replaced by pinned RuleCleaner author release",
                  "files": {path.name: sha256(path.read_bytes()) for path in existing}}
        atomic_write(backup / "backup.json", json.dumps(record, indent=2).encode("utf-8"))
    try:
        for path, payload in destinations.items():
            atomic_write(path, payload)
    except Exception:
        for path in destinations:
            if path in existing:
                atomic_write(path, (backup / path.name).read_bytes())
            elif path.exists():
                path.unlink()
        raise
    return backup


def prepare_author(dataset: str, author_file: Path | None = None) -> dict:
    spec = AUTHOR_DATASETS[dataset]
    data_dir = ROOT / "data"
    cached = data_dir / "raw" / "rulecleaner_zenodo_15589178" / Path(spec["member"]).name
    source = repo_path(author_file, root=ROOT) if author_file is not None else cached
    payload = source.read_bytes() if source.exists() else None
    if payload is None:
        if author_file is not None:
            raise FileNotFoundError(author_file)
        payload = download_author_csv(spec)
    validate_source(payload, spec)
    rows = parse_author_rows(payload, dataset)
    counts = Counter(row["label"] for row in rows)
    if len(rows) != spec["rows"] or dict(counts) != spec["class_counts"]:
        raise ValueError("Author row count or class counts differ from the pinned release")
    text_buffer = io.StringIO(newline="")
    fieldnames = ["id", "text", "label", "author_cid"]
    if dataset == "imdb":
        fieldnames.append("author_fold")
    writer = csv.DictWriter(text_buffer, fieldnames=fieldnames,
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    prepared = text_buffer.getvalue().encode("utf-8")
    manifest = {
        "preparation_version": "rulecleaner-author-data-v1",
        "dataset": spec["name"], "source": "RuleCleaner paper dataset release",
        "source_url": RECORD_URL, "archive_url": ARCHIVE_URL,
        "archive_expected_md5": ARCHIVE_MD5, "archive_full_md5_verified": False,
        "member": spec["member"], "source_csv_sha256": spec["sha256"],
        "source_size_bytes": spec["size"], "source_crc32": spec["crc32"],
        "source_integrity": "Uncompressed CSV size, CRC32 and SHA256 verified; full ZIP not downloaded",
        "raw_rows": len(rows), "class_counts": dict(sorted(counts.items())),
        "labels": spec["labels"], "csv_sha256": sha256(prepared),
        "text_policy": "Author content field preserved verbatim; no cleaning during preparation",
        "row_order": "Original author CSV file order; no sort or deduplication",
        "id_policy": f"author_{dataset}_<original cid>; original cid also stored as author_cid",
        "target_policy": "Author binary class column; no inferred category remapping",
        "split_policy": "No source split provided. Budget runner uses its fixed 80/20 split grouped by cleaned text. Paper mode uses the full cleaned corpus.",
        "historical_sql_order_verified": False,
        "note": "Author release data aligned; historical feedback selections and full-paper numerical reproduction are not established. Old public-source results must not be pooled with this version.",
    }
    if dataset == "imdb":
        manifest["source_fold_counts"] = dict(Counter(row["author_fold"] for row in rows))
        manifest["split_policy"] = (
            "Author fold values preserved as author_fold. Budget runner uses the same "
            "grouped 80/20 holdout protocol as SMS and AG News, rather than source folds. "
            "Paper mode uses the full cleaned corpus."
        )
    if not cached.exists() or cached.read_bytes() != payload:
        atomic_write(cached, payload)
    backup = install_prepared(data_dir, dataset, prepared, manifest)
    return {**manifest, "backup_created": repo_relative(backup, root=ROOT) if backup else None}


def prepare_sms(author_file: Path | None = None) -> dict:
    return prepare_author("sms", author_file)


def prepare_agnews(author_file: Path | None = None) -> dict:
    return prepare_author("agnews", author_file)


def prepare_nltk() -> None:
    import nltk
    target = ROOT / "data" / "nltk_data"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("words", "stopwords"):
        if not nltk.download(name, download_dir=str(target), quiet=True, raise_on_error=True):
            raise RuntimeError(f"Failed to download NLTK {name}")


def inspect_zenodo() -> dict:
    url = "https://zenodo.org/api/records/15589178"
    record = json.loads(fetch(url))
    brief = {"url": url, "title": record.get("metadata", {}).get("title"), "files": record.get("files", [])}
    atomic_write(ROOT / "data" / "zenodo_manifest.json", json.dumps(brief, indent=2).encode("utf-8"))
    return brief


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo-only", action="store_true")
    parser.add_argument("--skip-nltk", action="store_true")
    parser.add_argument("--dataset", choices=list(AUTHOR_DATASETS), default="sms")
    parser.add_argument("--author-file", type=Path,
                        help="Offline author CSV; must match the pinned release checksum")
    args = parser.parse_args()
    if args.zenodo_only:
        print(json.dumps(inspect_zenodo(), indent=2))
    else:
        print(json.dumps(prepare_author(args.dataset, args.author_file), indent=2))
        if not args.skip_nltk:
            prepare_nltk()
