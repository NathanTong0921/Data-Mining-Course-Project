"""Download or import one complete RuleCleaner corpus and prepare its binary labels."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import struct
import tempfile
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_URL = "https://zenodo.org/api/records/15589178/files/RuleCleanerDatasets.zip/content"
ARCHIVE_SIZE = 206452780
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



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=AUTHOR_DATASETS, required=True)
    parser.add_argument("--author-file", type=Path, help="CSV extracted from the authors' Zenodo ZIP")
    parser.add_argument("--skip-nltk", action="store_true", help="Skip the shared rule-repair word lists")
    args = parser.parse_args()
    spec = AUTHOR_DATASETS[args.dataset]
    payload = args.author_file.read_bytes() if args.author_file else download_author_csv(spec)
    validate_source(payload, spec)
    rows = parse_author_rows(payload, args.dataset)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out = ROOT / "data" / (args.dataset + ".csv")
    atomic_write(out, buffer.getvalue().encode("utf-8"))
    print(f"Wrote {len(rows):,} source rows to {out}")
    if not args.skip_nltk:
        import nltk
        resources = ROOT / "data" / "nltk_data"
        resources.mkdir(parents=True, exist_ok=True)
        for name in ("words","stopwords"):
            nltk.download(name, download_dir=str(resources), quiet=True, raise_on_error=True)


if __name__ == "__main__":
    main()
