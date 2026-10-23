"""Download public SMS data and NLTK resources; persist source provenance.

This script does not select rules, queries, or model settings using labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
AG_BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
AG_MD5 = {"train": "b1a00f826fdfbd249f79597b59e1dc12", "test": "d52ea96a97a2d943681189a97654912d"}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "RuleCleaner-course-reproduction/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def prepare_sms() -> dict:
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "sms_spam_collection.zip"
    if not archive.exists():
        archive.write_bytes(fetch(SMS_URL))
    payload = archive.read_bytes()
    with zipfile.ZipFile(io.BytesIO(payload)) as zipped:
        raw = zipped.read("SMSSpamCollection")
        readme = next((n for n in zipped.namelist() if n.lower() == "readme"), None)
        if readme:
            (raw_dir / "sms_original_readme.txt").write_bytes(zipped.read(readme))
    # split only on newline, never on all Unicode line separators inside messages.
    lines = raw.decode("utf-8").split("\n")
    rows = []
    for index, line in enumerate(lines):
        line = line.rstrip("\r")
        if not line:
            continue
        tag, text = line.split("\t", 1)
        if tag not in {"ham", "spam"}:
            raise ValueError(f"Unexpected label at source row {index}")
        rows.append({"id": f"sms_{index:05d}", "text": text, "label": int(tag == "spam")})
    csv_path = ROOT / "data" / "sms.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "label"])
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "dataset": "SMS Spam Collection", "source_url": SMS_URL,
        "citation": "Almeida & Hidalgo (2011), https://doi.org/10.24432/C5CC84",
        "license": "CC BY 4.0", "archive_sha256": hashlib.sha256(payload).hexdigest(),
        "source_text_sha256": hashlib.sha256(raw).hexdigest(),
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "raw_rows": len(rows), "labels": {"ham": 0, "spam": 1},
        "note": "Original UCI release. Not asserted byte-identical to the authors' PostgreSQL export.",
    }
    (ROOT / "data" / "sms_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare_nltk() -> None:
    import nltk
    target = ROOT / "data" / "nltk_data"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("words", "stopwords"):
        if not nltk.download(name, download_dir=str(target), quiet=True, raise_on_error=True):
            raise RuntimeError(f"Failed to download NLTK {name}")


def prepare_agnews() -> dict:
    """Use the exact download files/checksums referenced by torchtext AG_NEWS.

    Match upstream trees: original class 4 (Sci/Tech) -> 0, class 3 (Business) -> 1.
    """
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows, sources, counts = [], [], {}
    for split in ("train", "test"):
        url = AG_BASE + split + ".csv"
        source_path = raw_dir / f"agnews_{split}.csv"
        if not source_path.exists():
            source_path.write_bytes(fetch(url))
        payload = source_path.read_bytes()
        md5 = hashlib.md5(payload).hexdigest()
        if md5 != AG_MD5[split]:
            raise ValueError(f"AG News {split} differs from torchtext's documented source checksum")
        count = 0
        for index, row in enumerate(csv.reader(io.StringIO(payload.decode("utf-8")))):
            category = int(row[0])
            if category not in (3, 4):
                continue
            rows.append({"id": f"agnews_{split}_{index:06d}", "text": " ".join(row[1:]),
                         "label": int(category == 3), "split": split})
            count += 1
        counts[split] = count
        sources.append({"split": split, "url": url, "md5": md5,
                        "sha256": hashlib.sha256(payload).hexdigest()})
    destination = ROOT / "data" / "agnews.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "dataset": "AG News, Business/Sci-Tech subset", "sources": sources,
        "source_documentation": "https://docs.pytorch.org/text/stable/_modules/torchtext/datasets/ag_news.html",
        "citation": "Zhang, Zhao & LeCun (2015), Character-level Convolutional Networks for Text Classification",
        "counts": counts, "labels": {"Sci/Tech": 0, "Business": 1},
        "text_policy": "title + single space + description, as torchtext",
        "csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "note": "Official benchmark split via torchtext mirror. Not asserted identical to authors' SQL-export text preprocessing.",
    }
    (ROOT / "data" / "agnews_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def inspect_zenodo() -> dict:
    url = "https://zenodo.org/api/records/15589178"
    record = json.loads(fetch(url))
    brief = {"url": url, "title": record.get("metadata", {}).get("title"), "files": record.get("files", [])}
    output = ROOT / "data" / "zenodo_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(brief, indent=2), encoding="utf-8")
    return brief


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo-only", action="store_true")
    parser.add_argument("--skip-nltk", action="store_true")
    parser.add_argument("--dataset", choices=["sms", "agnews"], default="sms")
    args = parser.parse_args()
    if args.zenodo_only:
        print(json.dumps(inspect_zenodo(), indent=2))
    else:
        print(json.dumps(prepare_sms() if args.dataset == "sms" else prepare_agnews(), indent=2))
        if not args.skip_nltk:
            prepare_nltk()
