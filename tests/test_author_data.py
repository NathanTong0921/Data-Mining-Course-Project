"""Source integrity and migration checks; use synthetic fixtures, not test labels."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib

from project import prepare_data as preparation


class AuthorDataTests(unittest.TestCase):
    def fixture(self):
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["content", "label", "cid", "class"])
        writer.writerow([' Leading café. Text, "quoted"\nsecond line  ', "Business", 23, 1])
        writer.writerow(["NA", "Technology", 2, 0])
        writer.writerow(["Same exact text", "Technology", 9, 0])
        writer.writerow(["Same exact text", "Technology", 10, 0])
        return buffer.getvalue().encode("utf-8")

    def spec(self, payload):
        return {**preparation.AUTHOR_DATASETS["agnews"], "size": len(payload),
                "crc32": zlib.crc32(payload), "sha256": preparation.sha256(payload),
                "rows": 4, "class_counts": {0: 3, 1: 1}}

    def test_preserves_original_text_labels_cids_order_and_duplicates(self):
        payload = self.fixture()
        original = list(csv.DictReader(io.StringIO(payload.decode("utf-8"), newline="")))
        converted = preparation.parse_author_rows(payload, "agnews")
        self.assertEqual([row["text"] for row in converted], [row["content"] for row in original])
        self.assertEqual([row["label"] for row in converted], [1, 0, 0, 0])
        self.assertEqual([row["author_cid"] for row in converted], ["23", "2", "9", "10"])
        self.assertEqual([row["id"] for row in converted],
                         ["author_agnews_23", "author_agnews_2", "author_agnews_9", "author_agnews_10"])
        self.assertNotIn("split", converted[0])

    def test_rejects_missing_class_duplicate_ids_and_conflicting_labels(self):
        for payload in [b"content,label,cid\ntext here,Business,1\n",
                        b"content,class,cid\nsome text,1,1\nother text,0,1\n",
                        b"content,label,class,cid\nsome text,Business,0,1\n"]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                preparation.parse_author_rows(payload, "agnews")

    def test_imdb_preserves_author_folds_and_sentiment_mapping(self):
        payload = (b"content,class,fold,cid,label\n"
                   b"An excellent film,1,0,12,positive\n"
                   b"A terrible film,0,1,7,negative\n")
        rows = preparation.parse_author_rows(payload, "imdb")
        self.assertEqual([row["label"] for row in rows], [1, 0])
        self.assertEqual([row["author_fold"] for row in rows], ["0", "1"])
        self.assertEqual([row["id"] for row in rows], ["author_imdb_12", "author_imdb_7"])
        with self.assertRaisesRegex(ValueError, "Inconsistent author label"):
            preparation.parse_author_rows(payload.replace(b"12,positive", b"12,negative"), "imdb")
        with self.assertRaisesRegex(ValueError, "Invalid author fold"):
            preparation.parse_author_rows(payload.replace(b"1,0,12", b"1,2,12"), "imdb")

    def test_offline_conversion_backs_up_previous_pair_and_is_idempotent(self):
        payload = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.csv"
            source.write_bytes(payload)
            data = root / "data"
            data.mkdir()
            old_data, old_manifest = b"old dataset\n", b'{"old":true}\n'
            (data / "agnews.csv").write_bytes(old_data)
            (data / "agnews_manifest.json").write_bytes(old_manifest)
            with patch.object(preparation, "ROOT", root), patch.dict(
                    preparation.AUTHOR_DATASETS, {"agnews": self.spec(payload)}):
                result = preparation.prepare_author("agnews", source)
                backup = root / result["backup_created"]
                self.assertEqual((backup / "agnews.csv").read_bytes(), old_data)
                self.assertEqual((backup / "agnews_manifest.json").read_bytes(), old_manifest)
                self.assertEqual(preparation.prepare_author("agnews")["backup_created"], None)
            with (data / "agnews.csv").open(encoding="utf-8", newline="") as handle:
                output = list(csv.DictReader(handle))
            self.assertEqual([row["text"] for row in output],
                             [row["text"] for row in preparation.parse_author_rows(payload, "agnews")])
            manifest = json.loads((data / "agnews_manifest.json").read_text())
            self.assertEqual(manifest["csv_sha256"], preparation.sha256((data / "agnews.csv").read_bytes()))
            self.assertFalse(manifest["historical_sql_order_verified"])
            self.assertFalse(manifest["archive_full_md5_verified"])
            self.assertEqual((data / "raw/rulecleaner_zenodo_15589178/agnews.csv").read_bytes(), payload)

    def test_corrupt_offline_source_cannot_replace_existing_data(self):
        payload = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            destination = root / "data/agnews.csv"
            destination.write_bytes(b"keep original")
            source = root / "source.csv"
            source.write_bytes(payload[:-1] + b"x")
            with patch.object(preparation, "ROOT", root), patch.dict(
                    preparation.AUTHOR_DATASETS, {"agnews": self.spec(payload)}):
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    preparation.prepare_author("agnews", source)
            self.assertEqual(destination.read_bytes(), b"keep original")
            self.assertFalse((root / "data/backups").exists())

    def test_write_failure_restores_old_data_and_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            csv_path, manifest_path = data / "agnews.csv", data / "agnews_manifest.json"
            csv_path.write_bytes(b"old csv")
            manifest_path.write_bytes(b"old manifest")
            original_write = preparation.atomic_write
            failed = False

            def fail_once(path, payload):
                nonlocal failed
                if path == manifest_path and not failed:
                    failed = True
                    raise OSError("simulated write failure")
                original_write(path, payload)

            with patch.object(preparation, "atomic_write", side_effect=fail_once):
                with self.assertRaisesRegex(OSError, "simulated"):
                    preparation.install_prepared(data, "agnews", b"new csv", {"new": True})
            self.assertEqual(csv_path.read_bytes(), b"old csv")
            self.assertEqual(manifest_path.read_bytes(), b"old manifest")
            self.assertEqual(len(list((data / "backups").iterdir())), 1)

    def test_range_download_validates_member_and_source(self):
        payload = self.fixture()
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
            handle.writestr("RuleCleanerDatasets/agnews.csv", payload)
            info = handle.getinfo("RuleCleanerDatasets/agnews.csv")
        archive_bytes = archive.getvalue()
        spec = {**self.spec(payload), "header_offset": info.header_offset,
                "compressed_size": info.compress_size}
        with patch.object(preparation, "fetch_range", side_effect=lambda a, b: archive_bytes[a:b + 1]):
            self.assertEqual(preparation.download_author_csv(spec), payload)
            with self.assertRaisesRegex(ValueError, "member name"):
                preparation.download_author_csv({**spec, "member": "another.csv"})
            with self.assertRaisesRegex(ValueError, "SHA256"):
                preparation.download_author_csv({**spec, "sha256": "0" * 64})

    def test_http_full_body_response_is_rejected_before_reading(self):
        class Response:
            status = 200
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self, *_):
                self.fail_read = True
                raise AssertionError("Should reject headers before reading")

        with patch.object(preparation.urllib.request, "urlopen", return_value=Response()):
            with self.assertRaisesRegex(ValueError, "exact requested"):
                preparation.fetch_range(0, 29)


if __name__ == "__main__":
    unittest.main()
