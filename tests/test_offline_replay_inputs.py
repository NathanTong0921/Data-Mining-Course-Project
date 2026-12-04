import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from project import restore_replay_inputs as replay


class OfflineInputsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "extracted project"
        self.root.mkdir()
        self.bundle = self.root.parent / "inputs.zip"
        self.cached = "outputs/imdb_vectors_20261106/example.bin"
        self.reference = (replay.FOLLOWUP_ARCHIVED_REPORT / "model_scores.csv").as_posix()
        self.cached_path = self.root / "outputs/imdb_vectors/example.bin"
        self.reference_path = self.root / "reports/downstream_repair_ablation/model_scores.csv"
        digest = lambda data: hashlib.sha256(data).hexdigest()
        self.manifest = f"{digest(b'cached')}  {self.cached}\n".encode("ascii")
        patches = [
            patch.object(replay, "MANIFEST_SIZE", len(self.manifest)),
            patch.object(replay, "MANIFEST_SHA256", digest(self.manifest)),
            patch.object(replay, "FOLLOWUP_SHA256", {"model_scores.csv": digest(b"reference")}),
        ]
        for change in patches:
            change.start()
            self.addCleanup(change.stop)
        self.contents = {"SHA256SUMS": self.manifest, self.cached: b"cached", self.reference: b"reference"}

    def write_bundle(self):
        with ZipFile(self.bundle, "w") as package:
            for name, data in self.contents.items():
                package.writestr(name, data)

    def test_restores_without_git_and_reuses_verified_files(self):
        self.write_bundle()
        self.assertEqual(replay.restore_bundle(self.bundle, self.root), (2, 2))
        self.assertEqual(self.cached_path.read_bytes(), b"cached")
        self.assertEqual(self.reference_path.read_bytes(), b"reference")
        self.assertFalse((self.root / self.cached).exists())
        self.assertFalse((self.root / self.reference).exists())
        self.assertEqual(replay.restore_bundle(self.bundle, self.root), (0, 2))

    def test_rejects_renamed_member_before_writing(self):
        self.contents["../escaped"] = self.contents.pop(self.cached)
        self.write_bundle()
        with self.assertRaisesRegex(ValueError, "exactly the pinned"):
            replay.restore_bundle(self.bundle, self.root)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertFalse((self.root.parent / "escaped").exists())

    def test_rejects_corrupt_member_and_does_not_replace_existing_content(self):
        self.contents[self.cached] = b"modified"
        self.write_bundle()
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            replay.restore_bundle(self.bundle, self.root)
        self.assertFalse(self.cached_path.exists())
        target = self.reference_path
        target.parent.mkdir(parents=True)
        target.write_bytes(b"my previous experiment")
        with self.assertRaisesRegex(ValueError, "Existing reference differs"):
            replay.restore_bundle(self.bundle, self.root)
        self.assertEqual(target.read_bytes(), b"my previous experiment")

    def test_rejects_modified_manifest_even_when_file_size_matches(self):
        self.contents["SHA256SUMS"] = self.manifest.swapcase()
        self.write_bundle()
        with self.assertRaisesRegex(ValueError, "pinned release"):
            replay.restore_bundle(self.bundle, self.root)
