"""Pinned fetch, byte-level integrity and safe reuse of follow-up reference files."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from project import restore_followup_reference as reference


class RestoreFollowupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.payloads = {name: f"fixture for {name}\n".encode() for name in reference.SHA256}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in self.payloads.items()}
        self.enterContext(patch.object(reference, "SHA256", hashes))
        self.folder = self.root / reference.REPORT

    def blob(self, args):
        commit, path = args[-1].split(":", 1)
        self.assertEqual(commit, reference.COMMIT)
        self.assertEqual(Path(path).parent, reference.ARCHIVED_REPORT)
        return self.payloads[Path(path).name]

    def test_fetch_missing_commit_then_offline_reuse(self):
        with patch.object(subprocess, "run") as run, patch.object(subprocess, "check_output", self.blob):
            run.return_value.returncode = 1
            self.assertEqual(reference.restore(self.root), 3)
            self.assertEqual(run.call_args.args[0][-4:], ["fetch", "--no-tags", "origin", reference.BRANCH])
            run.reset_mock()
            self.assertEqual(reference.restore(self.root), 0)
            run.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, self.payloads)

    def test_conflicting_existing_file_is_preserved_before_restoring_anything(self):
        self.folder.mkdir(parents=True)
        path = self.folder / "verification.json"
        path.write_bytes(b"my own result")
        with self.assertRaisesRegex(ValueError, "Existing reference differs"), patch.object(subprocess, "run") as run:
            reference.restore(self.root)
        run.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [path])
        self.assertEqual(path.read_bytes(), b"my own result")

    def test_bad_archive_does_not_install_any_files(self):
        self.payloads["verification.json"] = b"changed"
        with patch.object(subprocess, "run") as run, patch.object(subprocess, "check_output", self.blob):
            run.return_value.returncode = 0
            with self.assertRaisesRegex(ValueError, "Archived reference checksum differs"):
                reference.restore(self.root)
            self.assertEqual(run.call_count, 1)
        self.assertEqual(list(self.folder.iterdir()), [])
