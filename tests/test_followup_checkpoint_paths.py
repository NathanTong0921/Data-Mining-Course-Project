"""Historical A2 reports and checkpoints retain the hashes of the original files."""
import unittest
from unittest.mock import Mock

from project.portable_paths import PortablePathError
from project.run_downstream_repair_ablation import ROOT, load_a2_audit, sealed_files


class FollowupCheckpointPathsTests(unittest.TestCase):
    def test_legacy_absolute_and_portable_a2_keys_must_agree(self):
        report = ROOT / "reports" / "example"
        portable = "outputs/study/agnews/config.json"
        hashes = {str(ROOT / portable): "a" * 64, portable: "a" * 64}
        evidence = Mock()
        evidence.json.side_effect = lambda _: {"status": "passed", "input_sha256": hashes}
        self.assertEqual(load_a2_audit(report, evidence)["input_sha256"], {portable: "a" * 64})
        hashes[portable] = "b" * 64
        with self.assertRaises(PortablePathError):
            load_a2_audit(report, evidence)

    def test_baseline_seals_support_run_and_repository_relative_paths(self):
        folder = ROOT / "reports" / "robustness_extension_20261110"
        name = "train_baseline_labels.npz"
        expected_file = folder / name
        for path in (name, expected_file.relative_to(ROOT).as_posix()):
            with self.subTest(path=path):
                evidence = Mock()
                evidence.json.return_value = {"status": "completed", "files": {path: "a" * 64}}
                self.assertEqual(sealed_files(folder, evidence), {expected_file: "a" * 64})
