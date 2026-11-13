"""Path-only migration checks; no dataset experiment or model fitting."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from project import run_active_extension as active
from project import run_experiments
from project import run_imdb_sampling_completion as imdb
from project.repair_worker import command_provenance

ROOT = Path(__file__).resolve().parents[1]


class SamplingPathMigrationTests(unittest.TestCase):
    def test_known_worker_command_has_no_machine_locators(self):
        command = [sys.executable, '-X', 'utf8', '-m', 'project.repair_worker',
                   '--payload', str(ROOT / '.test_artifacts/payload.pkl'),
                   '--output', str(ROOT / '.test_artifacts/worker')]
        metadata = command_provenance(command)
        self.assertNotIn('command', metadata)
        self.assertEqual(metadata['command_template'][0], 'python')
        self.assertEqual(metadata['command_template'][-3:],
                         ['.test_artifacts/payload.pkl', '--output', '.test_artifacts/worker'])
        self.assertNotIn(str(ROOT), json.dumps(metadata))

    def test_generic_command_is_hashed_not_arbitrarily_rewritten(self):
        literal = r'print("C:\old\example predicate")'
        command = [sys.executable, '-c', literal]
        metadata = command_provenance(command)
        self.assertNotIn('command_template', metadata)
        self.assertEqual(command[-1], literal)
        self.assertEqual(len(metadata['executed_command_sha256']), 64)

    def test_json_paths_portable_without_altering_predicate_strings(self):
        literal = r'C:\historical\predicate-token'
        actual = run_experiments.jsonable({'data': ROOT / 'data/imdb.csv', 'predicate': literal})
        self.assertEqual(actual, {'data': 'data/imdb.csv', 'predicate': literal})

    def test_wrapper_relative_input_does_not_depend_on_working_directory(self):
        import os
        previous = Path.cwd()
        try:
            os.chdir(ROOT / 'project')
            args = imdb.parse_args(['--stage', 'active', '--output', 'outputs/path_test_only'])
            self.assertEqual(args.data, ROOT / 'data/imdb.csv')
            self.assertEqual(args.output, ROOT / 'outputs/path_test_only')
        finally:
            os.chdir(previous)

    def test_registered_source_change_writes_receipt_and_preserves_identity(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.test_artifacts') as temporary:
            root = Path(temporary)
            (root / 'project').mkdir()
            file = root / 'project/example.py'
            file.write_text('current', encoding='utf-8')
            current = hashlib.sha256(file.read_bytes()).hexdigest()
            old = hashlib.sha256(b'historical').hexdigest()
            registry = {'version': 1, 'files': {'project/example.py':
                {'current_sha256': current, 'historical_sha256': [old]}}}
            (root / 'project/path_source_compatibility.json').write_text(json.dumps(registry))
            recorded = {'dataset': 'imdb', 'source_sha256': {'project/example.py': old}}
            new = {'dataset': 'imdb', 'source_sha256': {'project/example.py': current}}
            before = json.dumps(recorded, sort_keys=True)
            with patch.object(active, 'ROOT', root):
                active.validate_resume_identity(root / 'outputs/run', recorded, new)
                self.assertEqual(json.dumps(recorded, sort_keys=True), before)
                receipts = list((root / 'outputs/run/source_migrations').glob('*.json'))
                self.assertEqual(len(receipts), 1)
                file.write_text('unknown further edit', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Source SHA256 mismatch'):
                    active.validate_resume_identity(root / 'outputs/run', recorded, new)


if __name__ == '__main__':
    unittest.main()
