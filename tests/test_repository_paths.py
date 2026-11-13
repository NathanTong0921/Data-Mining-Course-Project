import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project.portable_paths import (artifact_path, project_paths, repo_path,
                                    repo_relative, source_compatible)


class RepositoryPathsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'project').mkdir()
        (self.root / 'outputs' / 'run').mkdir(parents=True)
        (self.root / 'project' / 'path_roots.json').write_text(json.dumps({
            'version': 1, 'legacy_roots': ['Q:/Previous Place/checkout']}), encoding='utf-8')

    def test_historical_locator_uses_only_new_root_and_same_bytes(self):
        path = self.root / 'outputs' / 'run' / 'prediction.csv'
        path.write_bytes(b'id,prediction\na,1\n')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        legacy = 'Q:/Previous Place/checkout/outputs/run/prediction.csv'
        with patch('pathlib.Path.cwd', return_value=self.root.parent):
            self.assertEqual(repo_path(legacy, self.root), path)
            self.assertEqual(repo_relative(legacy, self.root), 'outputs/run/prediction.csv')
            project_paths(self.root).verify_fingerprints({legacy: digest})
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            project_paths(self.root).verify_fingerprints({legacy: digest})

    def test_old_run_relative_and_new_repo_relative_are_same(self):
        base = self.root / 'outputs' / 'run'
        self.assertEqual(artifact_path('prediction.csv', base, self.root),
                         artifact_path('outputs/run/prediction.csv', base, self.root))
        with self.assertRaises(ValueError):
            artifact_path('../outside.csv', base, self.root)
        with self.assertRaises(ValueError):
            repo_path('R:/Unmapped/file.csv', self.root)

    def test_source_registry_is_exact_and_never_disables_data_hashes(self):
        source = self.root / 'project' / 'module.py'
        source.write_text('x = 1\n', encoding='utf-8')
        current = hashlib.sha256(source.read_bytes()).hexdigest()
        old = 'a' * 64
        registry = {'version': 1, 'files': {'project/module.py': {
            'historical_sha256': [old], 'current_sha256': current}}}
        (self.root / 'project' / 'path_source_compatibility.json').write_text(json.dumps(registry), encoding='utf-8')
        self.assertTrue(source_compatible('project/module.py', old, root=self.root))
        self.assertFalse(source_compatible('project/module.py', 'b' * 64, root=self.root))
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            project_paths(self.root).verify_fingerprints({'project/module.py': old})
        source.write_text('x = 2\n', encoding='utf-8')
        self.assertFalse(source_compatible('project/module.py', old, root=self.root))


if __name__ == '__main__':
    unittest.main()
