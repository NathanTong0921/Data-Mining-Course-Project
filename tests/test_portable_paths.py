"""Portability and containment checks; no model fitting or historical edits."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from project.portable_paths import PortablePathError, PortablePaths, resolve_path, serialize_path


class PortablePathTests(unittest.TestCase):
    def setUp(self):
        artifacts = Path(__file__).resolve().parents[1] / '.test_artifacts'
        artifacts.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='portable_paths_', dir=artifacts)
        self.work = Path(self.temporary.name).resolve()
        self.assertTrue(self.work.is_relative_to(artifacts.resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.root = self.work / 'repo'
        self.root.mkdir()
        (self.root / 'data').mkdir()
        self.data = self.root / 'data' / 'sample.csv'
        self.data.write_bytes(b'id,text\n1,example\n')
        self.digest = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.paths = PortablePaths(self.root)

    def test_round_trip_has_posix_repository_relative_paths(self):
        self.assertEqual(self.paths.serialize(self.data), 'data/sample.csv')
        self.assertEqual(self.paths.serialize(r'data\sample.csv'), 'data/sample.csv')
        self.assertEqual(resolve_path('data/sample.csv', self.root, must_exist=True), self.data)
        self.assertEqual(serialize_path(self.data, self.root), 'data/sample.csv')
        self.assertEqual(self.paths.serialize(self.root), '.')

    def test_resolution_does_not_depend_on_working_directory(self):
        original = Path.cwd()
        try:
            os.chdir(self.work)
            self.assertEqual(self.paths.resolve('data/sample.csv'), self.data)
            self.assertEqual(self.paths.serialize('data/sample.csv'), 'data/sample.csv')
        finally:
            os.chdir(original)

    def test_relative_manifest_survives_repository_move(self):
        fingerprints = {self.paths.serialize(self.data): self.digest}
        manifest = {'path_format': 'repo-relative-posix-v1', 'data_path': self.paths.serialize(self.data),
                    'input_sha256': fingerprints}
        manifest_bytes = json.dumps(manifest, sort_keys=True).encode('utf-8')
        (self.root / 'manifest.json').write_bytes(manifest_bytes)
        moved = self.work / 'moved'
        (moved / 'data').mkdir(parents=True)
        (moved / 'data' / 'sample.csv').write_bytes(self.data.read_bytes())
        (moved / 'manifest.json').write_bytes((self.root / 'manifest.json').read_bytes())
        # Make an accidental read from the original root fail; retain both manifests.
        self.data.rename(self.data.with_suffix('.original'))
        relocated = PortablePaths(moved)
        copied = json.loads((moved / 'manifest.json').read_bytes())
        self.assertEqual(relocated.verify_fingerprints(copied['input_sha256']), fingerprints)
        self.assertEqual(relocated.resolve(copied['data_path'], must_exist=True), moved / 'data' / 'sample.csv')
        self.assertEqual((moved / 'manifest.json').read_bytes(), manifest_bytes)
        self.assertEqual((self.root / 'manifest.json').read_bytes(), manifest_bytes)

    def test_windows_legacy_root_is_explicit_and_case_insensitive(self):
        paths = PortablePaths(self.root, legacy_roots=(r'Z:\Old Folder\Project',))
        recorded = r'z:\OLD FOLDER\project\data\sample.csv'
        self.assertEqual(paths.resolve(recorded, must_exist=True), self.data)
        self.assertEqual(paths.verify_fingerprints({recorded: self.digest}), {'data/sample.csv': self.digest})
        with self.assertRaises(PortablePathError):
            self.paths.resolve(recorded)

    def test_posix_legacy_root_can_be_read_on_windows(self):
        paths = PortablePaths(self.root, legacy_roots=('/archive/original-project',))
        self.assertEqual(paths.resolve('/archive/original-project/data/sample.csv'), self.data)

    def test_remap_reads_current_copy_even_when_old_copy_exists(self):
        old = self.work / 'old'
        (old / 'data').mkdir(parents=True)
        old_data = old / 'data' / 'sample.csv'
        old_data.write_bytes(b'old bytes must not be silently used')
        paths = PortablePaths(self.root, legacy_roots=(old,))
        self.assertEqual(paths.verify_fingerprints({str(old_data): self.digest}), {'data/sample.csv': self.digest})
        self.assertEqual(old_data.read_bytes(), b'old bytes must not be silently used')

    def test_similar_prefix_and_unknown_roots_do_not_match(self):
        paths = PortablePaths(self.root, legacy_roots=('/old/project',))
        for value in ('/old/project-copy/data/sample.csv', '/elsewhere/data/sample.csv', r'Z:\unmapped\sample.csv'):
            with self.subTest(value=value), self.assertRaises(PortablePathError):
                paths.resolve(value)

    def test_parent_traversal_and_ambiguous_drives_are_rejected(self):
        paths = PortablePaths(self.root, legacy_roots=('/old/project', r'Z:\old\project'))
        for value in ('../outside', 'data/../../outside', r'data\..\sample.csv',
                      '/old/project/../outside', r'Z:\old\project\..\outside',
                      'Z:relative.csv', r'\rooted-without-drive', '//host/share/file'):
            with self.subTest(value=value), self.assertRaises(PortablePathError):
                paths.resolve(value)

    def test_portable_names_reject_device_stream_and_control_aliases(self):
        for value in ('data/file:stream', 'data/CON.csv', 'data/file.', 'data/file ',
                      'data/bad\x00name', r'\\?\Z:\old\project\file', 'https://host/file'):
            with self.subTest(value=value), self.assertRaises(PortablePathError):
                self.paths.resolve(value)

    def test_overlapping_legacy_roots_are_rejected(self):
        with self.assertRaises(PortablePathError):
            PortablePaths(self.root, legacy_roots=('/old/project', '/old/project/subtree'))
        with self.assertRaises(PortablePathError):
            PortablePaths(self.root, legacy_roots=('/',))

    def test_root_must_be_explicit_existing_directory(self):
        with self.assertRaises(PortablePathError):
            PortablePaths('relative-root')
        with self.assertRaises(FileNotFoundError):
            PortablePaths(self.work / 'missing')
        with self.assertRaises(PortablePathError):
            PortablePaths(self.data)

    def test_missing_path_is_allowed_only_when_requested(self):
        expected = self.root / 'outputs' / 'new' / 'result.json'
        self.assertEqual(self.paths.resolve('outputs/new/result.json'), expected)
        self.assertEqual(self.paths.serialize(expected), 'outputs/new/result.json')
        with self.assertRaises(FileNotFoundError):
            self.paths.resolve('outputs/new/result.json', must_exist=True)

    def test_content_hashes_are_not_weakened_by_path_remapping(self):
        paths = PortablePaths(self.root, legacy_roots=('/old/project',))
        original = {'/old/project/data/sample.csv': self.digest}
        self.assertEqual(paths.verify_fingerprints(original), {'data/sample.csv': self.digest})
        self.data.write_bytes(b'mutated content')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            paths.verify_fingerprints(original)
        self.assertEqual(original, {'/old/project/data/sample.csv': self.digest})

    def test_conflicting_fingerprint_aliases_fail_before_reading(self):
        paths = PortablePaths(self.root, legacy_roots=('/old/project',))
        with self.assertRaisesRegex(PortablePathError, 'Conflicting'):
            paths.normalize_fingerprints({'/old/project/data/sample.csv': self.digest,
                                          'data/sample.csv': '0' * 64})
        with self.assertRaisesRegex(PortablePathError, 'Invalid SHA256'):
            paths.normalize_fingerprints({'data/sample.csv': 'not-a-hash'})

    def test_archived_experiment_names_preserve_nested_split_ids_and_custom_names(self):
        paths = PortablePaths(self.root, legacy_roots=(r'Z:\archive',))
        old = r'Z:\archive\outputs\robustness_extension_20261110\imdb_20261012\scores.csv'
        current = 'outputs/robustness_extension/imdb_20261012/scores.csv'
        self.assertEqual(paths.serialize(old), current)
        self.assertEqual(paths.serialize('outputs/my_study_20261110'), 'outputs/my_study_20261110')
        with self.assertRaisesRegex(PortablePathError, 'Conflicting'):
            paths.normalize_fingerprints({old: self.digest, current: '0' * 64})

    def test_symlink_escape_is_rejected_for_reads_and_future_writes(self):
        outside = self.work / 'outside'
        outside.mkdir()
        (outside / 'existing.txt').write_text('outside', encoding='utf-8')
        link = self.root / 'escape'
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            # Junction creation does not require Windows symlink privileges.
            # Both literal targets were created inside this verified temp root.
            if os.name != 'nt':
                self.skipTest(f'Directory symlinks unavailable in this environment: {exc}')
            created = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(outside)],
                                     capture_output=True, check=False)
            if created.returncode:
                self.skipTest('Neither directory symlinks nor junctions are available')
        for value in ('escape/existing.txt', 'escape/not-created-yet.txt', link / 'existing.txt'):
            with self.subTest(value=value), self.assertRaises(PortablePathError):
                self.paths.resolve(value)


if __name__ == '__main__':
    unittest.main()
