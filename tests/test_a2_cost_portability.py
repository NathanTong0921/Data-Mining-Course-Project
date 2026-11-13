import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from project import run_robustness_extension as a2
from project import summarize_compute_cost as costs
from project import run_cost_benchmarks as launch


class RelocatedEvidenceTests(unittest.TestCase):
    def test_historical_absolute_manifest_reads_relocated_bytes_without_old_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'project').mkdir()
            (root / 'project/path_roots.json').write_text(json.dumps({
                'version': 1, 'legacy_roots': ['Q:/old-project']}), encoding='utf-8')
            folder = root / 'outputs/source'
            folder.mkdir(parents=True)
            prediction = folder / 'pred.csv'
            prediction.write_text('id,prediction\na,1\n', encoding='utf-8')
            (folder / 'config.json').write_text(json.dumps({'input_sha256': {
                'Q:/old-project/outputs/source/pred.csv': a2.file_hash(prediction)}}), encoding='utf-8')
            (folder / 'status.json').write_text('{"status":"completed"}', encoding='utf-8')
            (folder / 'predictions_manifest.json').write_text(json.dumps([
                {'prediction_file': 'pred.csv', 'prediction_sha256': a2.file_hash(prediction)}]), encoding='utf-8')
            original_bytes = (folder / 'config.json').read_bytes()
            with patch.object(a2, 'ROOT', root):
                evidence = a2.Evidence()
                manifest = evidence.manifest(folder)
                self.assertIn('outputs/source/pred.csv', manifest)
                self.assertTrue(all(not Path(key).is_absolute() for key in evidence.hashes))
                self.assertEqual((folder / 'config.json').read_bytes(), original_bytes)
                prediction.write_text('id,prediction\na,0\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Changed evidence'):
                    a2.Evidence().manifest(folder)

    def test_new_a2_prediction_and_seal_are_repo_relative_and_cwd_independent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            folder = root / 'outputs/run/cell'
            folder.mkdir(parents=True)
            original_cwd = Path.cwd()
            try:
                os.chdir(root.parent)
                with patch.object(a2, 'ROOT', root):
                    row = a2.save_prediction(folder, 'tfidf', 'Direct', ['a'], np.array([1]), {})
                    self.assertEqual(row['prediction_file'], 'outputs/run/cell/tfidf_Direct_test_predictions.csv')
                    a2.seal(folder, [row], [])
                    marker = a2.read(folder / 'complete.json')
                    self.assertTrue(all(key.startswith('outputs/run/cell/') for key in marker['files']))
                    self.assertEqual(a2.unseal(folder)[0], [row])
            finally:
                os.chdir(original_cwd)

    def test_cost_receipt_legacy_root_remap_and_relative_commands(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'project').mkdir()
            (root / 'project/path_roots.json').write_text(json.dumps({
                'version': 1, 'legacy_roots': ['Q:/old-project']}), encoding='utf-8')
            folder = root / 'outputs/cost'
            folder.mkdir(parents=True)
            with patch.object(costs, 'ROOT', root):
                for name, value in [('config.json', {}), ('status.json', {'status': 'completed'}), ('timings.json', [])]:
                    costs.write_json(folder / name, value)
                receipt = costs.write_benchmark_receipt(folder, '2026-11-10T00:00:00Z', '2026-11-10T00:01:00Z',
                    command=['Q:/python/python.exe', '-m', 'module', '--data', 'Q:/old-project/data/imdb.csv',
                             '--output', 'Q:/old-project/outputs/cost'])
                self.assertEqual(receipt['run_path'], 'outputs/cost')
                self.assertEqual(receipt['command'][0], 'python')
                self.assertEqual(receipt['command'][-1], 'outputs/cost')
                self.assertEqual(set(receipt['files']), {'outputs/cost/config.json', 'outputs/cost/status.json', 'outputs/cost/timings.json'})
                receipt['run_path'] = 'Q:/old-project/outputs/cost'
                costs.write_json(folder / 'benchmark_receipt.json', receipt)
                costs.validate_receipts([folder], {})
                jobs = launch.commands('outputs/fresh', executable='python')
                self.assertEqual(jobs[0][1][-1], 'outputs/fresh/active_sms')
                self.assertEqual(jobs[0][1][jobs[0][1].index('--data') + 1], 'data/sms.csv')


if __name__ == '__main__':
    unittest.main()
