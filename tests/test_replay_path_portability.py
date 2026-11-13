"""Path-only checks: moved artifact roots, foreign cwd, and unchanged hashes."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from project import portable_paths
from project import run_repair_sensitivity as common
from project import run_parameter_extension as parameter
from project import classifier_stability as stability
from project.replay_class_balanced import cache_labels


class ReplayPathTests(unittest.TestCase):
    def test_old_absolute_and_new_relative_records_resolve_only_in_new_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            moved = base / 'moved_checkout'
            (moved / 'project').mkdir(parents=True)
            run = moved / 'outputs' / 'source'
            run.mkdir(parents=True)
            legacy = 'R:/unavailable_course_checkout'
            (moved / 'project/path_roots.json').write_text(json.dumps(
                {'version': 1, 'legacy_roots': [legacy]}), encoding='utf-8')
            (run / 'config.json').write_text('{"status":"completed"}', encoding='utf-8')
            (run / 'predictions.csv').write_text('id,prediction\na,1\nb,0\n', encoding='utf-8')
            (run / 'query_ledger.jsonl').write_text(json.dumps(
                {'id':'a','label':1,'cumulative_unique_queries':1})+'\nDO NOT READ FUTURE LABELS', encoding='utf-8')
            np.savez(run / 'labels.npz', ids=np.array(['a','b']), weak_labels=np.array([1,0]),
                     lf_matrix=np.array([[1],[0]]))
            unrelated = base / 'unrelated'
            unrelated.mkdir()
            previous = Path.cwd()
            try:
                os.chdir(unrelated)
                with patch.object(portable_paths, '_REPO', moved):
                    self.assertEqual(common.read_json(legacy+'/outputs/source/config.json')['status'], 'completed')
                    np.testing.assert_array_equal(common.prediction_values('outputs/source/predictions.csv',['a','b']), [1,0])
                    self.assertEqual(stability.read_paid_prefix(legacy+'/outputs/source/query_ledger.jsonl',1,['a','b'])[0]['label'],1)
                    weak,shape = cache_labels('outputs/source/labels.npz',['a','b'],with_ids=True)
                    self.assertEqual(shape,(2,1))
                    for locator in ('predictions.csv','outputs/source/predictions.csv',legacy+'/outputs/source/predictions.csv'):
                        self.assertEqual(portable_paths.artifact_path(locator,run),run/'predictions.csv')
                    digest = hashlib.sha256((run/'config.json').read_bytes()).hexdigest()
                    parameter.verify_hashes({legacy+'/outputs/source/config.json':digest})
                    (run/'config.json').write_text('{}',encoding='utf-8')
                    with self.assertRaisesRegex(ValueError,'hash mismatch'):
                        parameter.verify_hashes({legacy+'/outputs/source/config.json':digest})
            finally:
                os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
