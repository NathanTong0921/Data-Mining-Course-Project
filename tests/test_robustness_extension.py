import json
from pathlib import Path
import tempfile
import unittest

from project.run_robustness_extension import (
    Evidence, resume_oracle, seal, unseal, summarize, save_json, list_hash,
)


class RobustnessExtensionTests(unittest.TestCase):
    def test_resume_oracle_charges_only_first_reveal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'ledger.jsonl'
            first = resume_oracle({'a': 0, 'b': 1, 'c': 0}, path, 1, ['a','b','c'])
            first.query(['a','b'], purpose='test', checkpoint=2)
            second = resume_oracle({'a': 0, 'b': 1, 'c': 0}, path, 1, ['a','b','c'])
            second.query(['a','b','c'], purpose='test', checkpoint=3)
            self.assertEqual(second.query_count, 3)
            self.assertEqual(len(path.read_text().splitlines()), 3)

    def test_resume_rejects_changed_order_or_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'ledger.jsonl'
            first = resume_oracle({'a': 0, 'b': 1}, path, 1, ['a','b'])
            first.query(['a'], purpose='test', checkpoint=1)
            with self.assertRaisesRegex(ValueError, 'prefix'):
                resume_oracle({'a': 0, 'b': 1}, path, 1, ['b','a'])
            with self.assertRaisesRegex(ValueError, 'receipt'):
                resume_oracle({'a': 1, 'b': 1}, path, 1, ['a','b'])

    def test_checkpoint_detects_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder/'pred.csv').write_text('id,prediction\na,1\n')
            seal(folder, [{'x': 1}], [{'seconds': 0.1}])
            self.assertEqual(unseal(folder)[0], [{'x': 1}])
            (folder/'pred.csv').write_text('id,prediction\na,0\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                unseal(folder)

    def test_evidence_rejects_known_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'x'
            path.write_text('before')
            evidence = Evidence()
            digest = evidence.check(path)
            path.write_text('after')
            with self.assertRaises(ValueError):
                evidence.check(path, digest)

    @staticmethod
    def rows():
        common = {'dataset': 'sms', 'split_seed': 20261012, 'policy': 'random',
                  'paid_ids_sha256': list_hash(['a']*20), 'query_count': 20, 'C': 100}
        result = [{**common, 'seed': None, 'budget': 0, 'representation': 'snorkel',
                   'method': 'original', 'macro_f1': 0.4, 'recall_class_1': 0.3}]
        for seed in (1, 2):
            result.append({**common, 'seed': seed, 'budget': 20, 'representation': 'snorkel',
                           'method': 'repaired', 'macro_f1': 0.6, 'recall_class_1': 0.5})
            for rep in ('tfidf', 'minilm'):
                for method, score in [('Direct',0.7), ('Weak+Gold',0.8), ('Repair+Gold',0.75)]:
                    result.append({**common, 'seed': seed, 'budget': 20, 'representation': rep,
                        'method': method, 'macro_f1': score, 'recall_class_1': 0.5})
        return result

    def test_paired_differences_and_seed_summary(self):
        pairs, means = summarize(self.rows())
        self.assertEqual(len(pairs), 2)
        self.assertAlmostEqual(pairs[0]['tfidf_delta_macro_f1'], -0.05)
        self.assertAlmostEqual(pairs[0]['snorkel_minus_minilm_direct_macro_f1'], -0.1)
        self.assertEqual(means[0]['tfidf_delta_macro_f1_negative'], 2)
        self.assertEqual(means[0]['tfidf_delta_macro_f1_sd'], 0)

    def test_unmatched_labels_or_c_cannot_be_paired(self):
        for field, value in [('paid_ids_sha256','wrong'), ('C',1000), ('query_count',19)]:
            rows = self.rows()
            rows[2][field] = value
            with self.assertRaisesRegex(ValueError, 'Unpaired'):
                summarize(rows)

    def test_duplicate_rows_rejected(self):
        rows = self.rows()
        rows.append(dict(rows[-1]))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize(rows)


if __name__ == '__main__':
    unittest.main()
