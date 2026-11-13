"""IMDb extension keeps the old mechanism intact and refuses partial grids."""
import unittest

from project import run_imdb_mechanism as runner
from project import run_repair_mechanism as old


class IMDbMechanismTests(unittest.TestCase):
    def rows(self):
        spec = runner.protocol()
        return [dict(protocol_version=spec['protocol_version'], dataset='imdb', seed=s, budget=b,
                     weighting=w, arm=a, C=1000, macro_f1=.4 + .01*s + .001*i,
                     recall_class_0=.5, recall_class_1=.6, global_accuracy=.5, coverage=1.)
                for s in spec['seeds'] for b in spec['budgets'] for w in spec['weightings']
                for i,a in enumerate(spec['arms'])]

    def test_independent_scope_and_five_seeds(self):
        spec = runner.protocol()
        self.assertEqual((spec['model_rows'], spec['factorial_rows'], spec['endpoint_parities']), (160,40,40))
        self.assertEqual(old.load_protocol()['seeds'], [1,2,3])
        blocks, methods, contrasts = runner.summary_tables(self.rows(), spec)
        self.assertEqual((len(blocks),len(methods),len(contrasts)), (40,32,48))
        self.assertTrue(all(r['query_seeds'] == 5 for r in methods+contrasts))
        self.assertAlmostEqual(methods[0]['macro_f1_mean'], .43)
        self.assertAlmostEqual(contrasts[0]['mean'], .003)

    def test_missing_duplicate_or_different_C_refused(self):
        spec, rows = runner.protocol(), self.rows()
        with self.assertRaises(ValueError):
            runner.summary_tables(rows[:-1],spec)
        with self.assertRaises(ValueError):
            runner.summary_tables(rows+[rows[0]],spec)
        rows[0]['C']=100
        with self.assertRaises(ValueError):
            runner.summary_tables(rows,spec)


if __name__ == '__main__':
    unittest.main()
