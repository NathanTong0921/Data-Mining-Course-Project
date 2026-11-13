import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from project import run_imdb_parameter_completion as runner


class IMDbParameterTests(unittest.TestCase):
    def test_grid_contains_all_five_seeds_and_four_budgets(self):
        spec = runner.protocol()
        grid = runner.a3.expected_grid(spec)
        self.assertEqual(len(grid), 366)
        self.assertEqual(sum(x[-1] == 'Weak' for x in grid), 6)
        self.assertEqual({x[3] for x in grid if x[-1] != 'Weak'}, {1, 2, 3, 4, 5})
        self.assertEqual({x[4] for x in grid if x[-1] != 'Weak'}, {20, 50, 100, 150})
        self.assertEqual(runner.a3.protocol()['seeds'], [1, 2, 3])

    def test_independent_targets_gold_override_and_source_masses(self):
        weak, gold = np.array([1, 0, 1, -1, 1]), {0: 0, 3: 1}
        positions, labels, weights, flags = runner.independent_targets(weak, gold, 'Repair+Gold')
        np.testing.assert_array_equal(positions, [0, 3, 1, 2, 4])
        np.testing.assert_array_equal(labels, [0, 1, 0, 1, 1])
        np.testing.assert_allclose(weights, [.25, .25, .25, .125, .125])
        self.assertAlmostEqual(weights[flags].sum(), .5)
        p, y, w, _ = runner.independent_targets(weak, gold, 'Direct')
        np.testing.assert_array_equal(p, [0, 3])
        np.testing.assert_allclose(w, [.5, .5])
        with self.assertRaises(ValueError):
            runner.independent_targets(weak, gold, 'Weak')

    def test_incomplete_grid_never_opens_test_truth(self):
        with patch.object(runner.common, 'read_test_truth') as reader:
            with self.assertRaisesRegex(ValueError, 'Incomplete or duplicate'):
                runner.a3.evaluate([], {}, runner.protocol(), Path('.'))
            reader.assert_not_called()

    def test_five_seed_summaries_refuse_missing_and_duplicate_cells(self):
        spec = runner.protocol()
        rows = [dict(dataset=d, representation=r, C=c, seed=s, budget=b, method=m,
                     paid_ids_sha256='same', **{k: .4 + .01 * (s or 0) for k in runner.a3.METRICS})
                for d, r, c, s, b, m in sorted(runner.a3.expected_grid(spec), key=str)]
        pairs, summary, signs = runner.a3.summarize(rows, spec)
        self.assertEqual((len(pairs), len(summary), len(signs)), (120, 24, 40))
        self.assertTrue(all(r['query_seeds'] == 5 for r in summary))
        self.assertAlmostEqual(summary[0]['Direct_macro_f1_mean'], .43)
        with self.assertRaises(ValueError):
            runner.a3.summarize(rows[:-1], spec)
        with self.assertRaises(ValueError):
            runner.a3.summarize(rows + [rows[0]], spec)


if __name__ == '__main__':
    unittest.main()
