import unittest

from project.summarize_imdb_sampling_completion import complete_grid, MAIN, ORACLE, SEEDS, BUDGETS, METHODS


class IMDbSamplingSummaryTests(unittest.TestCase):
    def rows(self):
        return [dict(policy=p, seed=s, budget=b, method=m)
                for p in MAIN + ORACLE for s in SEEDS for b in BUDGETS for m in METHODS]

    def test_full_grid_has_all_six_policies_and_five_seeds(self):
        rows = self.rows()
        self.assertEqual(len(rows), 480)
        complete_grid(rows)

    def test_partial_or_repeated_seed_cannot_enter_five_seed_summary(self):
        rows = self.rows()
        for invalid in (rows[:-1], rows + rows[:1], [r for r in rows if r['seed'] != 5]):
            with self.subTest(rows=len(invalid)), self.assertRaises(ValueError):
                complete_grid(invalid)


if __name__ == '__main__':
    unittest.main()
