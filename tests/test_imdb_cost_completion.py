import copy
import unittest

from project.run_imdb_cost_completion import components
from project.summarize_compute_cost import METHODS, POLICIES


def timing_rows():
    context = dict(dataset='imdb', split_seed=20261012, cpu_threads=1,
                   machine_exclusive=False, representation='tfidf', seconds=1.0)
    rows = [{**context, 'seed': None, 'budget': 0, 'policy': 'shared',
             'stage': stage, 'method': method} for stage, method in (
                 ('text_representation', None), ('rule_application', 'original'),
                 ('label_model_fit', 'original'), ('label_model_predict', 'original'),
                 ('classifier_fit', 'Weak'), ('classifier_predict', 'Weak'))]
    for policy in POLICIES:
        for budget, batches in ((50, 4), (150, 10)):
            cell = {**context, 'seed': 1, 'budget': budget, 'policy': policy}
            rows.extend({**cell, 'stage': 'selection', 'method': 'controller'} for _ in range(batches))
            rows.append({**cell, 'stage': 'selection_setup', 'method': None})
            for stage, method in [('paid_cv', 'shared'), ('rule_repair', 'repaired'),
                                  ('rule_application', 'repaired'), ('label_model_fit', 'repaired'),
                                  ('label_model_predict', 'repaired')]:
                rows.append({**cell, 'stage': stage, 'method': method})
            for stage in ('classifier_fit', 'classifier_predict'):
                for method in METHODS:
                    rows.append({**cell, 'stage': stage, 'method': method})
    return rows


class ImdbCostTests(unittest.TestCase):
    def test_cumulative_selection_without_double_counting_nested_controller(self):
        rows, setup = components(timing_rows(), 'unit-host')
        self.assertEqual(len(rows), 72)
        self.assertEqual(len(setup), 6)
        for row in rows:
            if row['component'] == 'recorded_acquisition':
                self.assertEqual(row['seconds'], 5 if row['budget'] == 50 else 16)
            self.assertFalse(row['is_endpoint_total'])

    def test_missing_or_duplicate_stage_fails(self):
        rows = timing_rows()
        with self.assertRaises(ValueError):
            components(rows[:-1], 'unit-host')
        with self.assertRaises(ValueError):
            components(rows + [copy.deepcopy(rows[-1])], 'unit-host')

    def test_wrong_thread_count_or_missing_policy_fails(self):
        rows = timing_rows()
        rows[-1]['cpu_threads'] = 2
        with self.assertRaises(ValueError):
            components(rows, 'unit-host')
        with self.assertRaises(ValueError):
            components([row for row in timing_rows() if row['policy'] != 'random'], 'unit-host')

    def test_incomplete_or_duplicated_shared_setup_fails(self):
        rows = timing_rows()
        with self.assertRaises(ValueError):
            components(rows[1:], 'unit-host')
        with self.assertRaises(ValueError):
            components(rows + [copy.deepcopy(rows[0])], 'unit-host')


if __name__ == '__main__':
    unittest.main()
