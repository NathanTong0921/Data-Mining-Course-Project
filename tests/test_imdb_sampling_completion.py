"""Scope and provenance guards for the IMDb extension of frozen selectors."""
import unittest

from project import run_imdb_sampling_completion as extension


class IMDbSamplingCompletionTests(unittest.TestCase):
    def test_extension_selects_imdb_protocol_and_restores_originals(self):
        for stage in ('active', 'sampling'):
            runner = extension.active if stage == 'active' else extension.sampling
            original, sources = runner.PROTOCOL, runner.base.SOURCE_FILES
            with extension.imdb_implementation(stage) as selected:
                self.assertIs(selected, runner)
                self.assertEqual(selected.read(selected.PROTOCOL)['datasets'], ['imdb'])
                self.assertEqual(selected.base.load_protocol('imdb')['datasets'], ['imdb'])
                self.assertTrue(set(extension.EXTENSION_SOURCES) <= set(selected.base.SOURCE_FILES))
            self.assertEqual(runner.PROTOCOL, original)
            self.assertEqual(runner.base.SOURCE_FILES, sources)

    def test_default_stages_do_not_duplicate_random_control(self):
        for stage, expected in extension.DEFAULT_POLICIES.items():
            args = extension.parse_args(['--stage', stage, '--output', 'outputs/imdb_completion_test_only'])
            self.assertEqual(args.dataset, 'imdb')
            self.assertEqual(args.seeds, [1, 2, 3, 4, 5])
            self.assertEqual(args.budgets, [20, 50, 100, 150])
            self.assertEqual(args.policies, expected)
            self.assertEqual(args.data, extension.ROOT / 'data/imdb.csv')

    def test_fresh_serial_cost_can_request_random_and_fixed_cost_grid(self):
        args = extension.parse_args(['--stage', 'active', '--output', 'outputs/imdb_cost_test_only',
            '--policies', 'random', 'disagreement_diversity', 'direct_uncertainty', '--seeds', '1', '--budgets', '50', '150'])
        self.assertEqual(args.policies, list(extension.active.POLICIES))
        self.assertEqual(args.budgets, [50, 150])

    def test_stage_cannot_silently_route_privileged_policy_to_active(self):
        with self.assertRaises(ValueError):
            extension.parse_args(['--stage', 'active', '--output', 'outputs/imdb_test_only', '--policies', 'oracle_true_stratified'])


if __name__ == '__main__':
    unittest.main()
