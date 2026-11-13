import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project import summarize_imdb_completion as summary
from project.portable_paths import PortablePaths


def sample_rows():
    return [dict(dataset='imdb',split_seed=20261012,policy=p,seed=s,budget=b,method=m,
                 representation='snorkel' if m=='repaired' else 'tfidf',
                 fair_query_budget=p in summary.MAIN,selected_feedback_count=b,
                 truth_inspected_count=b if p in summary.MAIN else 39998,
                 macro_f1=b/200 + .01*s + .001*summary.METHODS.index(m))
            for p in summary.MAIN+summary.ORACLE for s in summary.SEEDS
            for b in summary.BUDGETS for m in summary.METHODS]


class CompletionSummaryTests(unittest.TestCase):
    def test_complete_grid_auc_and_paired_arithmetic(self):
        rows,tables=summary.sampling_tables(sample_rows())
        self.assertEqual(len(rows),480)
        self.assertEqual(len(tables['auc_per_seed.csv']),80)
        self.assertEqual(len(tables['paired_auc_per_seed.csv']),20)
        self.assertEqual(len(tables['policy_auc_effects_per_seed.csv']),60)
        self.assertTrue(all(r['n_seeds']==5 for r in tables['auc_summary.csv']))
        for row in tables['auc_per_seed.csv']:
            self.assertNotIn(row['policy'],summary.ORACLE)
            expected=85/200 + .01*row['seed'] + .001*summary.METHODS.index(row['method'])
            self.assertAlmostEqual(row['normalized_auc'],expected)
        for row in tables['paired_auc_per_seed.csv']:
            self.assertAlmostEqual(row['repair_minus_weak_gold'],.001)
            self.assertAlmostEqual(row['repair_minus_direct'],.002)

    def test_missing_seed_budget_or_duplicate_rejected(self):
        rows=sample_rows()
        for bad in (rows[:-1],rows+[copy.deepcopy(rows[0])],
                    [r for r in rows if r['seed']!=5], [r for r in rows if r['budget']!=50]):
            with self.assertRaises(ValueError):
                summary.sampling_tables(bad)

    def test_oracle_misrepresented_as_paid_rejected(self):
        rows=sample_rows()
        rows[-1]['fair_query_budget']=True
        with self.assertRaises(ValueError):
            summary.sampling_tables(rows)

    def test_partial_or_unverified_input_rejected(self):
        for audit,status in (({'status':'passed'},{'status':'running'}),
                             ({'status':'failed'},{'status':'completed'}),
                             ({'status':'passed'},{'status':'paused_by_user'})):
            with self.assertRaises(ValueError):
                summary.require_completed(audit,status)

    def test_means_refuse_missing_seed(self):
        rows=[dict(seed=s,macro_f1=.1*s,method='Direct') for s in range(1,5)]
        with self.assertRaises(ValueError):
            summary.five_seed_means(rows,('method',))

    def test_repair_status_counted_once_and_fallback_disclosed(self):
        rows=sample_rows()
        for row in rows:
            row['repair_status']='repaired'
        diagnostics=[dict(policy=r['policy'],seed=r['seed'],budget=r['budget'],status='repaired')
                     for r in rows if r['method']=='repaired']
        diagnostics[-1].update(status='fallback_original',fallback_reason='tree_worker_repair_timeout')
        key=tuple(diagnostics[-1][k] for k in ('policy','seed','budget'))
        for row in rows:
            if tuple(row[k] for k in ('policy','seed','budget'))==key:
                row['repair_status']='fallback_original'
        normalized,counts=summary.repair_outcomes(rows,diagnostics)
        self.assertEqual(len(normalized),120)
        self.assertEqual(sum(r['conditions'] for r in counts),120)
        self.assertEqual(sum(r['fallback_original'] for r in counts),1)
        self.assertIn('tree_worker_repair_timeout',summary.fallback_note(normalized))
        with self.assertRaises(ValueError):
            summary.repair_outcomes(rows,diagnostics+[diagnostics[0]])
        diagnostics[-1]['fallback_reason']=''
        with self.assertRaises(ValueError):
            summary.repair_outcomes(rows,diagnostics)

    def test_cost_status_counts_six_conditions_not_72_components(self):
        diagnoses=[dict(policy=p,seed=1,budget=b,repair_status='repaired')
                   for p in summary.MAIN[:3] for b in (50,150)]
        components=[dict(r) for r in diagnoses for _ in range(12)]
        normalized,counts=summary.repair_outcomes(components,diagnoses,cost=True)
        self.assertEqual(len(normalized),6)
        self.assertEqual(sum(r['repaired'] for r in counts),6)

    def test_recovery_views_preserve_main_results_and_five_seed_means(self):
        original = sample_rows()
        policy = 'predicted_stratified'
        rows = [{**r,'view':view} for view in ('as_executed','recovery_sensitivity')
                for r in original if r['policy']==policy]
        for row in rows:
            if (row['view'],row['seed'],row['budget'],row['method']) == ('recovery_sensitivity',4,50,'Repair+Gold'):
                row['macro_f1'] += .05
        tables = summary.recovery_sensitivity(rows, original, {(policy,4,50)})
        self.assertEqual(len(tables['recovery_sensitivity_per_seed.csv']),160)
        self.assertEqual(len(tables['recovery_sensitivity_auc_per_seed.csv']),40)
        means = {r['view']:r['macro_f1_mean'] for r in tables['recovery_sensitivity_five_seed_means.csv']
                 if r['budget']==50 and r['method']=='Repair+Gold'}
        self.assertAlmostEqual(means['recovery_sensitivity']-means['as_executed'],.01)
        self.assertTrue(all(r['query_seeds']==5 for r in tables['recovery_sensitivity_five_seed_means.csv']))
        for bad in ('as_executed','recovery_sensitivity'):
            changed=copy.deepcopy(rows)
            next(r for r in changed if r['view']==bad and r['method']=='Direct')['macro_f1'] += .02
            with self.assertRaisesRegex(ValueError,'unaffected or as-executed'):
                summary.recovery_sensitivity(changed,original,{(policy,4,50)})

    def test_recovery_oracle_never_enters_label_efficiency(self):
        original=sample_rows()
        rows=[{**r,'view':view} for view in ('as_executed','recovery_sensitivity')
              for r in original if r['policy']=='oracle_paper_feedback']
        tables=summary.recovery_sensitivity(rows,original,set())
        self.assertEqual(tables['recovery_sensitivity_auc_per_seed.csv'],[])
        self.assertEqual(tables['recovery_sensitivity_auc_summary.csv'],[])


class SamplingSourceIntegrityTests(unittest.TestCase):
    """Synthetic sealed files only; no experiment runs or training imports."""

    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / '.test_artifacts'
        temporary_root.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='imdb_summary_', dir=temporary_root)
        self.root = Path(temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(temporary_root.resolve()))
        self.addCleanup(temporary.cleanup)
        paths = PortablePaths(self.root, legacy_roots=['Z:/previous/project'])
        self.enterContext(patch.object(summary, 'repo_path', side_effect=paths.resolve))
        self.enterContext(patch.object(summary, 'repo_relative', side_effect=paths.serialize))
        self.sources = [
            {'kind': 'A2_random_reused', 'path': 'outputs/robustness_extension_20261110/imdb_20261012',
             'status': 'passed'},
            {'kind': 'active', 'path': 'outputs/imdb_completion_20261110/active', 'status': 'passed'},
            {'kind': 'revision', 'path': 'outputs/imdb_completion_20261110/sampling', 'status': 'passed'},
        ]
        fingerprints = {}
        for source in self.sources:
            name = source['path'] + '/status.json'
            fingerprints[name] = self.write(name, json.dumps({'status': 'completed'}))
        self.artifact = self.sources[1]['path'] + '/saved_prediction.csv'
        fingerprints[self.artifact] = self.write(self.artifact, 'id,prediction\n1,0\n')
        self.audit = {'status': 'passed', 'sources': self.sources, 'input_sha256': fingerprints}

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_completed_sources_and_legacy_alias_seals_are_recorded(self):
        audit = copy.deepcopy(self.audit)
        digest = audit['input_sha256'].pop(self.artifact)
        audit['input_sha256']['Z:/previous/project/' + self.artifact] = digest
        inputs = summary.Inputs()
        inputs.sampling_sources(audit)
        self.assertEqual(inputs.hashes, self.audit['input_sha256'])

    def test_stale_passed_report_rejects_changed_source_status(self):
        status = self.sources[2]['path'] + '/status.json'
        self.write(status, json.dumps({'status': 'running'}))
        with self.assertRaisesRegex(ValueError, 'Changed verified input'):
            summary.Inputs().sampling_sources(self.audit)

    def test_even_sealed_running_source_cannot_be_called_complete(self):
        status = self.sources[1]['path'] + '/status.json'
        self.audit['input_sha256'][status] = self.write(status, json.dumps({'status': 'running'}))
        with self.assertRaisesRegex(ValueError, 'Partial/running input'):
            summary.Inputs().sampling_sources(self.audit)

    def test_stale_passed_report_rejects_changed_prediction(self):
        self.write(self.artifact, 'id,prediction\n1,1\n')
        with self.assertRaisesRegex(ValueError, 'Changed verified input'):
            summary.Inputs().sampling_sources(self.audit)

    def test_unsealed_source_status_is_rejected(self):
        del self.audit['input_sha256'][self.sources[1]['path'] + '/status.json']
        with self.assertRaisesRegex(ValueError, 'Sampling source status is not sealed'):
            summary.Inputs().sampling_sources(self.audit)

    def test_a2_without_provenance_path_still_requires_canonical_seal(self):
        del self.sources[0]['path']
        inputs = summary.Inputs()
        inputs.sampling_sources(self.audit)
        self.assertEqual(inputs.hashes, self.audit['input_sha256'])
        del self.audit['input_sha256']['outputs/robustness_extension_20261110/imdb_20261012/status.json']
        with self.assertRaisesRegex(ValueError, 'Sampling source status is not sealed'):
            summary.Inputs().sampling_sources(self.audit)


if __name__ == '__main__':
    unittest.main()
