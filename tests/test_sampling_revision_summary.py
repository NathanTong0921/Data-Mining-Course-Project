import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from project import summarize_sampling_revision as report
from project.summarize_sampling_revision import normalize_row, paired_table, score


class SamplingReportTests(unittest.TestCase):
    def test_oracle_cannot_be_mislabelled_as_paid_budget(self):
        row = dict(policy='oracle_paper_feedback', budget=50, query_count=50,
                   truth_inspected_count=50, selected_feedback_count=50,
                   fair_query_budget=False, comparison_regime='oracle_diagnostic')
        with self.assertRaisesRegex(ValueError, 'annotation accounting'):
            normalize_row(row, legacy=False)

    def test_oracle_inspection_count_preserved(self):
        row = dict(policy='oracle_paper_feedback', budget=50, query_count=4000,
                   truth_inspected_count=4000, selected_feedback_count=50,
                   fair_query_budget=False, comparison_regime='oracle_diagnostic')
        self.assertEqual(normalize_row(row, legacy=False)['query_count'], 4000)

    def test_abstentions_are_not_removed_from_test_denominator(self):
        measured = score([0, 0, 1, 1], [0, -1, 1, -1])
        self.assertAlmostEqual(measured['macro_f1'], 2 / 3)
        self.assertEqual(measured['accuracy'], .5)
        self.assertEqual(measured['recall_class_1'], .5)

    def test_pairs_reject_different_annotation_sets(self):
        rows = []
        for method in ('repaired', 'Direct', 'Weak+Gold', 'Repair+Gold'):
            rows.append(dict(dataset='sms', split_seed=20261012, comparison_regime='budget_matched',
                policy='random', seed=1, budget=50, method=method, C=1000, macro_f1=.8,
                paid_ids_sha256='other' if method == 'Repair+Gold' else 'same', query_count=50,
                selected_feedback_count=50, truth_inspected_count=50, fair_query_budget=True))
        with self.assertRaisesRegex(ValueError, 'paid_ids'):
            paired_table(rows)


class SealedFeedbackTests(unittest.TestCase):
    def fixture(self, root, legacy=False):
        self.paths = report.project_paths(root)
        self.run = root / 'run'
        self.legacy = legacy
        self.ids = [f'id{i}' for i in range(90)]
        self.test_ids = [f'test{i}' for i in range(4)]
        self.truth = pd.DataFrame({'id': self.ids + self.test_ids,
            'label': [i % 2 for i in range(90)] + [0, 0, 1, 1]}).set_index('id')
        self.split = {'train_ids': self.ids, 'test_ids': self.test_ids}
        self.original = np.array([-1, 0, 1] * 30)
        baseline = self.run / 'baseline'
        baseline.mkdir(parents=True)
        np.savez_compressed(baseline / 'cache.npz', ids=np.array(self.ids), weak_labels=self.original,
                            lf_matrix=self.original[:, None])
        self.base_rows = []
        for method, rep in [('original', 'snorkel'), ('Weak', 'tfidf')]:
            path = baseline / f'{rep}_{method}_predictions.csv'
            pred = [0, -1, 1, 0]
            pd.DataFrame({'id': self.test_ids, 'prediction': pred}).to_csv(path, index=False)
            row = dict(dataset='sms', split_seed=20261012, budget=0, method=method, representation=rep,
                prediction_file=path.relative_to(self.run).as_posix(), prediction_sha256=report.sha(path))
            if not legacy:
                row['prediction_path_base'] = 'run_root'
            self.base_rows.append({**row, **score([0, 0, 1, 1], pred)})
        self.write_seal(baseline, {'rows': self.base_rows})

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def write_seal(self, folder, payload):
        files = {(p.relative_to(folder).as_posix() if self.legacy else self.paths.serialize(p)): report.sha(p)
                 for p in folder.rglob('*') if p.is_file() and p.name != 'complete.json'}
        self.write(folder / 'complete.json', {**payload, 'files': files})

    def audit(self):
        return report.RunAudit(self.paths, self.run, self.legacy, self.split, self.truth, 'sms', {})

    def make_paper_cell(self, budget=50):
        self.policy = 'oracle_paper_feedback'
        folder = self.run / f'policy_{self.policy}/seed_1'
        labels = self.truth.loc[self.ids, 'label'].to_numpy()
        covered = np.flatnonzero(self.original != -1).tolist()
        correct = [p for p in covered if self.original[p] == labels[p]]
        wrong = [p for p in covered if self.original[p] != labels[p]]
        correct = pd.Series(correct).sample(frac=1, random_state=1).tolist()
        wrong = pd.Series(wrong).sample(frac=1, random_state=1).tolist()
        plan = dict(policy=self.policy, seed=1, fair_query_budget=False, truth_inspected_count=60,
            truth_inspected_ids_sha256=report.value_sha([self.ids[p] for p in covered]),
            training_ids_sha256=report.value_sha(self.ids), original_predictions_sha256=report.value_sha(self.original.tolist()),
            order=[p for pair in zip(correct, wrong) for p in pair],
            stratum_positions={'correct': correct, 'wrong': wrong},
            information_access='training_truth_privileged', test_truth_access=False)
        self.write(folder / 'oracle_plan.json', plan)
        ledger = []
        for b in (20, budget):
            selected_pos = correct[:b // 2] + wrong[:b // 2]
            selected_ids = [self.ids[p] for p in selected_pos]
            for sid in selected_ids:
                if sid not in [r['id'] for r in ledger]:
                    ledger.append(dict(id=sid, label=int(self.truth.loc[sid, 'label']), seed=1, policy=self.policy,
                        cumulative_selected_feedback_count=len(ledger) + 1, truth_inspected_count=60))
            self.write(folder / f'acquisition/feedback_{b}.json', dict(selected_positions=selected_pos,
                selected_ids=selected_ids, selected_feedback_count=b, policy=self.policy, seed=1,
                record=dict(fair_query_budget=False, truth_inspected_count=60, oracle_plan_sha256=report.value_sha(plan))))
        (folder / 'feedback_ledger.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in ledger), encoding='utf-8')
        self.cell_folder = folder / f'budget_{budget}'
        self.attempt = self.cell_folder / 'attempt_000'
        lookup = {r['id']: r for r in ledger}
        paid = [{**lookup[sid], 'position': self.ids.index(sid)} for sid in selected_ids]
        self.write(self.attempt / 'paid_prefix.json', paid)
        self.write(self.attempt / 'C_selection.json', dict(paid_ids=selected_ids, paid_count=budget,
            new_label_queries=0, selected_C=100, candidate_C=[100, 1000, 10000]))
        model_rows = []
        for method in report.METHODS:
            rep = 'snorkel' if method == 'repaired' else 'tfidf'
            path = self.attempt / f'{rep}_{method.replace("+", "_")}_predictions.csv'
            prediction = [0, 0, 1, 1]
            pd.DataFrame({'id': self.test_ids, 'prediction': prediction}).to_csv(path, index=False)
            row = dict(dataset='sms', split_seed=20261012, policy=self.policy, seed=1, budget=budget,
                method=method, representation=rep, fair_query_budget=False, query_count=60,
                truth_inspected_count=60, selected_feedback_count=budget, comparison_regime='oracle_diagnostic',
                paid_ids_sha256=report.value_sha(selected_ids), prediction_file=path.relative_to(self.run).as_posix(),
                prediction_path_base='run_root', prediction_sha256=report.sha(path))
            if method != 'repaired':
                row['C'] = 100
            model_rows.append({**row, **score([0, 0, 1, 1], prediction)})
        self.payload = {'rows': model_rows, 'paid_ids_sha256': report.value_sha(selected_ids)}
        self.write_seal(self.cell_folder, self.payload)
        return model_rows, ledger, paid

    def temp(self):
        return tempfile.TemporaryDirectory(dir=report.ROOT / '.test_artifacts')

    def test_both_seal_path_schemas_and_baseline_hashes_are_checked(self):
        for legacy in (False, True):
            with self.temp() as directory:
                self.fixture(Path(directory).resolve(), legacy)
                audit = self.audit()
                _, files = audit.seal(self.run / 'baseline')
                audit.prediction(self.base_rows[0], audit.baseline_rows['original'], files)
                self.assertTrue(all(not Path(p).is_absolute() for p in audit.fingerprints))
                (self.run / 'baseline/cache.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    self.audit()

    def test_wrong_baseline_ids_and_metadata_are_rejected(self):
        with self.temp() as directory:
            self.fixture(Path(directory).resolve())
            audit = self.audit()
            _, files = audit.seal(self.run / 'baseline')
            altered = {**self.base_rows[0], 'dataset': 'agnews'}
            with self.assertRaisesRegex(ValueError, 'metadata'):
                audit.prediction(altered, audit.baseline_rows['original'], files)
            path = self.run / self.base_rows[0]['prediction_file']
            pd.DataFrame({'id': list(reversed(self.test_ids)), 'prediction': [0, -1, 1, 0]}).to_csv(path, index=False)
            self.base_rows[0]['prediction_sha256'] = report.sha(path)
            self.write_seal(self.run / 'baseline', {'rows': self.base_rows})
            audit = self.audit()
            _, files = audit.seal(self.run / 'baseline')
            with self.assertRaisesRegex(ValueError, 'IDs/schema'):
                audit.prediction(self.base_rows[0], audit.baseline_rows['original'], files)
            with self.assertRaisesRegex(ValueError, 'Unsafe relative'):
                report.relative_file(self.paths, self.run, '../escape.csv')

    def test_paper_oracle_uses_budget_specific_order_not_ledger_prefix(self):
        with self.temp() as directory:
            self.fixture(Path(directory).resolve())
            rows, ledger, paid = self.make_paper_cell()
            self.assertNotEqual([r['id'] for r in ledger], [r['id'] for r in paid])
            audit = self.audit()
            saved, files, selected = audit.cell(rows[0])
            self.assertEqual(selected, [r['id'] for r in paid])
            audit.prediction(rows[0], saved['repaired'], files)
            self.write(self.attempt / 'paid_prefix.json', [{**r, 'position': self.ids.index(r['id'])} for r in ledger])
            self.write_seal(self.cell_folder, self.payload)
            with self.assertRaisesRegex(ValueError, 'Ordered paid prefix'):
                self.audit().cell(rows[0])

    def test_wrong_C_is_rejected_even_if_file_hashes_are_consistent(self):
        with self.temp() as directory:
            self.fixture(Path(directory).resolve())
            rows, _, _ = self.make_paper_cell()
            path = self.attempt / 'C_selection.json'
            cv = report.read(path)
            cv['selected_C'] = 1000
            self.write(path, cv)
            self.write_seal(self.cell_folder, self.payload)
            with self.assertRaisesRegex(ValueError, 'Route C differs'):
                self.audit().cell(rows[0])

    def test_wrong_oracle_cost_and_paid_positions_rejected(self):
        with self.temp() as directory:
            self.fixture(Path(directory).resolve())
            rows, _, paid = self.make_paper_cell()
            plan_path = self.run / f'policy_{self.policy}/seed_1/oracle_plan.json'
            original_plan = report.read(plan_path)
            self.write(plan_path, {**original_plan, 'truth_inspected_count': 90})
            with self.assertRaisesRegex(ValueError, 'inspection identity/cost'):
                self.audit().cell(rows[0])
            self.write(plan_path, original_plan)
            paid[0]['position'] = (paid[0]['position'] + 1) % 90
            self.write(self.attempt / 'paid_prefix.json', paid)
            self.write_seal(self.cell_folder, self.payload)
            with self.assertRaisesRegex(ValueError, 'position/label'):
                self.audit().cell(rows[0])

    def test_true_class_oracle_checks_full_pool_and_round_robin_order(self):
        with self.temp() as directory:
            self.fixture(Path(directory).resolve())
            labels = self.truth.loc[self.ids, 'label'].to_numpy()
            order = np.random.default_rng(1).permutation(90).tolist()
            classes = {str(v): [p for p in order if labels[p] == v] for v in (0, 1)}
            sequence = [p for pair in zip(classes['0'], classes['1']) for p in pair]
            plan = dict(policy='oracle_true_stratified', seed=1, fair_query_budget=False,
                test_truth_access=False, information_access='training_truth_privileged', truth_inspected_count=90,
                truth_inspected_ids_sha256=report.value_sha(self.ids), training_ids_sha256=report.value_sha(self.ids),
                original_predictions_sha256=report.value_sha(self.original.tolist()), order=sequence,
                stratum_positions=classes)
            path = self.run / 'policy_oracle_true_stratified/seed_1/oracle_plan.json'
            self.write(path, plan)
            self.assertEqual(self.audit().plan('oracle_true_stratified', 1), plan)
            plan['order'][0], plan['order'][1] = plan['order'][1], plan['order'][0]
            self.write(path, plan)
            with self.assertRaisesRegex(ValueError, 'strata/order'):
                self.audit().plan('oracle_true_stratified', 1)


if __name__ == '__main__':
    unittest.main()
