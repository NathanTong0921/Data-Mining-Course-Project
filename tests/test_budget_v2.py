"""Synthetic integration checks for budget accounting and information flow."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer as RealVectorizer

from project import run_budget_v2 as runner
from project.run_experiments import (
    classification_metrics, feature_frame, partition_indices, random_order,
)


ROOT = Path(__file__).resolve().parents[1]


def protocol():
    return json.loads((ROOT / "project" / "budget_protocol_v2.json").read_text(encoding="utf-8"))


def synthetic_data():
    # Exact duplicate pairs deliberately exercise the outer group boundary.
    texts = [f"synthetic message token{i // 2:02d} example" for i in range(40)]
    data = pd.DataFrame({"id": [f"item_{i:02d}" for i in range(40)],
                         "cid": range(40), "text": texts,
                         "label": [(i // 2) % 2 for i in range(40)]})
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    data["raw_text_sha256"] = hashes
    data["clean_text_sha256"] = hashes
    return data


class BudgetV2Tests(unittest.TestCase):
    def test_imdb_extension_preserves_base_numerical_settings(self):
        base = runner.load_protocol()
        extension = runner.load_protocol("imdb")
        self.assertEqual(base["datasets"], ["sms", "agnews"])
        self.assertEqual(extension["datasets"], ["imdb"])
        self.assertEqual(extension["protocol_version"], "2026-11-06-budget-v2-imdb")
        self.assertEqual(extension["base_protocol_sha256"], runner.file_sha256(runner.PROTOCOL_PATH))
        for section in ("split", "features", "repair", "label_model", "downstream",
                        "planned_random_baseline"):
            self.assertEqual(extension[section], base[section])
        args = runner.parser().parse_args([
            "--dataset", "imdb", "--data", "data/imdb.csv", "--output", "outputs/imdb",
        ])
        self.assertEqual(args.dataset, "imdb")

    def run_instrumented(self, data, output):
        settings = protocol()
        features = feature_frame(data)
        train_idx, test_idx, _, _ = partition_indices(features, split_seed=settings["split"]["seed"])
        train = features.iloc[train_idx].reset_index(drop=True)
        test = features.iloc[test_idx].reset_index(drop=True)
        truth = dict(zip(data.id, data.label))
        order = random_order(train, 3)
        expected_ids = {b: train.iloc[order[:b]].id.tolist() for b in (2, 4)}
        traces = {"events": [], "selected": [], "repairs": [], "training": [],
                  "fit_text": [], "query_features": [], "rule_inputs": []}
        output.mkdir()
        args = SimpleNamespace(output=output, dataset="sms", budgets=[2, 4], seeds=[3],
                               label_model_epochs=2, solver_profile="author", solver_seconds=600,
                               startup_seconds=60, repair_seconds=600,
                               split_seed=settings["split"]["seed"])
        test_case = self

        class TrackingVectorizer(RealVectorizer):
            def fit_transform(self, raw_documents, y=None):
                documents = list(raw_documents)
                traces["fit_text"].append(documents)
                test_case.assertEqual(documents, train.text.tolist())
                test_case.assertFalse(set(documents) & set(test.text))
                return super().fit_transform(documents, y)

        def selection_order(frame, seed):
            self.assertEqual(list(frame.columns), ["id", "cid", "text"])
            self.assertEqual(frame.id.tolist(), train.id.tolist())
            traces["query_features"].append(frame.to_dict("records"))
            return random_order(frame, seed)

        def apply(rules, frame):
            self.assertNotIn("label", frame.columns)
            self.assertNotIn("expected_label", frame.columns)
            self.assertTrue(set(frame.id) <= set(train.id))
            traces["rule_inputs"].append(frame.id.tolist())
            values = np.arange(len(frame), dtype=int) % 2
            if rules == ["repaired"]:
                values = 1 - values
            return np.column_stack([values, values])

        def weak_labels(matrix, *args, **kwargs):
            self.assertEqual(matrix.shape[0], len(train))
            return matrix[:, 0].copy(), {"label_model_status": "synthetic"}

        def choose_c(x, groups, paid_entries, *, seed, **kwargs):
            paid = deepcopy(paid_entries)
            budget = len(paid)
            self.assertIn(budget, (2, 4))
            self.assertEqual([r["id"] for r in paid], expected_ids[budget])
            self.assertEqual({r["id"]: r["label"] for r in paid},
                             {sample_id: truth[sample_id] for sample_id in expected_ids[budget]})
            self.assertEqual(x.shape[0], len(train))
            self.assertEqual(len(groups), len(train))
            self.assertTrue(all(r["position"] == int(np.flatnonzero(train.id == r["id"])[0]) for r in paid))
            traces["selected"].append(paid)
            traces["events"].append(("select", budget))
            # Distinct choices make accidental global reuse across budgets visible.
            c_value = 100.0 if budget == 2 else 10000.0
            return {"status": "selected", "selected_C": c_value, "paid_count": budget,
                    "paid_ids": expected_ids[budget], "new_label_queries": 0,
                    "candidate_results": [], "folds": [], "fallback_reason": None}

        def repair(dataset, queried, *, seed, output, **kwargs):
            self.assertEqual(set(queried.columns), {"id", "cid", "text", "label"})
            budget = len(queried)
            self.assertEqual(queried.id.tolist(), expected_ids[budget])
            self.assertEqual(queried.label.tolist(), [truth[i] for i in expected_ids[budget]])
            self.assertEqual(len(traces["selected"]), len(traces["repairs"]) + 1)
            traces["events"].append(("repair", budget))
            traces["repairs"].append(queried.to_dict("records"))
            return ["repaired"], {"status": "repaired", "query_count": budget,
                "target_match_rate": 1.0, "target_mismatch_count": 0,
                "nodes_before_total": 2, "nodes_after_total": 4,
                "modification_examples": [], "rule_cases": [],
                "solver": {"status": "Optimal", "valid": True, "objective_flips": 1},
                "repair_seconds": 0.0, "total_seconds": 0.0}

        def train_model(x_train, x_test, weak, gold, method, c_value):
            gold = dict(gold)
            self.assertEqual(x_train.shape[0], len(train))
            self.assertEqual(x_test.shape[0], len(test))
            if method == "Weak":
                self.assertEqual(gold, {})
                self.assertEqual(c_value, settings["downstream"]["zero_query_Weak_C"])
            else:
                self.assertEqual(c_value, 100.0 if len(gold) == 2 else 10000.0)
                self.assertEqual({train.iloc[p].id: y for p, y in gold.items()},
                                 {i: truth[i] for i in expected_ids[len(gold)]})
            positions, targets, weights, detail = runner.source_targets(weak, gold, method, True)
            traces["training"].append({"method": method, "C": c_value, "gold": gold,
                "positions": positions.tolist(), "targets": targets.tolist(),
                "weights": weights.tolist(), "weak": np.asarray(weak).tolist()})
            traces["events"].append(("train", method, len(gold)))
            detail.update(C=float(c_value), classifier_status="synthetic", classifier_seconds=0.,
                          convergence_warnings=[], class_balanced_within_source=True)
            return np.zeros(x_test.shape[0], dtype=int), detail

        def evaluate(y, predictions, dataset):
            # No score may be observed between budgets or between the methods.
            self.assertEqual(len(traces["training"]), 7)
            self.assertEqual(len(traces["repairs"]), 2)
            np.testing.assert_array_equal(y, data.iloc[test_idx].label.to_numpy())
            traces["events"].append(("evaluate",))
            return classification_metrics(y, predictions, dataset)

        with ExitStack() as stack:
            for name, replacement in {
                "TfidfVectorizer": TrackingVectorizer, "random_order": selection_order,
                "build_rules": lambda dataset: ["original"], "apply_rules": apply,
                "fit_weak_labels": weak_labels, "select_c_from_paid_gold": choose_c,
                "repair_in_worker": repair, "train_predict_balanced": train_model,
                "classification_metrics": evaluate,
            }.items():
                stack.enter_context(patch.object(runner, name, replacement))
            rows = runner.run_budget(args, data.copy(deep=True), settings)
        ledger = [json.loads(line) for line in (output / "seed_3" / "query_ledger.jsonl").read_text().splitlines()]
        self.assertEqual([r["id"] for r in ledger], expected_ids[4])
        self.assertEqual([r["cumulative_unique_queries"] for r in ledger], [1, 2, 3, 4])
        self.assertEqual([r["checkpoint"] for r in ledger], [2, 2, 4, 4])
        self.assertEqual(len(rows), 7)
        self.assertEqual({r["query_count"] for r in rows if r["method"] == "Weak"}, {0})
        for budget in (2, 4):
            cell = [r for r in rows if r["budget"] == budget]
            self.assertEqual({r["method"] for r in cell}, {"Direct", "Weak+Gold", "Repair+Gold"})
            self.assertEqual({r["query_count"] for r in cell}, {budget})
        self.assertEqual(len(traces["fit_text"]), 1)
        return traces, train_idx, test_idx, order[:4]

    def test_same_paid_prefix_and_shared_c_are_used_before_any_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_instrumented(synthetic_data(), Path(tmp) / "run")

    def test_unqueried_and_test_labels_cannot_change_method_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = synthetic_data()
            first, train_idx, test_idx, paid_positions = self.run_instrumented(data, Path(tmp) / "first")
            altered = data.copy(deep=True)
            paid_source_indices = set(train_idx[paid_positions].tolist())
            unobserved = [i for i in data.index if i not in paid_source_indices]
            altered.loc[unobserved, "label"] = 1 - altered.loc[unobserved, "label"]
            second, _, _, _ = self.run_instrumented(altered, Path(tmp) / "counterfactual")
            for key in ("selected", "repairs", "training", "query_features", "rule_inputs", "fit_text"):
                self.assertEqual(first[key], second[key], key)
            self.assertTrue(set(test_idx).issubset(set(unobserved)))

    def test_balanced_classifier_consumes_gold_overrides_once(self):
        train = csr_matrix(np.eye(6))
        test = csr_matrix(np.ones((2, 6)))
        weak = np.array([0, 1, -1, 0, 1, -1])
        gold = {0: 1, 2: 0}
        calls = []

        class FakeModel:
            coef_ = np.ones((1, 6))
            intercept_ = np.zeros(1)
            n_iter_ = np.array([1])

            def predict(self, matrix):
                return np.zeros(matrix.shape[0], dtype=int)

        def fit(x, y, weights, c_value):
            positions = x.toarray().argmax(axis=1).tolist()
            self.assertEqual(positions, [0, 2, 1, 3, 4])
            self.assertEqual(y.tolist(), [1, 0, 1, 0, 1])
            self.assertEqual(len(positions), len(set(positions)))
            self.assertEqual(c_value, 10000.)
            self.assertAlmostEqual(weights[:2].sum(), .5)
            self.assertAlmostEqual(weights[2:].sum(), .5)
            self.assertAlmostEqual(weights[2:][y[2:] == 0].sum(), .25)
            self.assertAlmostEqual(weights[2:][y[2:] == 1].sum(), .25)
            calls.append(True)
            return FakeModel(), []

        with patch.object(runner, "fit_model", side_effect=fit):
            prediction, detail = runner.train_predict_balanced(train, test, weak, gold, "Repair+Gold", 10000.)
        self.assertEqual(calls, [True])
        self.assertEqual(len(prediction), 2)
        self.assertEqual(detail["n_gold"], 2)
        self.assertEqual(detail["n_weak"], 3)

    def test_classifier_does_not_acquire_labels_for_empty_or_one_class_input(self):
        train = csr_matrix(np.eye(4))
        test = csr_matrix(np.ones((2, 4)))
        with patch.object(runner, "fit_model", side_effect=AssertionError("A binary fit is unavailable")):
            one, _ = runner.train_predict_balanced(train, test, np.full(4, -1), {2: 1}, "Direct", 1000.)
            empty, _ = runner.train_predict_balanced(train, test, np.full(4, -1), {}, "Weak", 1000.)
        self.assertEqual(one.tolist(), [1, 1])
        self.assertEqual(empty.tolist(), [-1, -1])

    def test_nonempty_output_rejected_without_changing_existing_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "existing"
            output.mkdir()
            status = output / "status.json"
            original = b'{"status":"historical"}\n'
            status.write_bytes(original)
            with patch.object(runner, "load_data", side_effect=AssertionError("Must reject before data load")):
                with self.assertRaises(FileExistsError):
                    runner.main(["--dataset", "sms", "--data", "does_not_exist.csv", "--output", str(output)])
            self.assertEqual(status.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
