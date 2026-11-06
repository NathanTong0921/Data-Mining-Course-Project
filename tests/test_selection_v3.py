"""Synthetic v3 orchestration tests; no repair solver or real data experiments."""
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr
from sklearn.feature_extraction.text import TfidfVectorizer as RealVectorizer

from project import run_budget_v2 as v2
from project import run_selection_v3 as runner
from project.query_selection import FrozenRuleSelector as RealSelector
from project.run_experiments import QueryOracle as RealOracle
from project.run_experiments import classification_metrics, feature_frame, partition_indices, random_order, save_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def synthetic_data():
    # Duplicate pairs exercise grouped split and duplicate-text acquisition.
    texts = [f"synthetic message token{i // 2:03d} example topic{i % 7}" for i in range(100)]
    texts[1] = texts[0]
    frame = pd.DataFrame({"id": [f"item_{i:03d}" for i in range(100)],
                          "cid": range(100), "text": texts,
                          "label": [i % 2 for i in range(100)]})
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    frame["raw_text_sha256"] = hashes
    frame["clean_text_sha256"] = hashes
    return frame


class SelectionV3Tests(unittest.TestCase):
    def run_instrumented(self, data, output, policies=None, module=runner, use_main=False, budgets=None):
        selection, base = runner.load_protocol()
        policies = list(runner.POLICIES if policies is None else policies)
        budgets = [20, 50] if budgets is None else budgets
        train_idx, test_idx, _, _ = partition_indices(feature_frame(data), split_seed=base["split"]["seed"])
        train = feature_frame(data).iloc[train_idx].reset_index(drop=True)
        test = feature_frame(data).iloc[test_idx].reset_index(drop=True)
        train_ids = train.id.tolist()
        truth = dict(zip(data.id, data.label))
        expected_count = 1 + 3 * len(budgets) * len(policies)
        traces = {"events": [], "training": {}, "cv": {}, "repair": {},
                  "selectors": {}, "decisions": {}, "fit_text": [], "paid_by_policy": {}}
        current = {"policy": None}
        testcase = self
        args = SimpleNamespace(output=output, dataset="sms", budgets=budgets, seeds=[1],
                               policies=policies, label_model_epochs=500, solver_profile="author",
                               solver_seconds=600, startup_seconds=60, repair_seconds=600)
        if not use_main:
            output.mkdir()

        class TrackingVectorizer(RealVectorizer):
            def fit_transform(self, documents, y=None):
                documents = list(documents)
                testcase.assertEqual(documents, train.text.tolist())
                testcase.assertFalse(set(documents) & set(test.text))
                traces["fit_text"].append(documents)
                return super().fit_transform(documents, y)

        def original_matrix():
            position = np.arange(len(train))
            first = position % 2
            matrix = np.column_stack([first, np.where(position % 3, first, 1 - first), first])
            matrix[position % 5 == 0] = -1
            return matrix

        class TrackingSelector:
            def __init__(self, ids, features_csr, lf_matrix, *, seed, policy, random_order):
                testcase.assertEqual(ids, train_ids)
                testcase.assertTrue(isspmatrix_csr(features_csr))
                np.testing.assert_array_equal(lf_matrix, original_matrix())
                testcase.assertEqual(features_csr.shape[0], len(train))
                traces["selectors"][policy] = {"ids": ids.copy(), "features": features_csr.toarray().tolist(),
                                               "lf_matrix": lf_matrix.tolist(), "order": random_order.tolist()}
                self.policy = policy
                self.inner = RealSelector(ids, features_csr, lf_matrix, seed=seed,
                                          policy=policy, random_order=random_order)

            def select(self, paid_ids, batch_size, *, batch_index):
                testcase.assertTrue(all(isinstance(value, str) for value in paid_ids))
                testcase.assertEqual(len(paid_ids), len(set(paid_ids)))
                choice = self.inner.select(paid_ids, batch_size, batch_index=batch_index)
                traces["decisions"][(self.policy, batch_index)] = {
                    "paid_ids": paid_ids.copy(), "selected_ids": choice["selected_ids"],
                    "selected_positions": choice["selected_positions"]}
                traces["events"].append(("select", self.policy, batch_index))
                return choice

        class TrackingOracle(RealOracle):
            def __init__(self, labels, ledger, seed):
                self.policy = ledger.parent.parent.name.removeprefix("policy_") if module is runner else "random"
                self.batch = 0
                current["policy"] = self.policy
                super().__init__(labels, ledger, seed)

            def query(self, ids, *, purpose, checkpoint):
                before = self.query_count
                if module is runner:
                    path = self._ledger.parent / "acquisition" / f"batch_{self.batch:03d}.json"
                    testcase.assertTrue(path.exists(), "Decision must be persisted before label reveal")
                    decision = read(path)
                    testcase.assertEqual(decision["selected_ids"], ids)
                    testcase.assertEqual(decision["paid_count_before"], before)
                    testcase.assertTrue(decision["saved_before_query"])
                    testcase.assertEqual(decision["checkpoint"], checkpoint)
                    traces["events"].append(("persisted_before_reveal", self.policy, self.batch))
                values = super().query(ids, purpose=purpose, checkpoint=checkpoint)
                entries = [json.loads(line) for line in self._ledger.read_text().splitlines()]
                if module is runner:
                    selected_time = datetime.fromisoformat(decision["selection_completed_utc"])
                    testcase.assertTrue(all(selected_time <= datetime.fromisoformat(row["first_query_utc"])
                                            for row in entries[before:]))
                traces["paid_by_policy"][self.policy] = [entry["id"] for entry in entries]
                traces["events"].append(("query", self.policy, self.query_count))
                self.batch += 1
                return values

        def apply(rules, frame):
            self.assertEqual(list(frame.columns), ["id", "cid", "text"])
            self.assertEqual(frame.id.tolist(), train_ids)
            matrix = original_matrix()
            if rules == ["repaired"]:
                covered = matrix != -1
                matrix[covered] = 1 - matrix[covered]
            return matrix

        def choose_c(x, groups, paid, *, seed, **kwargs):
            policy = current["policy"]
            ids = traces["paid_by_policy"][policy]
            self.assertEqual([entry["id"] for entry in paid], ids)
            self.assertEqual([entry["label"] for entry in paid], [truth[i] for i in ids])
            self.assertEqual(x.shape[0], len(train))
            self.assertEqual(len(groups), len(train))
            traces["cv"][(policy, len(paid))] = deepcopy(paid)
            traces["events"].append(("cv", policy, len(paid)))
            return {"status": "selected", "selected_C": 100 if len(paid) == 20 else 10000,
                    "paid_count": len(paid), "paid_ids": ids.copy(), "new_label_queries": 0}

        def repair(dataset, queried, *, seed, output, **kwargs):
            policy, budget = current["policy"], len(queried)
            ids = traces["paid_by_policy"][policy]
            self.assertEqual(set(queried.columns), {"id", "cid", "text", "label"})
            self.assertEqual(queried.id.tolist(), ids)
            self.assertEqual(queried.label.tolist(), [truth[i] for i in ids])
            self.assertIn((policy, budget), traces["cv"])
            self.assertEqual(kwargs["solver_profile"], "author")
            traces["repair"][(policy, budget)] = queried.to_dict("records")
            traces["events"].append(("repair", policy, budget))
            return ["repaired"], {"status": "partial_target_realization", "query_count": budget,
                "target_match_rate": .9, "target_mismatch_count": 1, "modification_examples": [],
                "solver": {"status": "Optimal", "valid": True}, "total_seconds": 0.}

        def train_model(x_train, x_test, weak, gold, method, c_value):
            budget = len(gold)
            policy = current["policy"] if method != "Weak" else None
            if method == "Weak":
                self.assertEqual(gold, {})
                self.assertEqual(c_value, 1000)
            else:
                ids = traces["paid_by_policy"][policy]
                self.assertEqual({train_ids[p]: label for p, label in gold.items()}, {i: truth[i] for i in ids})
                self.assertEqual(c_value, 100 if budget == 20 else 10000)
                np.testing.assert_array_equal(weak, (apply(["repaired"], train) if method == "Repair+Gold" else original_matrix())[:, 0])
            positions, targets, weights, detail = v2.source_targets(weak, gold, method, balance=True)
            traces["training"][(policy, budget, method)] = {"gold": dict(gold), "C": c_value,
                "positions": positions.tolist(), "targets": targets.tolist(), "weights": weights.tolist(),
                "weak": np.asarray(weak).tolist()}
            traces["events"].append(("fit", policy, budget, method))
            detail.update(C=float(c_value), classifier_status="synthetic", classifier_seconds=0.,
                          convergence_warnings=[], class_balanced_within_source=True)
            prediction = (np.arange(x_test.shape[0]) + int(targets.sum())) % 2
            return prediction, detail

        def evaluate(y, predictions, dataset):
            self.assertEqual(len(traces["training"]), expected_count)
            self.assertEqual(len(traces["repair"]), len(budgets) * len(policies))
            self.assertEqual(len(list(output.rglob("*_test_predictions.csv"))), expected_count)
            np.testing.assert_array_equal(y, data.iloc[test_idx].label.to_numpy())
            traces["events"].append(("evaluate",))
            return classification_metrics(y, predictions, dataset)

        patches = {"TfidfVectorizer": TrackingVectorizer, "QueryOracle": TrackingOracle,
                   "build_rules": lambda dataset: ["original"], "apply_rules": apply,
                   "fit_weak_labels": lambda matrix, epochs: (matrix[:, 0].copy(), {"label_model_status": "synthetic"}),
                   "select_c_from_paid_gold": choose_c, "repair_in_worker": repair,
                   "train_predict_balanced": train_model, "classification_metrics": evaluate}
        if module is runner:
            patches["FrozenRuleSelector"] = TrackingSelector
        with ExitStack() as stack:
            for name, replacement in patches.items():
                stack.enter_context(patch.object(module, name, replacement))
            if use_main:
                stack.enter_context(patch.object(runner, "load_data", return_value=(data.copy(deep=True), {"synthetic": True})))
                stack.enter_context(patch.object(runner, "validate_data_manifest", return_value={"synthetic": True}))
                rows = runner.main(["--data", "synthetic.csv", "--output", str(output), "--policies", *policies])
            elif module is runner:
                rows = runner.run_selection(args, data.copy(deep=True), selection, base)
            else:
                rows = v2.run_budget(args, data.copy(deep=True), base)
        self.assertEqual(len(rows), expected_count)
        first_evaluation = next(i for i, event in enumerate(traces["events"]) if event[0] == "evaluate")
        self.assertTrue(all(event[0] == "evaluate" for event in traces["events"][first_evaluation:]))
        for policy in policies:
            ids = traces["paid_by_policy"][policy]
            self.assertEqual(len(ids), max(budgets))
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(ids[:20], train.iloc[random_order(train, 1)[:20]].id.tolist())
            if policy == "random":
                self.assertEqual(ids, train.iloc[random_order(train, 1)[:max(budgets)]].id.tolist())
            for budget in budgets:
                methods = [row for row in rows if row["budget"] == budget and row.get("policy", "random") == policy]
                self.assertEqual({row["method"] for row in methods}, set(runner.METHODS))
                self.assertEqual({row["query_count"] for row in methods}, {budget})
                self.assertEqual(len({row["C"] for row in methods}), 1)
        return traces, rows, train_idx, test_idx

    def test_shared_prefix_c_and_event_order_with_reversed_policy_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, _, _, _ = self.run_instrumented(synthetic_data(), root / "first")
            second, _, _, _ = self.run_instrumented(synthetic_data(), root / "reverse", policies=list(reversed(runner.POLICIES)))
            for key in ("selectors", "decisions", "paid_by_policy", "training", "cv", "repair"):
                self.assertEqual(first[key], second[key], key)

    def test_never_queried_and_test_labels_do_not_change_training_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, root = synthetic_data(), Path(tmp)
            first, _, _, test_indices = self.run_instrumented(data, root / "first")
            paid_ids = set().union(*map(set, first["paid_by_policy"].values()))
            altered = data.copy(deep=True)
            altered.loc[~altered.id.isin(paid_ids), "label"] = 1 - altered.loc[~altered.id.isin(paid_ids), "label"]
            self.assertTrue(set(data.iloc[test_indices].id).isdisjoint(paid_ids))
            second, _, _, _ = self.run_instrumented(altered, root / "hidden_labels_flipped")
            for key in ("selectors", "decisions", "paid_by_policy", "training", "cv", "repair", "fit_text"):
                self.assertEqual(first[key], second[key], key)

    def test_all_gold_flips_leave_label_free_acquisition_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, root = synthetic_data(), Path(tmp)
            first, _, _, _ = self.run_instrumented(data, root / "first")
            altered = data.copy(deep=True)
            altered["label"] = 1 - altered.label
            second, _, _, _ = self.run_instrumented(altered, root / "all_labels_flipped")
            for key in ("selectors", "decisions", "paid_by_policy"):
                self.assertEqual(first[key], second[key], key)
            self.assertNotEqual(first["training"], second["training"])

    def test_random_policy_matches_v2_inputs_and_saved_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, data = Path(tmp), synthetic_data()
            old, old_rows, _, _ = self.run_instrumented(data, root / "v2", policies=["random"], module=v2)
            new, new_rows, _, _ = self.run_instrumented(data, root / "v3", policies=["random"])
            for key in ("training", "cv", "repair", "fit_text", "paid_by_policy"):
                self.assertEqual(old[key], new[key], key)
            self.assertEqual(read(root / "v2/split.json"), read(root / "v3/split.json"))
            for budget in (20, 50):
                for method in runner.METHODS:
                    filename = f"{method.replace('+', '_')}_test_predictions.csv"
                    self.assertEqual((root / f"v2/seed_1/budget_{budget}" / filename).read_bytes(),
                                     (root / f"v3/policy_random/seed_1/budget_{budget}" / filename).read_bytes())
            self.assertEqual([(r["method"], r["budget"], r["macro_f1"]) for r in old_rows],
                             [(r["method"], r["budget"], r["macro_f1"]) for r in new_rows])

    def test_main_saves_nested_protocol_hashes_and_complete_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            self.run_instrumented(synthetic_data(), output, use_main=True)
            config = read(output / "config.json")
            self.assertEqual(read(output / "status.json")["result_rows"], 13)
            self.assertEqual(config["protocol"], read(output / "protocol_snapshot.json"))
            self.assertEqual(config["base_protocol"], read(output / "base_protocol_snapshot.json"))
            for path, expected in config["source_sha256"].items():
                self.assertEqual(runner.file_sha256(runner.ROOT / path), expected)
            self.assertEqual(runner.file_sha256(output / "base_protocol_snapshot.json"), config["protocol"]["base_protocol_sha256"])
            self.assertTrue(set(runner.SOURCE_FILES) <= set(config["source_sha256"]))

    def test_invalid_requests_and_nonempty_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "existing"
            output.mkdir()
            old = output / "status.json"
            old.write_text('{"status":"historical"}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                runner.main(["--data", "missing.csv", "--output", str(output)])
            self.assertEqual(read(old), {"status": "historical"})
            with self.assertRaises(ValueError):
                runner.main(["--data", "missing.csv", "--output", str(Path(tmp) / "new"), "--budgets", "19"])
            with self.assertRaises(ValueError):
                runner.normalize_request(SimpleNamespace(budgets=[20], seeds=[1], policies=["direct_uncertainty"]))

    def test_batches_clip_to_requested_checkpoint_without_extra_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "clipped"
            self.run_instrumented(synthetic_data(), output, budgets=[20, 23, 33])
            for policy in runner.POLICIES:
                seed_dir = output / f"policy_{policy}/seed_1"
                records = [read(path) for path in sorted((seed_dir / "acquisition").glob("batch_*.json"))]
                self.assertEqual([r["requested_size"] for r in records], [20, 3, 10])
                self.assertEqual([r["checkpoint"] for r in records], [20, 23, 33])
                self.assertEqual([r["selected_count"] for r in records], [20, 3, 10])
                ledger = [json.loads(line) for line in (seed_dir / "query_ledger.jsonl").read_text().splitlines()]
                self.assertEqual([r["checkpoint"] for r in ledger], [20] * 20 + [23] * 3 + [33] * 10)

    def test_pool_budget_and_protocol_changes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            selection, base = runner.load_protocol()
            args = SimpleNamespace(output=Path(tmp), budgets=[101], seeds=[1], policies=["random"], dataset="sms")
            with self.assertRaisesRegex(ValueError, "training pool"):
                runner.run_selection(args, synthetic_data(), selection, base)
            changed = deepcopy(selection)
            changed["selection"]["candidate_limit"] = 10
            protocol_path = Path(tmp) / "changed_protocol.json"
            save_json(protocol_path, changed)
            with patch.object(runner, "PROTOCOL_PATH", protocol_path):
                with self.assertRaisesRegex(ValueError, "Unsupported"):
                    runner.load_protocol()
            changed["selection"]["candidate_limit"] = 2000
            changed["base_protocol_sha256"] = "wrong"
            save_json(protocol_path, changed)
            with patch.object(runner, "PROTOCOL_PATH", protocol_path):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    runner.load_protocol()


if __name__ == "__main__":
    unittest.main()
