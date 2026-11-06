from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from project import run_snorkel_holdout as run


class SnorkelHoldoutTests(unittest.TestCase):
    def test_full_training_matrix_fitted_once_and_test_only_predicted(self):
        train = np.array([[1, 0, 1], [-1, -1, -1], [0, 1, -1]])
        test = np.array([[-1, -1, -1], [1, 1, 0]])
        with patch("snorkel.labeling.model.LabelModel") as factory:
            model = factory.return_value
            # A tie on a covered row goes to class 0; an uncovered row always abstains.
            model.predict_proba.side_effect = [np.array([[.5, .5], [.1, .9], [.1, .9]]),
                                               np.array([[.6, .4], [.2, .8]])]
            instance = run.refit_training_model(train, np.array([0, -1, 1]), 500)
            result = run.hard_labels(instance, test)
        np.testing.assert_array_equal(result, [-1, 1])
        self.assertIs(instance, model)
        factory.assert_called_once_with(cardinality=2, verbose=False, device="cpu")
        model.fit.assert_called_once_with(L_train=train, n_epochs=500, seed=123, log_freq=500)
        self.assertIs(model.predict_proba.call_args_list[0].kwargs["L"], train)
        self.assertIs(model.predict_proba.call_args_list[1].kwargs["L"], test)

    def test_cached_hard_labels_must_match_even_if_rule_votes_match(self):
        with patch("snorkel.labeling.model.LabelModel") as factory:
            factory.return_value.predict_proba.return_value = np.array([[.2, .8]])
            with self.assertRaisesRegex(ValueError, "training predictions differ"):
                run.refit_training_model(np.array([[1, 1, 1]]), np.array([0]), 500)

    def test_no_training_coverage_preserves_abstention(self):
        with patch("snorkel.labeling.model.LabelModel") as factory:
            model = run.refit_training_model(np.full((2, 3), -1), np.array([-1, -1]), 500)
            result = run.hard_labels(model, np.array([[1, 1, 1]]))
        factory.assert_not_called()
        np.testing.assert_array_equal(result, [-1])

    def test_different_training_rule_matrix_stops_before_holdout(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            np.savez(source / "train_baseline_labels.npz", ids=["a"], lf_matrix=[[1, -1, 0]], weak_labels=[1])
            frames = {"train": pd.DataFrame({"id": ["a"]}), "test": pd.DataFrame({"id": ["b"]})}
            with patch.object(run, "apply_rules", return_value=np.array([[0, -1, 0]])) as apply, \
                    patch.object(run, "refit_training_model") as fit:
                with self.assertRaisesRegex(ValueError, "LF matrix differs"):
                    run.predict_cell(source, source / "unused", frames, {}, "sms", 20261012,
                                     None, 0, [], [], None, 500)
            apply.assert_called_once()
            self.assertIs(apply.call_args.args[1], frames["train"])
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
