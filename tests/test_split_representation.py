import unittest

import numpy as np
import pandas as pd

from project.run_split_representation import reindex_vectors


class RemapTests(unittest.TestCase):
    def setUp(self):
        self.old = {
            "train": pd.DataFrame({"id": ["a", "b"], "text": ["hello", "hello"]}),
            "test": pd.DataFrame({"id": ["c", "d"], "text": ["other", "second"]})}
        self.matrices = [np.array([[10], [20]]), np.array([[30], [40]])]
        self.new = {
            "train": pd.DataFrame({"id": ["d"], "text": ["second"]}),
            "test": pd.DataFrame({"id": ["b", "c", "a"], "text": ["hello", "other", "hello"]})}

    def test_moved_rows_are_reordered_by_id_even_with_repeated_text(self):
        train, test = reindex_vectors(self.old, self.matrices, self.new)
        np.testing.assert_array_equal(train[:, 0], [40])
        np.testing.assert_array_equal(test[:, 0], [20, 30, 10])

    def test_reject_text_drift_or_duplicate_ids_at_unchanged_lengths(self):
        self.new["train"].loc[0, "text"] = "drift"
        with self.assertRaisesRegex(ValueError, "different cleaned text"):
            reindex_vectors(self.old, self.matrices, self.new)
        self.new["train"].loc[0, "id"] = "a"
        with self.assertRaisesRegex(ValueError, "Duplicate, missing or unexpected ID"):
            reindex_vectors(self.old, self.matrices, self.new)

    def test_reject_matrix_from_different_source_partition(self):
        with self.assertRaisesRegex(ValueError, "length"):
            reindex_vectors(self.old, [self.matrices[0][:1], self.matrices[1]], self.new)
