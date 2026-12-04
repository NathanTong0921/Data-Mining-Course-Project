"""Construct the initial rules and apply them to texts in input order."""
import numpy as np
import pandas as pd
from rulecleaner_src.example_tree_rules import gen_spam_funcs, gen_agnews_funcs, gen_imdb_funcs


def build_rules(dataset):
    return {"sms": gen_spam_funcs, "agnews": gen_agnews_funcs, "imdb": gen_imdb_funcs}[dataset]()


def apply_rules(rules: list, texts: pd.DataFrame) -> np.ndarray:
    """Apply existing TreeRule.evaluate directly, preserving input row order."""
    if "text" not in texts:
        raise ValueError("Expected a DataFrame containing a text column.")
    if not texts["text"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Every text must be a string; preprocessing belongs to the caller.")
    rows = list(texts.itertuples(index=False))
    result = np.empty((len(rows), len(rules)), dtype=np.int8)
    for column, rule in enumerate(rules):
        for row_index, row in enumerate(rows):
            value = rule.evaluate(row)
            if value not in {-1, 0, 1}:
                raise ValueError(f"Binary LF returned an invalid label: {value!r}")
            result[row_index, column] = value
    return result
