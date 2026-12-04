"""Post-fit assessment of weak labels on unqueried training examples."""
import pickle

import numpy as np

from project.adapter import build_rules
from project.training import training_rows


def unqueried_mask(n, gold):
    mask = np.ones(n, dtype=bool)
    mask[list(gold)] = False
    return mask


def error_mass(weak, gold):
    """Fraction of total training weight assigned to each weak example."""
    positions, _, weights = training_rows(weak, gold)
    mass = np.zeros(len(weak))
    mass[positions[len(gold):]] = weights[len(gold):]
    return mass


def weak_quality(weak, truth, gold):
    eligible = unqueried_mask(len(weak), gold)
    covered = eligible & (weak >= 0)
    wrong = covered & (weak != truth)
    return {
        "covered": int(covered.sum()),
        "weak_coverage": covered.sum() / eligible.sum() if eligible.any() else np.nan,
        "weak_accuracy": (weak[covered] == truth[covered]).mean() if covered.any() else np.nan,
        "weak_error_mass": error_mass(weak, gold)[wrong].sum(),
    }


def label_changes(old, new, truth, gold):
    eligible = unqueried_mask(len(old), gold)
    old_mass, new_mass = error_mass(old, gold), error_mass(new, gold)
    rows = []
    for label in ("all", 0, 1):
        selected = eligible if label == "all" else eligible & (truth == label)
        changed = selected & (old >= 0) & (new >= 0) & (old != new)
        added = selected & (old == -1) & (new >= 0)
        old_wrong = selected & (old >= 0) & (old != truth)
        new_wrong = selected & (new >= 0) & (new != truth)
        rows.append(dict(
            true_class=str(label), eligible=selected.sum(),
            original_covered=(selected & (old >= 0)).sum(),
            repaired_covered=(selected & (new >= 0)).sum(),
            wrong_to_right=(changed & (new == truth)).sum(),
            right_to_wrong=(changed & (old == truth)).sum(),
            coverage_lost=(selected & (old >= 0) & (new == -1)).sum(),
            new_coverage=added.sum(), newly_covered_correct=(added & (new == truth)).sum(),
            newly_covered_wrong=(added & (new != truth)).sum(),
            new_coverage_accuracy=(new[added] == truth[added]).mean() if added.any() else np.nan,
            original_wrong=old_wrong.sum(), repaired_wrong=new_wrong.sum(),
            original_error_mass=old_mass[old_wrong].sum(), repaired_error_mass=new_mass[new_wrong].sum(),
        ))
    return rows


def sms_cohorts(train, old, new, gold):
    covered_spam = unqueried_mask(len(train), gold) & (train.label.to_numpy() == 1) & (old >= 0)
    keyword = train["keyword_match"].to_numpy()
    rows = []
    for name, subset in (("covered_spam", covered_spam), ("covered_spam_prize_or_claim", covered_spam & keyword)):
        rows.append(dict(
            cohort=name, n=subset.sum(), original_correct=(old[subset] == 1).sum(),
            repaired_correct=(new[subset] == 1).sum(),
            original_accuracy=(old[subset] == 1).mean() if subset.any() else np.nan,
            repaired_accuracy=(new[subset] == 1).mean() if subset.any() else np.nan,
        ))
    return rows


def rule_path(rule, row):
    node, steps = rule.root, []
    while hasattr(node, "pred"):
        match = bool(node.pred.evaluate(row))
        steps.append({"predicate": str(node.pred), "matched": match})
        node = node.right if match else node.left
    return {"steps": steps, "vote": int(node.label)}


def case_study(dataset, train, original, repaired, gold, cell):
    """First changed-vote ID in lexical order in the specified direction."""
    if dataset not in ("agnews", "imdb"):
        return None
    old, new = original["weak"], repaired["weak"]
    before, after = original["train_votes"], repaired["train_votes"]
    correction = dataset == "agnews"
    candidates = np.flatnonzero(
        unqueried_mask(len(train), gold) & (old >= 0) & (new >= 0) & (old != new)
        & ((new == train.label.to_numpy()) == correction) & (before != after).any(axis=1)
    )
    if not len(candidates):
        return None
    index = min(candidates, key=lambda i: train.id.iat[i])
    column = int(np.flatnonzero(before[index] != after[index])[0])
    row = train.iloc[index]
    with (cell / "effective_rules.pkl").open("rb") as stream:
        edited = pickle.load(stream)
    return dict(
        sample_id=str(row.id), excerpt=" ".join(row.text.split()[:22]),
        direction="wrong_to_right" if correction else "right_to_wrong",
        benchmark_label=int(row.label), original_weak=int(old[index]), repaired_weak=int(new[index]),
        original_votes=before[index].tolist(), repaired_votes=after[index].tolist(),
        rule_column=column, original_path=rule_path(build_rules(dataset)[column], row),
        repaired_path=rule_path(edited[column], row),
    )
