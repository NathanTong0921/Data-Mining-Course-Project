"""Label aggregation, supervision weights and the shared downstream classifier."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold


def fit_label_model(train_votes):
    """Fit Snorkel using training votes alone."""
    from snorkel.labeling.model import LabelModel

    if not np.any(train_votes != -1):
        return None
    model = LabelModel(cardinality=2, verbose=False, device="cpu")
    model.fit(L_train=train_votes.astype(int), n_epochs=500, seed=123, log_freq=500)
    return model


def predict_votes(model, votes):
    covered = np.any(votes != -1, axis=1)
    predictions = np.full(len(votes), -1, dtype=int)
    if model is not None and covered.any():
        probabilities = model.predict_proba(L=votes.astype(int))
        if not np.isfinite(probabilities).all():
            raise ValueError("Snorkel produced non-finite probabilities")
        predictions[covered] = probabilities[covered].argmax(axis=1)
    return predictions


def source_weights(labels, mass, balanced):
    """Distribute a source's mass evenly across classes or across rows."""
    if not len(labels):
        return np.empty(0)
    if not balanced:
        return np.full(len(labels), mass / len(labels))
    classes, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return mass / (len(classes) * counts[index])


def training_rows(weak, gold, *, balanced=True, weak_mass=0.5):
    """Gold overrides conflicting weak labels. Return gold rows first."""
    if not 0 <= weak_mass <= 1:
        raise ValueError("Weak-label mass must lie between zero and one")
    paid = np.asarray(sorted(gold), dtype=int)
    paid_labels = np.array([gold[pos] for pos in paid], dtype=int)
    if not np.isin(paid_labels, (0, 1)).all() or np.any(paid < 0):
        raise ValueError("Invalid gold labels or training positions")
    others = np.empty(0, dtype=int)
    weak_labels = np.empty(0, dtype=int)
    if weak is not None:
        weak = np.asarray(weak)
        if not np.isin(weak, (-1, 0, 1)).all() or np.any(paid >= len(weak)):
            raise ValueError("Invalid weak labels or training positions")
        eligible = weak != -1
        eligible[paid] = False
        others = np.flatnonzero(eligible)
        weak_labels = weak[others]
    mass = (weak_mass if len(paid) else 1.0) if len(others) else 0.0
    weights = np.r_[source_weights(paid_labels, 1 - mass, True),
                    source_weights(weak_labels, mass, balanced)]
    return np.r_[paid, others], np.r_[paid_labels, weak_labels], weights


def fit_lr(features, targets, weights, c_value):
    model = LogisticRegression(C=float(c_value), solver="liblinear", max_iter=1000,
                               random_state=123)
    return model.fit(features, targets, sample_weight=weights)


def fit_classifier(x_train, x_test, weak, gold, c_value, *, balanced=True, weak_mass=0.5):
    positions, labels, weights = training_rows(weak, gold, balanced=balanced, weak_mass=weak_mass)
    positive = weights > 0
    classes = np.unique(labels[positive])
    if len(classes) < 2:
        return np.full(x_test.shape[0], classes[0] if len(classes) else -1, dtype=int)
    model = fit_lr(x_train[positions[positive]], labels[positive], weights[positive], c_value)
    return model.predict(x_test)


def select_c(x_train, train_groups, queries, seed):
    """Stratified group CV on paid labels; each class has equal training mass."""
    positions = np.array([r["position"] for r in queries], dtype=int)
    labels = np.array([r["label"] for r in queries], dtype=int)
    groups = np.asarray(train_groups)[positions]
    max_folds = min(3, *(len(np.unique(groups[labels == c])) for c in (0, 1)))
    for count in range(max_folds, 1, -1):
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        folds = list(splitter.split(positions, labels, groups))
        if all(len(np.unique(labels[t])) == len(np.unique(labels[v])) == 2 for t, v in folds):
            break
    else:
        return 1000.0

    scores = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for c_value in (100.0, 1000.0, 10000.0):
            fold_scores = []
            for train, valid in folds:
                y = labels[train]
                try:
                    model = fit_lr(x_train[positions[train]], y, source_weights(y, 1, True), c_value)
                except (ValueError, FloatingPointError):
                    return 1000.0
                predictions = model.predict(x_train[positions[valid]])
                fold_scores.append(f1_score(labels[valid], predictions, labels=[0, 1],
                                            average="macro", zero_division=0))
            scores[c_value] = np.mean(fold_scores)
    if caught:
        return 1000.0
    best = max(scores.values())
    return min(c for c, score in scores.items() if abs(score - best) <= 1e-12)


def metrics(truth, prediction):
    """Full-holdout metrics treat an abstention as an incorrect response."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape or not len(truth):
        raise ValueError("Truth and predictions must cover the same nonempty holdout")
    recall = recall_score(truth, prediction, labels=[0, 1], average=None, zero_division=0)
    return {"macro_f1": float(f1_score(truth, prediction, labels=[0, 1], average="macro",
                                      zero_division=0)),
            "accuracy": float(np.mean(truth == prediction)),
            "coverage": float(np.mean(prediction != -1)),
            "recall_class_0": float(recall[0]), "recall_class_1": float(recall[1])}
