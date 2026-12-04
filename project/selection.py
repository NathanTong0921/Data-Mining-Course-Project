"""Select training texts under a label budget or an explicitly privileged oracle."""
import hashlib
import json
from itertools import zip_longest

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize


BUDGET_POLICIES = ("random", "predicted_stratified", "direct_uncertainty", "disagreement_diversity")
ORACLE_POLICIES = ("oracle_true_stratified", "oracle_paper_feedback")
POLICIES = BUDGET_POLICIES + ORACLE_POLICIES


def stratified_order(strata, order, values):
    """Round robin among nonempty strata, preserving the random order within each."""
    queues = (order[strata[order] == label] for label in values)
    return [int(p) for row in zip_longest(*queues) for p in row if p is not None]


def oracle_orders(policy, training_labels, predictions, order, seed, budgets):
    if any(b % 2 for b in budgets):
        raise ValueError("Oracle feedback uses even budgets.")
    if policy == "oracle_true_stratified":
        sequence = stratified_order(training_labels.to_numpy(), order, (0, 1))
        return {b: sequence[:b] for b in budgets}

    # The paper-style control inspects all covered training examples, then requests
    # half correct and half incorrect feedback at each budget. Uncovered rows are excluded.
    covered = np.flatnonzero(predictions != -1)
    correct = predictions[covered] == training_labels.iloc[covered].to_numpy()
    shuffled = [pd.Series(covered[mask]).sample(frac=1, random_state=seed).tolist()
                for mask in (correct, ~correct)]
    if min(map(len, shuffled)) < max(budgets) // 2:
        raise ValueError("Too few correct or incorrect covered predictions for this oracle budget.")
    return {b: shuffled[0][:b // 2] + shuffled[1][:b // 2] for b in budgets}


def uncertainty_batch(features, groups, paid, remaining, order_rank, seed, size):
    """Fit a gold-only model on the labels queried before this batch."""
    from project.training import fit_lr, select_c

    ordered = sorted(paid, key=lambda item: item["position"])
    positions = [entry["position"] for entry in ordered]
    labels = np.array([entry["label"] for entry in ordered])
    if len(np.unique(labels)) < 2:
        return remaining[np.argsort(order_rank[remaining])[:size]].tolist()
    c_value = select_c(features, groups, paid, seed)
    weights = 0.5 / np.bincount(labels, minlength=2)[labels]
    model = fit_lr(features[positions], labels, weights, c_value)
    probabilities = model.predict_proba(features[remaining])
    entropy = -(probabilities * np.log(np.clip(probabilities, 1e-300, 1))).sum(axis=1)
    ranked = np.lexsort((order_rank[remaining], -entropy))
    return remaining[ranked[:size]].tolist()


def tie_ranks(n, seed, purpose, batch):
    # Independent deterministic streams for the uncovered quota and the two rankings.
    key = {"seed": int(seed), "policy": "disagreement_diversity", "purpose": purpose,
           "batch_index": batch}
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    order = np.random.default_rng(int.from_bytes(digest[:16], "big")).permutation(n)
    return np.argsort(order)


def diversity_batch(votes, features, remaining, paid, seed, batch, size):
    counts = (votes[remaining] != -1).sum(axis=1)
    covered, uncovered = remaining[counts > 0], remaining[counts == 0]
    explore = min(len(uncovered), size // 5)
    take = min(size - explore, len(covered))
    explore = min(len(uncovered), size - take)
    n = votes.shape[0]
    explore_rank = tie_ranks(n, seed, "uncovered_exploration", batch)
    selected = uncovered[np.argsort(explore_rank[uncovered])[:explore]].tolist()
    if take == 0:
        return selected
    difference = (votes[covered] == 1).sum(axis=1) - (votes[covered] == 0).sum(axis=1)
    disagreement = 1 - np.abs(difference) / counts[counts > 0]
    disagreement_rank = tie_ranks(n, seed, "disagreement_ties", batch)
    shortlist = covered[np.lexsort((disagreement_rank[covered], -disagreement))[:2000]]
    candidates = features[shortlist]
    nonzero = np.diff(candidates.indptr) > 0
    tie = tie_ranks(n, seed, "diversity_ties", batch)[shortlist]
    maximum = np.zeros(len(shortlist))
    references = list(paid) + selected
    for start in range(0, len(references), 128):
        sims = (candidates @ features[references[start:start + 128]].T).toarray()
        maximum = np.maximum(maximum, sims.max(axis=1))
    live = np.ones(len(shortlist), dtype=bool)
    for _ in range(take):
        distance = np.where(nonzero, np.clip(1 - maximum, 0, 1), 0)
        distance[distance <= 1e-12] = 0
        tied = np.flatnonzero(live & (distance.max(where=live, initial=0) - distance <= 1e-12))
        best = tied[np.argmin(tie[tied])]
        pos = int(shortlist[best])
        selected.append(pos)
        live[best] = False
        similarity = (candidates @ features[[pos]].T).toarray().ravel()
        maximum = np.maximum(maximum, similarity)
    return selected


def query_orders(policy, train, x_tfidf, original_votes, original_weak, seed, budgets):
    """Return ordered training positions for each budget. Only oracles screen pool truth."""
    budgets = sorted(set(budgets))
    if not budgets or not 0 < min(budgets) <= max(budgets) <= len(train):
        raise ValueError("Budgets must be positive and fit within the training split.")
    if policy not in POLICIES:
        raise ValueError(f"Unknown selection policy: {policy}")
    order = np.random.default_rng(seed).permutation(len(train))
    if policy == "random":
        return {b: order[:b].tolist() for b in budgets}
    if policy in ORACLE_POLICIES:
        return oracle_orders(policy, train.label, np.asarray(original_weak), order, seed, budgets)

    selected = order[:min(20, max(budgets))].tolist()
    if policy == "predicted_stratified":
        selected += stratified_order(np.asarray(original_weak), order[20:], (-1, 0, 1))
        return {b: selected[:b] for b in budgets}

    if policy == "direct_uncertainty":
        groups = np.array([hashlib.sha256(t.encode()).hexdigest() for t in train.text])
        order_rank = np.argsort(order)
    else:
        normalized = normalize(x_tfidf, norm="l2", copy=True).tocsr()
    remaining = np.ones(len(train), dtype=bool)
    remaining[selected] = False
    batch = 1
    orders = {}
    for budget in budgets:
        while len(selected) < budget:
            size = min(10, budget - len(selected))
            available = np.flatnonzero(remaining)
            if policy == "direct_uncertainty":
                paid = [{"position": p, "id": train.id.iat[p], "label": int(train.label.iat[p])}
                        for p in selected]
                picks = uncertainty_batch(x_tfidf, groups, paid, available, order_rank, seed, size)
            else:
                picks = diversity_batch(original_votes, normalized, available, selected, seed, batch, size)
            selected.extend(picks)
            remaining[picks] = False
            batch += 1
        orders[budget] = selected[:budget]
    return orders
