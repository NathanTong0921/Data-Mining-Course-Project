"""Label-free acquisition from frozen original-rule outputs and CSR features.

The caller supplies the paid prefix and queries labels only after saving the
returned record. This module neither owns an oracle nor accepts gold labels.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from scipy import sparse


POLICIES = ("random", "disagreement_diversity")
CANDIDATE_LIMIT = 2000
REFERENCE_BLOCK_SIZE = 128
TIE_TOLERANCE = 1e-12
SELECTOR_VERSION = "2026-11-02-frozen-rule-selector-v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=0):
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
             and value >= minimum, f"{name} must be an integer >= {minimum}")
    return int(value)


def _json_hash(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _readonly_array(value):
    result = value.copy()
    result.setflags(write=False)
    return result


def _readonly_csr(value):
    result = value.copy()
    for array in (result.data, result.indices, result.indptr):
        array.setflags(write=False)
    return result


class FrozenRuleSelector:
    """Stateless per-batch decisions; paid IDs, not call history, define exclusion.

    ``random_order`` is a complete permutation of training row positions, as
    returned by the v2 runner's random_order(). IDs must be unique strings.
    No label-dependent adaptation is performed by either implemented policy.
    """

    def __init__(self, ids, features_csr, lf_matrix, *, seed, policy, random_order):
        self._ids = tuple(ids)
        _require(all(isinstance(value, str) and bool(value) for value in self._ids),
                 "IDs must be nonempty strings")
        _require(len(set(self._ids)) == len(self._ids), "IDs must be unique")
        self._positions = {value: index for index, value in enumerate(self._ids)}
        self.seed = _integer(seed, "seed")
        _require(policy in POLICIES, f"policy must be one of {POLICIES}")
        self.policy = policy
        n = len(self._ids)
        order = list(random_order)
        _require(len(order) == n and all(isinstance(value, (int, np.integer))
                 and not isinstance(value, (bool, np.bool_)) for value in order),
                 "random_order must be a complete row-position permutation")
        _require(set(int(value) for value in order) == set(range(n)),
                 "random_order must be a complete row-position permutation")
        self._random_order = _readonly_array(np.array(order, dtype=np.int64))

        _require(sparse.issparse(features_csr) and features_csr.format == "csr",
                 "features_csr must be a CSR sparse matrix/array")
        _require(features_csr.ndim == 2 and features_csr.shape[0] == n,
                 "Feature rows must match IDs")
        _require(np.issubdtype(features_csr.dtype, np.number)
                 and not np.issubdtype(features_csr.dtype, np.complexfloating),
                 "Features must be real numeric values")
        _require(np.isfinite(features_csr.data).all() and (features_csr.data >= 0).all(),
                 "Features must be finite and nonnegative")
        features = sparse.csr_matrix(features_csr, dtype=np.float64, copy=True)
        features.sum_duplicates()
        features.sort_indices()
        features.eliminate_zeros()
        _require(np.isfinite(features.data).all(), "Nonfinite features after combining duplicate entries")
        self._features = _readonly_csr(features)

        # Scale each nonempty row by its maximum before calculating its norm,
        # avoiding overflow/underflow for finite, very large or tiny values.
        normalized = features.copy()
        counts = np.diff(normalized.indptr)
        self._zero_vectors = _readonly_array(counts == 0)
        if normalized.nnz:
            maxima = np.asarray(normalized.max(axis=1).toarray()).ravel()
            normalized.data /= np.repeat(maxima, counts)
            norms = np.sqrt(np.asarray(normalized.multiply(normalized).sum(axis=1)).ravel())
            normalized.data /= np.repeat(norms, counts)
        self._normalized = _readonly_csr(normalized)

        matrix = np.asarray(lf_matrix)
        _require(matrix.ndim == 2 and matrix.shape[0] == n, "LF matrix rows must match IDs")
        _require(np.isin(matrix, (-1, 0, 1)).all(), "LF outputs must be in {-1, 0, 1}")
        self._lf_matrix = _readonly_array(matrix.astype(np.int8, copy=True))
        n0, n1 = (self._lf_matrix == 0).sum(axis=1), (self._lf_matrix == 1).sum(axis=1)
        votes = n0 + n1
        covered = votes > 0
        disagreement = np.full(n, np.nan, dtype=np.float64)
        disagreement[covered] = 1 - np.abs(n1[covered] - n0[covered]) / votes[covered]
        self._covered = _readonly_array(covered)
        self._disagreement = _readonly_array(disagreement)
        feature_hash = hashlib.sha256()
        feature_hash.update(str(features.shape).encode("ascii"))
        for array in (features.indptr.astype(np.int64), features.indices.astype(np.int64), features.data):
            feature_hash.update(array.tobytes())
        lf_hash = hashlib.sha256(str(matrix.shape).encode("ascii") + self._lf_matrix.tobytes()).hexdigest()
        self._fingerprints = {"ids_sha256": _json_hash(list(self._ids)),
                              "features_csr_sha256": feature_hash.hexdigest(),
                              "original_lf_sha256": lf_hash,
                              "random_order_sha256": _json_hash(self._random_order.tolist())}

    @property
    def ids(self):
        return self._ids

    @property
    def features_csr(self):
        return _readonly_csr(self._features)

    @property
    def lf_matrix(self):
        return _readonly_array(self._lf_matrix)

    @property
    def disagreement(self):
        """NaN marks all-abstain rows; JSON records use null instead."""
        return _readonly_array(self._disagreement)

    @property
    def uncovered_mask(self):
        return _readonly_array(~self._covered)

    @property
    def random_order(self):
        return _readonly_array(self._random_order)

    def _ranks(self, purpose, batch_index):
        key = {"seed": self.seed, "policy": self.policy, "purpose": purpose, "batch_index": batch_index}
        digest = _json_hash(key)
        derived = int(digest[:32], 16)
        rng = np.random.Generator(np.random.PCG64(derived))
        order = rng.permutation(len(self._ids))
        ranks = np.empty(len(self._ids), dtype=np.int64)
        ranks[order] = np.arange(len(order))
        return ranks, {**key, "sha256": digest, "derived_seed_hex": digest[:32],
                       "generator": "numpy.PCG64", "rank_domain": "all training row positions",
                       "derivation": "SHA256 of UTF-8 compact JSON with ordered keys seed,policy,purpose,batch_index; first 128 bits seed PCG64",
                       "numpy_version": np.__version__}

    @staticmethod
    def _similarity(candidates, references):
        """The only dense similarity allocation is <=2000 x 128, or x 1."""
        values = (candidates @ references.T).toarray()
        np.clip(values, 0, 1, out=values)
        values[np.abs(values - 1) <= TIE_TOLERANCE] = 1
        return values

    def _reference_max_similarity(self, candidates, positions):
        maximum = np.zeros(candidates.shape[0], dtype=np.float64)
        for start in range(0, len(positions), REFERENCE_BLOCK_SIZE):
            reference = self._normalized[positions[start:start + REFERENCE_BLOCK_SIZE]]
            maximum = np.maximum(maximum, self._similarity(candidates, reference).max(axis=1))
        return maximum

    def select(self, paid_ids, batch_size, *, batch_index):
        started = time.perf_counter()
        batch_size = _integer(batch_size, "batch_size")
        batch_index = _integer(batch_index, "batch_index")
        paid_ids = list(paid_ids)
        _require(all(isinstance(value, str) for value in paid_ids), "paid_ids must contain strings")
        _require(len(set(paid_ids)) == len(paid_ids), "paid_ids must not contain duplicates")
        _require(all(value in self._positions for value in paid_ids), "paid_ids contains an unknown training ID")
        paid_positions = [self._positions[value] for value in paid_ids]
        available = np.ones(len(self._ids), dtype=bool)
        available[paid_positions] = False
        remaining = np.flatnonzero(available)
        covered = remaining[self._covered[remaining]]
        uncovered = remaining[~self._covered[remaining]]
        record = {"selector_version": SELECTOR_VERSION, "seed": self.seed, "policy": self.policy,
                  "batch_index": batch_index, "requested_batch_size": batch_size,
                  "paid_ids_before": paid_ids, "paid_positions_before": paid_positions,
                  "frozen_inputs": dict(self._fingerprints),
                  "pool_sizes": {"total": len(self._ids), "paid": len(paid_ids), "remaining": len(remaining),
                                 "covered": len(covered), "uncovered": len(uncovered)},
                  "candidates": {"remaining_ids": [self._ids[p] for p in remaining],
                                 "remaining_positions": remaining.tolist(),
                                 "disagreement": [float(self._disagreement[p]) if self._covered[p] else None for p in remaining],
                                 "covered_shortlist_ids": [], "covered_shortlist_positions": []},
                  "selection_sequence": [], "rng_provenance": [], "quota": None,
                  "diversity_definition": "Minimum cosine distance to paid plus earlier batch selections; zero-feature candidates score 0; empty reference scores 1 for nonzero candidates",
                  "diversity_score_alignment": "Each greedy step's diversity_scores aligns with candidates.shortlist_windows[window_index].shortlist_ids; null marks previously selected candidates",
                  "tie_tolerance": TIE_TOLERANCE, "candidate_limit": CANDIDATE_LIMIT,
                  "reference_block_size": REFERENCE_BLOCK_SIZE, "timings": {}}
        selected = []
        if self.policy == "random":
            selected = self._random_order[available[self._random_order]][:batch_size].tolist()
            record["rng_provenance"].append({"purpose": "exact_supplied_random_order",
                                             "seed": self.seed,
                                             "permutation_sha256": self._fingerprints["random_order_sha256"],
                                             "new_random_draws": 0})
            for pos in selected:
                record["selection_sequence"].append({"id": self._ids[pos], "position": pos,
                    "reason": "provided_random_order", "disagreement": float(self._disagreement[pos]) if self._covered[pos] else None,
                    "diversity": None})
        else:
            nominal = batch_size // 5  # Exact floor(0.2 * batch_size), including integer boundaries.
            uncovered_target = min(nominal, len(uncovered))
            covered_target = min(batch_size - uncovered_target, len(covered))
            uncovered_target += min(batch_size - uncovered_target - covered_target, len(uncovered) - uncovered_target)
            record["quota"] = {"uncovered_fraction": .2, "uncovered_requested": nominal,
                "covered_requested": batch_size - nominal, "uncovered_selected": uncovered_target,
                "covered_selected": covered_target,
                "transferred_to_covered": max(0, covered_target - (batch_size - nominal)),
                "transferred_to_uncovered": max(0, uncovered_target - nominal)}
            rank_start = time.perf_counter()
            ranks = {}
            for purpose in ("uncovered_exploration", "disagreement_ties", "diversity_ties"):
                ranks[purpose], provenance = self._ranks(purpose, batch_index)
                record["rng_provenance"].append(provenance)
            uncovered_order = uncovered[np.argsort(ranks["uncovered_exploration"][uncovered])]
            selected = uncovered_order[:uncovered_target].tolist()
            for index, pos in enumerate(selected):
                record["selection_sequence"].append({"id": self._ids[pos], "position": pos,
                    "reason": "uncovered_random_quota" if index < nominal else "uncovered_quota_transfer",
                    "disagreement": None, "diversity": None,
                    "tie_rank": int(ranks["uncovered_exploration"][pos])})
            order = np.lexsort((ranks["disagreement_ties"][covered], -self._disagreement[covered]))
            ranked_covered = covered[order]
            record["timings"]["ranking_seconds"] = time.perf_counter() - rank_start
            diversity_start = time.perf_counter()
            # Normal batches use one <=2000-candidate shortlist. Very large
            # requests consume it before opening the next disjoint top-d window,
            # preserving bounded memory and returning every remaining ID on exhaustion.
            covered_selected = 0
            window_records = []
            for offset in range(0, len(ranked_covered), CANDIDATE_LIMIT):
                if covered_selected == covered_target:
                    break
                shortlist = ranked_covered[offset:offset + CANDIDATE_LIMIT]
                matrix = self._normalized[shortlist]
                max_similarity = self._reference_max_similarity(matrix, paid_positions + selected)
                live = np.ones(len(shortlist), dtype=bool)
                zeros = self._zero_vectors[shortlist]
                window_ids = [self._ids[p] for p in shortlist]
                window = {"window_index": len(window_records), "shortlist_ids": window_ids,
                          "shortlist_positions": shortlist.tolist(),
                          "disagreement": self._disagreement[shortlist].tolist(),
                          "disagreement_tie_ranks": ranks["disagreement_ties"][shortlist].tolist(),
                          "diversity_tie_ranks": ranks["diversity_ties"][shortlist].tolist()}
                window_records.append(window)
                record["candidates"]["covered_shortlist_ids"].extend(window_ids)
                record["candidates"]["covered_shortlist_positions"].extend(shortlist.tolist())
                take = min(covered_target - covered_selected, len(shortlist))
                for _ in range(take):
                    diversity = np.clip(1 - max_similarity, 0, 1)
                    diversity[zeros] = 0
                    best = float(diversity[live].max())
                    tied = np.flatnonzero(live & (np.abs(diversity - best) <= TIE_TOLERANCE))
                    local = int(tied[np.argmin(ranks["diversity_ties"][shortlist[tied]])])
                    pos = int(shortlist[local])
                    record["selection_sequence"].append({"id": self._ids[pos], "position": pos,
                        "reason": "covered_disagreement_diversity", "window_index": window["window_index"],
                        "disagreement": float(self._disagreement[pos]), "diversity": float(diversity[local]),
                        "tie_rank": int(ranks["diversity_ties"][pos]),
                        "diversity_scores": [float(score) if is_live else None for score, is_live in zip(diversity, live)]})
                    selected.append(pos)
                    covered_selected += 1
                    live[local] = False
                    if live.any() and covered_selected < covered_target:
                        max_similarity = np.maximum(max_similarity, self._similarity(matrix, self._normalized[[pos]]).ravel())
            record["candidates"]["shortlist_windows"] = window_records
            record["timings"]["diversity_seconds"] = time.perf_counter() - diversity_start
        selected_ids = [self._ids[pos] for pos in selected]
        record.update(selected_ids=selected_ids, selected_positions=selected, selected_count=len(selected),
                      shortfall=max(0, batch_size - len(selected)), exhausted=len(selected) == len(remaining))
        record["timings"]["total_seconds"] = time.perf_counter() - started
        return {"selected_ids": selected_ids, "selected_positions": selected, "record": record}
