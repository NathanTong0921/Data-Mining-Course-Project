"""Narrow, audited adapter around the authors' binary RuleCleaner implementation.

The original MILP constraints and ``information_gain`` (Gini) tree repair are
executed unchanged. Changes are I/O, solver limits/status validation, safe
failure handling, and diagnostics. There is no automatic LF-to-tree converter.
Caller supplies already-preprocessed text and ONLY labels it has queried.

Upstream imports are lazy; importing this module never downloads NLTK data.
``time_limit`` controls CBC; ``repair_time_limit`` guards Python tree repair.
The module temporarily redirects upstream globals under a process-local lock;
parallel experiments should use separate processes, not threads.
"""
from __future__ import annotations

from collections import deque
from contextlib import redirect_stdout
from copy import deepcopy
import importlib
from itertools import combinations, product
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


_UPSTREAM_LOCK = threading.RLock()
_ROOT = Path(__file__).resolve().parents[1]


class InvalidSolverSolution(RuntimeError):
    """CBC produced no independently validated integral feasible solution."""


class RepairDeadlineExceeded(RuntimeError):
    """The upstream Python tree repair exceeded the configured deadline."""


def _tree_module():
    return importlib.import_module("rulecleaner_src.TreeRules")


def _repair_module():
    import nltk

    local_data = str(_ROOT / "data" / "nltk_data")
    if local_data not in nltk.data.path:
        nltk.data.path.insert(0, local_data)
    missing = []
    for resource in ("words", "stopwords"):
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            try:
                nltk.data.find(f"corpora/{resource}.zip")
            except LookupError:
                missing.append(resource)
    if missing:
        raise RuntimeError(
            "NLTK resources missing: " + ", ".join(missing)
            + ". Install them explicitly in data/nltk_data before running; "
            "the adapter will not download resources during an experiment."
        )
    # The upstream module unconditionally calls download on import. Resource
    # existence is checked above; only those redundant calls are suppressed.
    with patch.object(nltk, "download", return_value=True):
        return importlib.import_module("rulecleaner_src.LFRepair")


def build_rules(dataset: str = "sms") -> list:
    """Return original Witan SMS (17), AG News (9), or IMDb (7) rule trees.

    SMS: 0=ham, 1=spam. AG News: 0=technology, 1=business.
    IMDb: 0=negative, 1=positive.
    Keyword predicates retain upstream case-sensitive SUBSTRING semantics.
    """
    module = importlib.import_module("rulecleaner_src.example_tree_rules")
    name = dataset.lower().replace("_", "").replace("-", "")
    with _UPSTREAM_LOCK:
        if name in {"sms", "spam", "smsspam"}:
            return module.gen_spam_funcs()
        if name in {"agnews", "ag"}:
            return module.gen_agnews_funcs()
        if name == "imdb":
            return module.gen_imdb_funcs()
    raise ValueError("Supported datasets: sms, agnews (technology/business), and imdb.")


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


def _nodes(rule):
    queue = deque([rule.root])
    seen = set()
    while queue:
        node = queue.popleft()
        if id(node) in seen:
            raise ValueError("Cycle or shared child in a rule tree.")
        seen.add(id(node))
        yield node
        if node.left is not None:
            queue.append(node.left)
        if node.right is not None:
            queue.append(node.right)


def tree_node_count(rule) -> int:
    """Count actual nodes; upstream size also grows for some label reversals."""
    return sum(1 for _ in _nodes(rule))


def _clear_feedback(rule):
    leaf_type = _tree_module().LabelNode
    for node in _nodes(rule):
        if isinstance(node, leaf_type):
            node.pairs = {label: [] for label in rule.possible_labels}
            if node.used_predicates is None:
                node.used_predicates = set()


def validate_milp_solution(problem, tolerance: float = 1e-5) -> dict:
    """Check all values, bounds, integrality and ORIGINAL PuLP constraints."""
    errors = []
    checked_variables = 0
    for variable in problem.variables():
        checked_variables += 1
        value = variable.value()
        if value is None or not math.isfinite(float(value)):
            errors.append(f"{variable.name}: missing/non-finite value")
            continue
        if variable.lowBound is not None and value < variable.lowBound - tolerance:
            errors.append(f"{variable.name}: below lower bound")
        if variable.upBound is not None and value > variable.upBound + tolerance:
            errors.append(f"{variable.name}: above upper bound")
        if variable.cat == "Integer" and abs(value - round(value)) > tolerance:
            errors.append(f"{variable.name}: non-integral value {value}")
    for name, constraint in problem.constraints.items():
        value = constraint.value()
        if value is None or not math.isfinite(float(value)):
            errors.append(f"{name}: missing/non-finite activity")
        elif constraint.sense == 0 and abs(value) > tolerance:
            errors.append(f"{name}: equality violated")
        elif constraint.sense == -1 and value > tolerance:
            errors.append(f"{name}: upper inequality violated")
        elif constraint.sense == 1 and value < -tolerance:
            errors.append(f"{name}: lower inequality violated")
    return {
        "valid": not errors,
        "violations_count": len(errors),
        "violations": errors[:20],
        "variables_checked": checked_variables,
        "constraints_checked": len(problem.constraints),
        "tolerance": tolerance,
    }


def _solve(original, labels, *, time_limit, seed, parameters, solver_profile="project"):
    import pulp
    if solver_profile not in {"project", "author"}:
        raise ValueError("Unknown CBC solver profile")
    upstream = importlib.import_module("rulecleaner_src.lf_solver")
    first_column = 1 if solver_profile == "author" else 0
    columns = [f"lf_{i + first_column}" for i in range(original.shape[1])]
    frame = pd.DataFrame(original, columns=columns)
    frame["expected_label"] = np.asarray(labels, dtype=int)
    info = {"valid": False, "proven_optimal": False, "time_limit_seconds": time_limit,
            "solver_profile": solver_profile,
            "added_seed_thread_options": solver_profile == "project",
            "lf_columns": columns}

    with tempfile.TemporaryDirectory(prefix="rulecleaner-cbc-") as directory:
        log_path = Path(directory) / "cbc.log"

        class CheckedCBC(pulp.PULP_CBC_CMD):
            def actualSolve(self, problem, **kwargs):
                started = time.perf_counter()
                status = super().actualSolve(problem, **kwargs)
                info["seconds"] = time.perf_counter() - started
                info["status_code"] = problem.status
                info["status"] = pulp.LpStatus.get(problem.status, str(problem.status))
                info["solution_status_code"] = problem.sol_status
                info["solution_status"] = pulp.LpSolution.get(problem.sol_status, str(problem.sol_status))
                info["proven_optimal"] = (
                    problem.status == pulp.LpStatusOptimal
                    and problem.sol_status == pulp.LpSolutionOptimal
                )
                validation = validate_milp_solution(problem)
                info["validation"] = validation
                valid_status = problem.sol_status in {
                    pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible
                }
                info["valid"] = validation["valid"] and valid_status
                if not info["valid"]:
                    raise InvalidSolverSolution(
                        f"CBC {info['status']}; {validation['violations_count']} feasibility violations"
                    )
                # CBC's integral values may have floating-point noise. Validate
                # before normalizing; this prevents upstream int(0.999999)->0.
                for variable in problem.variables():
                    if variable.cat == "Integer":
                        variable.varValue = round(variable.varValue)
                rounded_validation = validate_milp_solution(problem)
                if not rounded_validation["valid"]:
                    info["valid"] = False
                    info["validation"] = rounded_validation
                    raise InvalidSolverSolution("Rounded integral solution violates original constraints")
                return status

        class PulpProxy:
            def __getattr__(self, name):
                if name == "PULP_CBC_CMD":
                    def make_solver(**ignored):
                        settings = dict(msg=False, timeLimit=float(time_limit), logPath=str(log_path))
                        if solver_profile == "project":
                            settings.update(threads=1, options=[f"randomSeed {int(seed) + 1}",
                                                               f"randomCbcSeed {int(seed) + 1}"])
                        solver = CheckedCBC(**settings)
                        # PuLP's CBC launcher splits unquoted temp-file paths on
                        # whitespace. Relative UUID names avoid that Windows
                        # failure without changing the optimization settings.
                        if any(character.isspace() for character in solver.tmpDir):
                            solver.tmpDir = ""
                            info["temporary_files_relative_to_cwd"] = True
                        return solver
                    return make_solver
                return getattr(pulp, name)

        start = time.perf_counter()
        try:
            with patch.object(upstream, "pulp", PulpProxy()), open(os.devnull, "w") as sink, redirect_stdout(sink):
                target, objective = upstream.lf_constraint_solve_no_new_lf(frame, **parameters)
            info["objective_flips"] = float(objective)
            return target.loc[:, columns].to_numpy(dtype=np.int8), info
        except Exception as error:
            info["error"] = f"{type(error).__name__}: {error}"
            info["valid"] = False
            return None, info
        finally:
            info["total_seconds"] = time.perf_counter() - start
            log = log_path.read_text(errors="replace") if log_path.exists() else ""
            info["time_limit_reached"] = "stopped on time" in log.lower() or "exiting on maximum time" in log.lower()
            info["log_tail"] = "\n".join(log.splitlines()[-16:])


def _unresolved_leaves(rules, module):
    leaf_type = _tree_module().LabelNode
    unresolved = []
    for rule_index, rule in enumerate(rules):
        for node in _nodes(rule):
            if not isinstance(node, leaf_type):
                continue
            pairs = node.pairs or {}
            targets = {int(key): len(values) for key, values in pairs.items() if values}
            unsatisfied = sum(count for key, count in targets.items() if key != node.label)
            if not unsatisfied:
                continue
            candidates = set()
            for left, right in combinations([key for key, count in targets.items() if count], 2):
                for a, b in product(pairs[left], pairs[right]):
                    candidates.update(module.find_available_repair(a, b, node.used_predicates, all_possible=True))
            unresolved.append({
                "rule_index": rule_index, "node_number": node.number,
                "output_label": int(node.label), "target_counts": targets,
                "unsatisfied_rows": unsatisfied,
                "available_candidate_count": len(candidates),
                "reason": "no_available_keyword_candidate" if not candidates else "target_not_realized",
            })
    return unresolved


def _matrix_requirement_summary(matrix, labels, parameters):
    """Assess the user-facing accuracy/coverage constraints on actual outputs."""
    correct = matrix == np.asarray(labels)[:, None]
    active = matrix != -1
    instance_denominator = active.sum(axis=1) if parameters["instance_acc_on_valid"] else matrix.shape[1]
    lf_ok = correct.sum(axis=0) >= parameters["lf_acc_thresh"] * len(matrix) - 1e-5
    instance_ok = correct.sum(axis=1) >= parameters["instance_acc_thresh"] * instance_denominator - 1e-5
    coverage_ok = active.sum(axis=1) >= parameters["min_non_abstain_thresh"] * matrix.shape[1] - 1e-5
    if not parameters["use_non_abstain"]:
        coverage_ok[:] = True
    return {
        "all_requirements_met": bool(lf_ok.all() and instance_ok.all() and coverage_ok.all()),
        "failing_lf_accuracy_count": int(np.count_nonzero(~lf_ok)),
        "failing_instance_accuracy_count": int(np.count_nonzero(~instance_ok)),
        "failing_instance_coverage_count": int(np.count_nonzero(~coverage_ok)),
        "lf_accuracy_including_abstentions": correct.mean(axis=0).tolist(),
        "mean_non_abstain_fraction": float(active.mean()),
    }


def repair_rules(
    rules: list,
    queried_df: pd.DataFrame,
    time_limit: float = 120,
    seed: int = 0,
    *,
    lf_acc_thresh: float = 0.7,
    instance_acc_thresh: float = 0.8,
    min_non_abstain_thresh: float = 0.8,
    instance_acc_on_valid: bool = False,
    use_non_abstain: bool = False,
    repair_time_limit: float = 120,
) -> tuple[list, dict]:
    """Repair copies of rules using ONLY queried binary labels.

    Invalid/no MILP solution and tree exceptions/timeouts return original rules
    with ``status='fallback_original'``. A valid incumbent after a CBC timeout
    may be used but is explicitly not claimed optimal. If the original tree
    heuristic cannot realize all target outputs, retain its result and report
    ``status='partial_target_realization'`` and the exact agreement rate.
    """
    if not rules:
        raise ValueError("At least one rule is required.")
    if not {"text", "label"}.issubset(queried_df.columns):
        raise ValueError("queried_df needs text and queried label columns.")
    if queried_df.empty:
        raise ValueError("At least one queried label is required.")
    if not queried_df["label"].isin([0, 1]).all():
        raise ValueError("Only binary labels 0/1 are supported by this adapter.")
    if time_limit <= 0 or repair_time_limit <= 0:
        raise ValueError("Solver and repair time limits must be positive.")
    for value in (lf_acc_thresh, instance_acc_thresh, min_non_abstain_thresh):
        if not 0 <= value <= 1:
            raise ValueError("Thresholds must lie in [0, 1].")
    frame = queried_df.copy(deep=True).reset_index(drop=True)
    if "id" not in frame:
        frame["id"] = np.arange(len(frame))
    if "cid" not in frame:
        frame["cid"] = frame["id"]
    if frame["id"].duplicated().any():
        raise ValueError("Queried sample IDs must be unique (one budget charge per ID).")
    parameters = dict(
        lf_acc_thresh=lf_acc_thresh, instance_acc_thresh=instance_acc_thresh,
        min_non_abstain_thresh=min_non_abstain_thresh,
        instance_acc_on_valid=instance_acc_on_valid, use_non_abstain=use_non_abstain,
    )
    with _UPSTREAM_LOCK:
        started = time.perf_counter()
        originals = deepcopy(rules)
        repaired = deepcopy(rules)
        for rule in originals + repaired:
            _clear_feedback(rule)
        before = apply_rules(originals, frame)
        before_nodes = [tree_node_count(rule) for rule in originals]
        info = {
            "status": "started", "query_count": len(frame), "rule_count": len(rules),
            "parameters": parameters, "seed": seed,
            "nodes_before": before_nodes, "nodes_before_total": sum(before_nodes),
            "nodes_after": before_nodes.copy(), "nodes_after_total": sum(before_nodes),
            "repair_strategy": "upstream_information_gain_gini",
            "repair_time_limit_seconds": repair_time_limit,
            "modification_examples": [], "unresolved_leaves": [],
        }
        info["query_requirements_before"] = _matrix_requirement_summary(before, frame["label"], parameters)
        info["query_requirements_after"] = info["query_requirements_before"]
        target, solver_info = _solve(before, frame["label"], time_limit=time_limit, seed=seed, parameters=parameters)
        info["solver"] = solver_info
        if target is None:
            info.update(status="fallback_original", fallback_reason="invalid_or_missing_solver_solution", total_seconds=time.perf_counter() - started)
            return originals, info
        info["requested_output_flips"] = int(np.count_nonzero(target != before))
        info["query_requirements_solver_target"] = _matrix_requirement_summary(target, frame["label"], parameters)
        repair_started = time.perf_counter()
        random_state = random.getstate()
        previous_trace = sys.gettrace()
        deadline = repair_started + repair_time_limit
        event_count = 0

        def trace_upstream(current_frame, event, arg):
            nonlocal event_count
            if not current_frame.f_code.co_filename.endswith("LFRepair.py"):
                return None
            event_count += 1
            if event_count % 200 == 0 and time.perf_counter() > deadline:
                raise RepairDeadlineExceeded("Original tree repair exceeded its configured time limit")
            return trace_upstream

        def no_interactive_debugger(*args, **kwargs):
            raise RuntimeError("Upstream tree-size guard attempted to enter pdb")

        try:
            module = _repair_module()
            random.seed(seed)
            book = {}
            for index, rule in enumerate(repaired):
                feedback = frame.copy(deep=True)
                feedback["expected_label"] = target[:, index]
                book[index] = {"rule": rule, "user_input": feedback}
            sys.settrace(trace_upstream)
            with patch.object(module, "pdb", SimpleNamespace(set_trace=no_interactive_debugger)), open(os.devnull, "w") as sink, redirect_stdout(sink):
                module.fix_rules_with_solver_input(book, num_class=2, repair_strategy="information_gain")
            sys.settrace(previous_trace)
            repaired = [book[index]["rule"] for index in range(len(rules))]
            after = apply_rules(repaired, frame)
            agreement = after == target
            requested = target != before
            info["target_match_rate"] = float(agreement.mean())
            info["target_mismatch_count"] = int(np.count_nonzero(~agreement))
            info["requested_flip_realization_rate"] = float(agreement[requested].mean()) if requested.any() else 1.0
            info["actual_output_flips"] = int(np.count_nonzero(after != before))
            info["query_requirements_after"] = _matrix_requirement_summary(after, frame["label"], parameters)
            info["status"] = "repaired" if agreement.all() else "partial_target_realization"
            info["unresolved_leaves"] = _unresolved_leaves(repaired, module)
            info["nodes_after"] = [tree_node_count(rule) for rule in repaired]
            info["nodes_after_total"] = sum(info["nodes_after"])
            info["upstream_size_before"] = [rule.size for rule in originals]
            info["upstream_size_after"] = [rule.size for rule in repaired]
            for index, (old_rule, new_rule) in enumerate(zip(originals, repaired)):
                if str(old_rule) != str(new_rule):
                    info["modification_examples"].append({
                        "rule_index": index, "before": str(old_rule), "after": str(new_rule),
                        "actual_nodes_before": before_nodes[index],
                        "actual_nodes_after": info["nodes_after"][index],
                        "query_rows_changed": int(np.count_nonzero(after[:, index] != before[:, index])),
                    })
            return repaired, info
        except Exception as error:
            info.update(status="fallback_original", fallback_reason="tree_repair_error", error=f"{type(error).__name__}: {error}")
            info["nodes_after"] = before_nodes.copy()
            info["nodes_after_total"] = sum(before_nodes)
            info["query_requirements_after"] = info["query_requirements_before"]
            info["actual_output_flips"] = 0
            info["modification_examples"] = []
            return originals, info
        finally:
            sys.settrace(previous_trace)
            random.setstate(random_state)
            info["repair_seconds"] = time.perf_counter() - repair_started
            info["total_seconds"] = time.perf_counter() - started
