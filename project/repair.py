"""Fit binary RuleCleaner trees using only the labels queried for one budget."""
import multiprocessing
import os
import pickle
import platform
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

from project.adapter import apply_rules, build_rules
from rulecleaner_src.lf_solver import lf_constraint_solve_no_new_lf


def _cbc(seconds):
    """Prefer the native CBC on Apple Silicon; allow an explicit binary elsewhere."""
    path = os.environ.get("RULECLEANER_CBC")
    if platform.system() == "Darwin" and platform.machine().lower() == "arm64" and not path:
        path = shutil.which("cbc")
        if not path:
            raise RuntimeError("Install native CBC with 'brew install cbc' before running rule repair.")
    solver = (pulp.COIN_CMD(path=path, msg=False, timeLimit=seconds) if path
              else pulp.PULP_CBC_CMD(msg=False, timeLimit=seconds))
    if not solver.available():
        raise RuntimeError("CBC executable unavailable. Set RULECLEANER_CBC to its executable path.")
    if any(c.isspace() for c in solver.tmpDir):
        solver.tmpDir = ""  # PuLP 2.9 splits temporary filenames on whitespace.
    return solver


def _fit_trees(rules, queried, target, seed, output, ready):
    import nltk
    corpus_dir = str(Path(__file__).resolve().parents[1] / "data/nltk_data")
    nltk.data.path.insert(0, corpus_dir)
    try:
        from rulecleaner_src.LFRepair import populate_violations, fix_violations
        random.seed(seed)
        ready.set()
        for index, rule in enumerate(rules):
            leaves = []
            feedback = queried.assign(expected_label=target[:, index])
            for _, row in feedback.iterrows():
                leaf = populate_violations(rule, row)
                if leaf not in leaves:
                    leaves.append(leaf)
            if leaves:
                rules[index] = fix_violations(rule, leaves)
        with (output / "rules.pkl").open("wb") as stream:
            pickle.dump(rules, stream)
    except Exception as error:
        (output / "error.txt").write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
    finally:
        ready.set()


def repair_rules(dataset, queried, *, seed, solver_seconds=600, repair_seconds=600, startup_seconds=60):
    """Return effective rules and a status, retaining original rules if repair fails."""
    queried = queried.loc[:, ["id", "cid", "text", "label"]].reset_index(drop=True)
    if queried.empty or queried.id.duplicated().any() or not queried.label.isin([0, 1]).all():
        raise ValueError("Repair requires unique queries with binary gold labels")
    rules = build_rules(dataset)
    votes = apply_rules(rules, queried)
    frame = pd.DataFrame(votes, columns=[f"lf_{i + 1}" for i in range(len(rules))])
    frame["expected_label"] = queried.label
    solver = _cbc(solver_seconds)
    try:
        target = lf_constraint_solve_no_new_lf(frame, solver, lf_acc_thresh=0.7,
                                               instance_acc_thresh=0.8, use_non_abstain=False)
    except pulp.PulpSolverError as error:
        raise RuntimeError("CBC failed to execute. Check its architecture and the RULECLEANER_CBC path.") from error
    except ValueError as error:
        return rules, {"status": "fallback_original", "fallback_reason": str(error)}
    target = target.to_numpy(dtype=np.int8)
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        ready = context.Event()
        process = context.Process(target=_fit_trees, args=(rules, queried, target, seed, folder, ready))
        process.start()
        try:
            started = ready.wait(startup_seconds)
            process.join(repair_seconds if started else 0)
            if process.is_alive():
                reason = "tree repair timed out" if started else "tree worker startup timed out"
                return rules, {"status": "fallback_original", "fallback_reason": reason}
            error = folder / "error.txt"
            if error.exists():
                reason = error.read_text(encoding="utf-8")
                if reason.startswith("LookupError:"):
                    raise RuntimeError("Missing NLTK repair resources. Run project.prepare_data without --skip-nltk.")
                return rules, {"status": "fallback_original", "fallback_reason": reason}
            if process.exitcode != 0 or not (folder / "rules.pkl").is_file():
                return rules, {"status": "fallback_original", "fallback_reason": f"worker exit {process.exitcode}"}
            with (folder / "rules.pkl").open("rb") as stream:
                repaired = pickle.load(stream)
        finally:
            if process.is_alive():
                process.kill()
            process.join()
            process.close()
    matches = apply_rules(repaired, queried) == target
    return repaired, {"status": "repaired" if matches.all() else "partial_target_realization",
                      "target_match_rate": float(matches.mean())}
