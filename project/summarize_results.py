"""Summarize complete, pre-specified RuleCleaner runs without tuning anything.

Expected by default: SMS and AG News, paper and budget modes, feedback/query
sizes 20/50/100/150, and query seeds 1/2/3. Validation happens before any summary
file is written. The two evaluation protocols are never pooled.
"""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = ("sms", "agnews")
METHODS = ("Direct", "Weak+Gold", "Repair+Gold")
METHOD_COLORS = {"Weak": "#686868", "Direct": "#0072B2",
                 "Weak+Gold": "#E69F00", "Repair+Gold": "#009E73"}
DISPLAY_NAMES = {"sms": "SMS Spam", "agnews": "AG News (Technology / Business)"}
METRICS = ("macro_f1", "accuracy", "spam_recall", "recall_class_0", "recall_class_1")


def read_json(path):
    if not path.is_file():
        raise ValueError(f"Required completed-run artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"Expected a finite numeric {name}, got {value!r}")
    return float(value)


def proportion(value, name):
    value = finite_number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"Expected {name} in [0, 1], got {value}")
    return value


def nested(row, path):
    result = row
    for part in path.split("."):
        if not isinstance(result, dict) or part not in result:
            return None
        result = result[part]
    return result


def numeric_summary(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    vector = np.asarray(values)
    return {"n": len(values), "mean": float(vector.mean()),
            "std": float(vector.std(ddof=1)) if len(values) > 1 else None,
            "min": float(vector.min()), "max": float(vector.max())}


def id_list(value, source):
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"Expected a list of string sample IDs in {source}")
    return value


def validate_query_ledgers(folder, budgets, seeds):
    split_path = folder / "split.json"
    split = read_json(split_path)
    train_ids = id_list(split.get("train_ids"), f"{split_path}:train_ids")
    test_ids = id_list(split.get("test_ids"), f"{split_path}:test_ids")
    train_set, test_set = set(train_ids), set(test_ids)
    if (len(train_set) != len(train_ids) or len(test_set) != len(test_ids)
            or train_set & test_set):
        raise ValueError(f"Duplicate or overlapping train/test sample IDs: {split_path}")
    for seed in seeds:
        seed_folder = folder / f"seed_{seed}"
        ledger_path = seed_folder / "query_ledger.jsonl"
        if not ledger_path.is_file():
            raise ValueError(f"Missing query ledger: {ledger_path}")
        entries = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ledger_ids = id_list([entry.get("id") for entry in entries], ledger_path)
        if (len(entries) != max(budgets) or len(set(ledger_ids)) != len(entries)
                or [entry.get("cumulative_unique_queries") for entry in entries] != list(range(1, max(budgets) + 1))):
            raise ValueError(f"Invalid unique-query ledger: {ledger_path}")
        if any(entry.get("seed") != seed for entry in entries):
            raise ValueError(f"Mismatched seed in query ledger: {ledger_path}")
        if not set(ledger_ids).issubset(train_set) or set(ledger_ids) & test_set:
            raise ValueError(f"Queried IDs fall outside the training split or enter the test split: {ledger_path}")
        order_path = seed_folder / "query_order.json"
        order = read_json(order_path)
        # run_experiments.py writes {"policy": ..., "ids": [...]}.
        order_ids = id_list(order.get("ids"), f"{order_path}:ids")
        if len(order_ids) < max(budgets) or order_ids[:max(budgets)] != ledger_ids:
            raise ValueError(f"First-reveal ledger order does not match saved query order: {order_path}")
        for budget in budgets:
            prefix = order_ids[:budget]
            # Current runner has no separate per-budget ID file. If an extended
            # runner saves one, require it to agree with the same nested prefix.
            ids_path = seed_folder / f"budget_{budget}" / "query_ids.json"
            if ids_path.is_file():
                payload = read_json(ids_path)
                if isinstance(payload, dict):
                    candidates = [payload[key] for key in ("ids", "query_ids") if key in payload]
                    if not candidates or any(item != candidates[0] for item in candidates[1:]):
                        raise ValueError(f"Missing or conflicting ID fields: {ids_path}")
                    payload = candidates[0]
                if id_list(payload, ids_path) != prefix:
                    raise ValueError(f"Per-budget query IDs do not match the saved prefix: {ids_path}")
            csv_path = seed_folder / f"budget_{budget}" / "query_ids.csv"
            if csv_path.is_file():
                payload = pd.read_csv(csv_path, dtype=str)
                if "id" not in payload or payload["id"].isna().any() or payload["id"].tolist() != prefix:
                    raise ValueError(f"Per-budget query IDs do not match the saved prefix: {csv_path}")
        expected_checkpoints = [next(budget for budget in budgets if index <= budget)
                                for index in range(1, max(budgets) + 1)]
        if [entry.get("checkpoint") for entry in entries] != expected_checkpoints:
            raise ValueError(f"First-reveal checkpoints do not match the configured budget sequence: {ledger_path}")


def validate_run(root: Path, dataset: str, mode: str, budgets, seeds):
    folder = root / f"{dataset}_{mode}"
    status = read_json(folder / "status.json")
    if status.get("status") != "completed":
        raise ValueError(f"{folder.name} has not completed; refusing a full summary")
    config = read_json(folder / "config.json")
    arguments = config.get("arguments", {})
    if arguments.get("dataset") != dataset or arguments.get("mode") != mode:
        raise ValueError(f"Mismatched dataset/mode in {folder / 'config.json'}")
    if sorted(arguments.get("budgets", [])) != budgets or sorted(arguments.get("seeds", [])) != seeds:
        raise ValueError(f"{folder.name} does not match expected budgets={budgets}, seeds={seeds}")
    rows = read_json(folder / "results.json")
    if not isinstance(rows, list):
        raise ValueError(f"{folder.name}: results.json must contain a list")
    if status.get("result_rows") != len(rows):
        raise ValueError(f"{folder.name}: completion status and result row counts disagree")
    if any(row.get("dataset") != dataset or row.get("mode") != mode for row in rows):
        raise ValueError(f"{folder.name}: mixed datasets or protocols")
    if mode == "budget":
        expected = {(seed, budget, method) for seed in seeds for budget in budgets for method in METHODS}
        actual = []
        baselines = []
        for row in rows:
            if row.get("method") == "Weak":
                if row.get("budget") != 0 or row.get("query_count") != 0 or row.get("seed") is not None:
                    raise ValueError(f"{folder.name}: Weak must be one zero-query reference")
                baselines.append(row)
            else:
                actual.append((row.get("seed"), row.get("budget"), row.get("method")))
                if row.get("query_count") != row.get("budget"):
                    raise ValueError(f"{folder.name}: query count does not equal assigned budget")
                if row.get("method") == "Repair+Gold" and not isinstance(row.get("repair"), dict):
                    raise ValueError(f"{folder.name}: missing repair diagnostics")
            for metric in ("macro_f1", "accuracy", "recall_class_0", "recall_class_1"):
                proportion(row.get(metric), f"{folder.name}.{metric}")
            if dataset == "sms":
                proportion(row.get("spam_recall"), f"{folder.name}.spam_recall")
        if len(baselines) != 1 or len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"{folder.name}: missing or duplicate seed/budget/method cells")
        # Confirm the paid-label trace rather than relying solely on result rows.
        validate_query_ledgers(folder, budgets, seeds)
    else:
        expected = {(seed, budget) for seed in seeds for budget in budgets}
        actual = [(row.get("seed"), row.get("feedback_size")) for row in rows]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"{folder.name}: missing or duplicate seed/feedback-size cells")
        for row in rows:
            if row.get("fair_query_budget") is not False:
                raise ValueError(f"{folder.name}: oracle feedback cannot be labeled a fair query budget")
            if not isinstance(row.get("repair"), dict):
                raise ValueError(f"{folder.name}: missing repair diagnostics")
            for stage in ("before", "after"):
                for metric in ("global_accuracy", "coverage", "accuracy_on_covered"):
                    value = nested(row, f"{stage}.{metric}")
                    if value is None and metric == "accuracy_on_covered" and nested(row, f"{stage}.coverage") == 0:
                        continue
                    proportion(value, f"{folder.name}.{stage}.{metric}")
        for metric in ("global_accuracy", "coverage"):
            values = [nested(row, f"before.{metric}") for row in rows]
            if len(set(values)) != 1:
                raise ValueError(f"{folder.name}: initial weak baseline unexpectedly differs across runs")
    return {"folder": folder, "config": config, "status": status, "rows": rows}


def validate_all(root, budgets, seeds):
    runs = {(dataset, mode): validate_run(root, dataset, mode, budgets, seeds)
            for dataset in DATASETS for mode in ("paper", "budget")}
    for dataset in DATASETS:
        paper, budget = runs[(dataset, "paper")], runs[(dataset, "budget")]
        if nested(paper["config"], "data.source_sha256") != nested(budget["config"], "data.source_sha256"):
            raise ValueError(f"{dataset}: modes were run on different input CSV snapshots")
    return runs


def metric_columns(rows, metrics):
    result = {}
    for metric in metrics:
        summary = numeric_summary([nested(row, metric) for row in rows])
        name = metric.replace(".", "_")
        for stat in ("n", "mean", "std"):
            result[f"{name}_{stat}"] = summary[stat]
    return result


def budget_summary(runs, budgets):
    output = []
    for dataset in DATASETS:
        rows = runs[(dataset, "budget")]["rows"]
        weak = [row for row in rows if row["method"] == "Weak"]
        output.append({"dataset": dataset, "method": "Weak", "budget": 0,
                       "variability": "single deterministic zero-query reference",
                       **metric_columns(weak, METRICS)})
        for method in METHODS:
            for budget in budgets:
                group = [row for row in rows if row["method"] == method and row["budget"] == budget]
                output.append({"dataset": dataset, "method": method, "budget": budget,
                               "variability": "sample standard deviation across query seeds on a fixed split",
                               **metric_columns(group, METRICS)})
    return pd.DataFrame(output)


def paper_summary(runs, budgets):
    metrics = ("before.global_accuracy", "after.global_accuracy", "before.coverage", "after.coverage",
               "before.accuracy_on_covered", "after.accuracy_on_covered",
               "confirm_preservation_all_selected", "confirm_preservation_on_still_covered",
               "complaint_fix_all_selected", "complaint_fix_on_still_covered",
               "lf_output_change_rate", "weak_label_change_rate")
    output = []
    for dataset in DATASETS:
        rows = runs[(dataset, "paper")]["rows"]
        for budget in budgets:
            group = [row for row in rows if row["feedback_size"] == budget]
            output.append({"dataset": dataset, "feedback_size": budget,
                           "fair_query_budget": False,
                           "evaluation": "full-corpus transductive; includes oracle feedback",
                           **metric_columns(group, metrics)})
    return pd.DataFrame(output)


def normalized_area(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or not np.all(np.diff(x) > 0):
        raise ValueError("Area requires at least two distinct increasing budgets")
    # Explicit trapezoidal formula is stable across NumPy versions.
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2) / (x[-1] - x[0]))


def budget_areas(runs, budgets, seeds):
    per_seed, summary = [], []
    for dataset in DATASETS:
        rows = runs[(dataset, "budget")]["rows"]
        for method in ("Weak",) + METHODS:
            values = []
            for seed in ([None] if method == "Weak" else seeds):
                if method == "Weak":
                    value = next(row["macro_f1"] for row in rows if row["method"] == "Weak")
                else:
                    lookup = {row["budget"]: row["macro_f1"] for row in rows
                              if row["method"] == method and row["seed"] == seed}
                    value = normalized_area(budgets, [lookup[budget] for budget in budgets])
                values.append(value)
                per_seed.append({"dataset": dataset, "method": method, "seed": seed,
                                 "lower_budget": budgets[0], "upper_budget": budgets[-1],
                                 "normalized_macro_f1_area": value})
            stats = numeric_summary(values)
            summary.append({"dataset": dataset, "method": method,
                            "lower_budget": budgets[0], "upper_budget": budgets[-1],
                            "n_query_seeds": 0 if method == "Weak" else len(seeds),
                            "normalized_macro_f1_area_mean": stats["mean"],
                            "normalized_macro_f1_area_std": stats["std"],
                            "note": "Weak is a constant zero-query reference" if method == "Weak" else "paired query-seed curves; fixed split"})
    return pd.DataFrame(summary), pd.DataFrame(per_seed)


def counts(values):
    result = {}
    for value in values:
        key = "missing" if value is None else str(value)
        result[key] = result.get(key, 0) + 1
    return result


def diagnostic_summary(runs):
    result = {"interpretation": {
        "budget": "Repair+Gold only; each seed and query budget contributes once",
        "paper": "Each oracle-feedback run contributes once; not a query-budget evaluation",
        "standard_deviation": "ddof=1; descriptive across query seeds or runs, not a confidence interval",
        "missing_realization_values": "May indicate solver/tree fallback; inspect status counts instead of treating them as successful repairs",
    }, "runs": {}}
    for (dataset, mode), run in runs.items():
        rows = [row for row in run["rows"] if mode == "paper" or row["method"] == "Repair+Gold"]
        diagnostics = [row["repair"] for row in rows]
        aggregate = {
            "n_repairs": len(diagnostics),
            "status_counts": counts([item.get("status") for item in diagnostics]),
            "fallback_reason_counts": counts([item.get("fallback_reason") for item in diagnostics
                                               if item.get("status") == "fallback_original"]),
            "solver_status_counts": counts([nested(item, "solver.status") for item in diagnostics]),
            "solver_proven_optimal_counts": counts([nested(item, "solver.proven_optimal") for item in diagnostics]),
            "solver_valid_counts": counts([nested(item, "solver.valid") for item in diagnostics]),
            "solver_timeout_count": sum(nested(item, "solver.time_limit_reached") is True for item in diagnostics),
            "tree_timeout_count": sum("RepairDeadlineExceeded" in item.get("error", "") for item in diagnostics),
            "actual_tree_all_requirements_met_counts": counts([
                nested(item, "query_requirements_after.all_requirements_met") for item in diagnostics]),
        }
        for key in ("target_match_rate", "target_mismatch_count", "requested_flip_realization_rate",
                    "requested_output_flips", "actual_output_flips", "nodes_before_total", "nodes_after_total",
                    "repair_seconds", "total_seconds", "solver.total_seconds", "solver.objective_flips",
                    "query_requirements_after.failing_lf_accuracy_count",
                    "query_requirements_after.failing_instance_accuracy_count"):
            aggregate[key] = numeric_summary([nested(item, key) for item in diagnostics])
        aggregate["cells"] = [{"seed": row["seed"],
                                "size": row["feedback_size"] if mode == "paper" else row["budget"],
                                "status": row["repair"].get("status"),
                                "solver_proven_optimal": nested(row, "repair.solver.proven_optimal"),
                                "target_match_rate": nested(row, "repair.target_match_rate"),
                                "actual_tree_requirements_met": nested(row, "repair.query_requirements_after.all_requirements_met")}
                               for row in rows]
        result["runs"][f"{dataset}_{mode}"] = aggregate
    return result


def repair_mechanisms(runs, budgets, seeds):
    """Post-hoc descriptive joins, with no fitting or parameter selection."""
    output, input_paths = [], []
    for dataset in DATASETS:
        run = runs[(dataset, "budget")]
        indexed = {(row["seed"], row["budget"], row["method"]): row
                   for row in run["rows"] if row["method"] != "Weak"}
        for seed in seeds:
            for budget in budgets:
                result = indexed[(seed, budget, "Repair+Gold")]
                path = run["folder"] / f"seed_{seed}" / f"budget_{budget}" / "repair.json"
                payload = read_json(path)
                repair = payload.get("repair")
                if not isinstance(repair, dict):
                    raise ValueError(f"Missing repair diagnostics: {path}")
                for field in ("status", "nodes_before", "nodes_after", "nodes_before_total", "nodes_after_total"):
                    if field not in repair or field not in result["repair"] or repair[field] != result["repair"][field]:
                        raise ValueError(f"repair.json and results.json disagree on {field}: {path}")
                # Both outputs serialize the same diagnostics object; any other
                # divergence also signals inconsistent provenance, not a result
                # that should silently enter a joined table.
                if repair != result["repair"]:
                    raise ValueError(f"repair.json and results.json contain inconsistent diagnostics: {path}")
                before = payload.get("before_rule_stats", {})
                after = payload.get("after_rule_stats", {})
                repair_f1 = result["macro_f1"]
                weak_gold_f1 = indexed[(seed, budget, "Weak+Gold")]["macro_f1"]
                direct_f1 = indexed[(seed, budget, "Direct")]["macro_f1"]
                output.append({
                    "dataset": dataset, "seed": seed, "budget": budget,
                    "coverage_before": proportion(before.get("coverage"), f"{path}:before.coverage"),
                    "coverage_after": proportion(after.get("coverage"), f"{path}:after.coverage"),
                    "conflict_rate_before": proportion(before.get("conflict_rate"), f"{path}:before.conflict_rate"),
                    "conflict_rate_after": proportion(after.get("conflict_rate"), f"{path}:after.conflict_rate"),
                    "actual_nodes_before": repair["nodes_before_total"],
                    "actual_nodes_after": repair["nodes_after_total"],
                    "target_match_rate": repair.get("target_match_rate"),
                    "repair_status": repair["status"],
                    "solver_status": nested(repair, "solver.status"),
                    "solver_valid": nested(repair, "solver.valid"),
                    "solver_proven_optimal": nested(repair, "solver.proven_optimal"),
                    "solver_time_limit_reached": nested(repair, "solver.time_limit_reached"),
                    "weak_label_change_rate": proportion(payload.get("weak_label_change_rate"), f"{path}:weak_label_change_rate"),
                    "tree_repair_seconds": repair.get("repair_seconds"),
                    "solver_seconds": nested(repair, "solver.total_seconds"),
                    "total_repair_seconds": repair.get("total_seconds"),
                    "repair_gold_macro_f1": repair_f1,
                    "weak_gold_macro_f1": weak_gold_f1,
                    "direct_macro_f1": direct_f1,
                    "repair_minus_weak_gold_macro_f1": repair_f1 - weak_gold_f1,
                    "repair_minus_direct_macro_f1": repair_f1 - direct_f1,
                })
                input_paths.append(path)
    expected = len(DATASETS) * len(seeds) * len(budgets)
    if len(output) != expected:
        raise ValueError(f"Mechanism table requires {expected} paired cells, found {len(output)}")
    return pd.DataFrame(output), input_paths


def make_figures(destination, budget_table, paper_table, budgets, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10,
                         "svg.hashsalt": "rulecleaner-initial-reproduction"})

    def decorate(axes, xlabel, ylabel):
        for index, (axis, dataset) in enumerate(zip(axes, DATASETS)):
            axis.set_title(DISPLAY_NAMES[dataset])
            axis.set_xlabel(xlabel)
            axis.set_ylim(0, 1.02)
            axis.set_yticks(np.arange(0, 1.01, .2))
            axis.set_xticks(budgets)
            axis.grid(axis="y", alpha=.22, linewidth=.6)
            axis.spines[["top", "right"]].set_visible(False)
            if index == 0:
                axis.set_ylabel(ylabel)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for axis, dataset in zip(axes, DATASETS):
        subset = budget_table[budget_table.dataset == dataset]
        weak = subset[subset.method == "Weak"].iloc[0]
        axis.axhline(weak.macro_f1_mean, color=METHOD_COLORS["Weak"], linestyle="--",
                     linewidth=1.5, label="Weak (0 labels)")
        for method, marker in zip(METHODS, ["o", "s", "^"]):
            selected = subset[subset.method == method].sort_values("budget")
            axis.errorbar(selected.budget, selected.macro_f1_mean,
                          yerr=selected.macro_f1_std, label=method,
                          color=METHOD_COLORS[method], marker=marker,
                          linewidth=1.7, markersize=5, capsize=3)
    decorate(axes, "Unique training labels queried", "Held-out macro F1")
    figure.suptitle("Classification under a limited annotation budget", y=.98, fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .075), ncol=4, frameon=False)
    figure.text(.5, .025, f"Mean ± 1 query-seed SD ({len(seeds)} seeds); one fixed split per dataset. Weak has no seed error bar.",
                ha="center", fontsize=9)
    figure.subplots_adjust(left=.075, right=.985, top=.84, bottom=.27, wspace=.12)
    figure.savefig(destination / "budget_macro_f1.png", dpi=220)
    figure.savefig(destination / "budget_macro_f1.svg", metadata={"Date": None})
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for axis, dataset in zip(axes, DATASETS):
        subset = paper_table[paper_table.dataset == dataset].sort_values("feedback_size")
        axis.axhline(subset.iloc[0].before_global_accuracy_mean, color="#686868",
                     linestyle="--", linewidth=1.5, label="Original rules")
        axis.errorbar(subset.feedback_size, subset.after_global_accuracy_mean,
                      yerr=subset.after_global_accuracy_std, color="#CC79A7",
                      marker="o", markersize=5, linewidth=1.7, capsize=3, label="Repaired rules")
    decorate(axes, "Oracle-selected feedback examples (not query cost)", "Global weak-label accuracy")
    figure.suptitle("Oracle-feedback protocol: full-corpus weak-label accuracy", y=.98, fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .075), ncol=2, frameon=False)
    figure.text(.5, .025, f"Mean ± 1 feedback-seed SD ({len(seeds)} seeds). Transductive evaluation includes feedback; abstentions count as incorrect.",
                ha="center", fontsize=9)
    figure.subplots_adjust(left=.075, right=.985, top=.84, bottom=.27, wspace=.12)
    figure.savefig(destination / "paper_global_accuracy.png", dpi=220)
    figure.savefig(destination / "paper_global_accuracy.svg", metadata={"Date": None})
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--expected-budgets", type=int, nargs="+", default=[20, 50, 100, 150])
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args(argv)
    budgets = sorted(set(args.expected_budgets))
    seeds = sorted(set(args.expected_seeds))
    if len(budgets) < 2 or len(seeds) < 2 or min(budgets) < 1:
        parser.error("Need at least two positive budgets and two query seeds")
    root = repo_path(args.root)
    runs = validate_all(root, budgets, seeds)
    budget_table = budget_summary(runs, budgets)
    paper_table = paper_summary(runs, budgets)
    area_table, area_seed_table = budget_areas(runs, budgets, seeds)
    diagnostics = diagnostic_summary(runs)
    mechanism_table, mechanism_inputs = repair_mechanisms(runs, budgets, seeds)
    destination = root / "summary"
    destination.mkdir(parents=True, exist_ok=True)
    make_figures(destination, budget_table, paper_table, budgets, seeds)
    budget_table.to_csv(destination / "budget_summary.csv", index=False)
    paper_table.to_csv(destination / "paper_summary.csv", index=False)
    area_table.to_csv(destination / "budget_area.csv", index=False)
    area_seed_table.to_csv(destination / "budget_area_per_seed.csv", index=False)
    mechanism_table.to_csv(destination / "repair_mechanisms.csv", index=False)
    (destination / "diagnostics_summary.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False), encoding="utf-8")
    manifest = {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "expected_datasets": list(DATASETS), "expected_modes": ["paper", "budget"],
        "expected_budgets": budgets, "expected_seeds": seeds,
        "area_definition": "trapezoidal integral of macro F1 over budget, divided by upper-minus-lower budget",
        "uncertainty": "Sample SD across query seeds (ddof=1), conditional on fixed data split; not a confidence interval",
        "repair_mechanisms_scope": "Post-hoc descriptive paired differences and rule diagnostics only; no parameter selection, significance claims, or new model fitting",
        "input_sha256": {str((run["folder"] / name).relative_to(root)).replace("\\", "/"):
                          hashlib.sha256((run["folder"] / name).read_bytes()).hexdigest()
                          for run in runs.values() for name in ("config.json", "results.json", "status.json")},
        "summary_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    manifest["input_sha256"].update({
        str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in mechanism_inputs
    })
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Validated all {len(runs)} runs; wrote tables, diagnostics and figures to {destination}")


if __name__ == "__main__":
    main()
