"""Validate and describe one completed v2 random-budget run, without fitting models.

Example: python -m project.summarize_budget_v2 --input outputs/RUN --output reports/NEW
The default expected grid is budgets 20/50/100/150 and query seeds 1/2/3.
"""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


VERSION = "2026-10-31-budget-v2"
IMDB_VERSION = "2026-11-06-budget-v2-imdb"
METHODS = ("Direct", "Weak+Gold", "Repair+Gold")
METRICS = ("macro_f1", "recall_class_1", "accuracy", "recall_class_0")
DEFAULT_BUDGETS = (20, 50, 100, 150)
DEFAULT_SEEDS = (1, 2, 3)
TIE_TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, name, *, maximum=None, nullable=False):
    if value is None and nullable:
        return None
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0, f"Invalid {name}: {value!r}")
    require(maximum is None or value <= maximum, f"Out-of-range {name}: {value!r}")
    return value


def grid_values(values, name, minimum):
    require(isinstance(values, (list, tuple)) and bool(values), f"Missing {name}")
    require(all(type(value) is int and value >= minimum for value in values), f"Invalid {name}")
    require(len(values) == len(set(values)), f"Duplicate {name}")
    return sorted(values)


def numeric_summary(values):
    """Sample SD describes query-seed variation; n=1 has no estimable SD."""
    require(bool(values), "Cannot summarize empty values")
    return {"n": len(values), "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None}


class Inputs:
    """Hash the exact bytes consumed, avoiding dependence on mutable local source."""
    def __init__(self, root):
        self.root = repo_path(root)
        self.hashes = {}

    def read(self, relative):
        path = self.root / relative
        data = path.read_bytes()
        self.hashes[Path(relative).as_posix()] = hashlib.sha256(data).hexdigest()
        return json.loads(data)


def validate_rows(rows, dataset, budgets, seeds, version=VERSION):
    require(isinstance(rows, list), "results.json must contain a list")
    indexed = {}
    expected = {(seed, budget, method) for seed in seeds for budget in budgets for method in METHODS}
    expected.add((None, 0, "Weak"))
    for row in rows:
        require(isinstance(row, dict), "Invalid results row")
        require(row.get("mode") == "budget" and row.get("protocol_version") == version
                and row.get("dataset") == dataset, "Mixed dataset/mode/protocol result rows")
        key = (row.get("seed"), row.get("budget"), row.get("method"))
        require(key not in indexed, f"Duplicate result cell: {key}")
        require(key in expected, f"Unexpected result cell: {key}")
        require(type(row.get("budget")) is int and (row.get("seed") is None
                or type(row.get("seed")) is int), f"Invalid grid key: {key}")
        require(row.get("query_count") == row["budget"] and row.get("n_gold") == row["budget"],
                f"Query/gold count mismatch: {key}")
        require(row.get("additional_training_queries") == 0, f"Unexpected extra queries: {key}")
        require(number(row.get("C"), f"C {key}") > 0, f"Nonpositive C: {key}")
        for metric in METRICS:
            number(row.get(metric), f"{metric} {key}", maximum=1)
        number(row.get("classifier_seconds"), f"classifier_seconds {key}")
        indexed[key] = row
    missing = expected - indexed.keys()
    require(not missing, f"Incomplete grid; missing cells: {sorted(missing, key=str)}")
    return indexed


def validate_run(root, budgets=DEFAULT_BUDGETS, seeds=DEFAULT_SEEDS):
    budgets = grid_values(budgets, "expected budgets", 2)
    seeds = grid_values(seeds, "expected seeds", 0)
    inputs = Inputs(root)
    status = inputs.read("status.json")
    require(status.get("status") == "completed", "Run status must be completed (incomplete runs are refused)")
    config = inputs.read("config.json")
    protocol = inputs.read("protocol_snapshot.json")
    args = config.get("arguments", {})
    dataset = args.get("dataset")
    require(dataset in ("sms", "agnews", "imdb"), "Unsupported dataset")
    version = IMDB_VERSION if dataset == "imdb" else VERSION
    protocol_file = "project/budget_protocol_imdb.json" if dataset == "imdb" else "project/budget_protocol_v2.json"
    require(config.get("mode") == "budget" and config.get("protocol_version") == version
            and protocol.get("protocol_version") == version, "Not a supported v2 budget protocol")
    require(config.get("protocol") == protocol, "Config and protocol snapshot disagree")
    require(config.get("source_sha256", {}).get(protocol_file)
            == inputs.hashes["protocol_snapshot.json"], "Protocol snapshot source hash mismatch")
    require(grid_values(args.get("budgets"), "configured budgets", 2) == budgets
            and grid_values(args.get("seeds"), "configured seeds", 0) == seeds,
            "Configured grid differs from expected budgets/seeds")
    require(config.get("development_label_queries") == 0, "Unexpected development label queries")
    runtime = config.get("runtime_overrides", {})
    for key in ("solver_profile", "solver_seconds", "startup_seconds", "repair_seconds", "label_model_epochs"):
        require(key in args and runtime.get(key) == args[key], f"Runtime settings disagree: {key}")
    require(protocol.get("query_policy", {}).get("name") == "uniform random without replacement"
            and protocol["query_policy"].get("budgets_are_nested") is True
            and protocol["query_policy"].get("shared_across_methods") is True,
            "Unsupported query protocol")
    split = inputs.read("split.json")
    require(split.get("split_seed") == protocol["split"]["seed"]
            and split.get("stratified_using_labels") is False, "Split/protocol mismatch")
    train_ids, test_ids = split.get("train_ids", []), split.get("test_ids", [])
    require(len(train_ids) == split.get("train_rows") and len(test_ids) == split.get("test_rows")
            and bool(train_ids) and bool(test_ids)
            and len(set(train_ids)) == len(train_ids) and len(set(test_ids)) == len(test_ids)
            and not (set(train_ids) & set(test_ids)), "Invalid or overlapping split IDs")
    baseline = inputs.read("baseline.json")
    rows = inputs.read("results.json")
    indexed = validate_rows(rows, dataset, budgets, seeds, version)
    require(status.get("result_rows") == len(rows), "Completed status/result row count mismatch")
    number(status.get("elapsed_seconds"), "run elapsed seconds")
    boundary = inputs.read("evaluation_boundary.json")
    require(boundary.get("all_requested_fits_completed") is True
            and boundary.get("evaluated_after_all_fits") is True
            and boundary.get("test_labels_used_for_selection_or_tuning") is False
            and boundary.get("fitted_method_count") == len(rows)
            and boundary.get("requested_budgets") == args["budgets"]
            and boundary.get("requested_seeds") == args["seeds"], "Invalid evaluation boundary")
    weak = indexed[(None, 0, "Weak")]
    require(weak["C"] == protocol["downstream"]["zero_query_Weak_C"], "Weak reference C mismatch")
    diagnostics = []
    for seed in seeds:
        previous_paid = []
        for budget in budgets:
            folder = Path(f"seed_{seed}/budget_{budget}")
            paid = inputs.read(folder / "paid_prefix.json")
            entries = paid.get("entries", [])
            ids = [entry["id"] for entry in entries]
            require(paid.get("query_count") == budget and len(entries) == budget
                    and len(set(ids)) == budget, f"Invalid paid prefix: {folder}")
            require(entries[:len(previous_paid)] == previous_paid, f"Non-nested paid prefixes: {folder}")
            for entry in entries:
                pos = entry.get("position")
                require(type(pos) is int and 0 <= pos < len(train_ids)
                        and train_ids[pos] == entry["id"] and entry.get("label") in (0, 1),
                        f"Invalid paid entry: {folder}")
            previous_paid = entries
            spam_count = sum(entry["label"] == 1 for entry in entries)
            selection = inputs.read(folder / "C_selection.json")
            require(selection.get("paid_ids") == ids and selection.get("paid_count") == budget
                    and selection.get("new_label_queries") == 0, f"C selection paid prefix mismatch: {folder}")
            require(selection.get("selected_C") in protocol["downstream"]["C_candidates"]
                    + [protocol["downstream"]["fallback_C"]], f"Unsupported selected C: {folder}")
            cell = {method: indexed[(seed, budget, method)] for method in METHODS}
            for method, row in cell.items():
                require(row["C"] == selection["selected_C"]
                        and row.get("C_selection_status") == selection.get("status"),
                        f"Shared C mismatch: {folder}/{method}")
                gold_counts = row.get("source_class_counts_and_weights", {}).get("gold", {})
                require(gold_counts.get("class_1") == spam_count
                        and gold_counts.get("class_0") == budget - spam_count,
                        f"Gold class count mismatch: {folder}/{method}")
                training = inputs.read(folder / f"{method.replace('+', '_')}_training.json")
                require(training.get("paid_ids") == ids and all(
                    training.get(key) == row.get(key) for key in
                    ("C", "n_gold", "C_selection_status", "classifier_seconds", "classifier_status")),
                    f"Training artifact mismatch: {folder}/{method}")
            repair_file = inputs.read(folder / "repair.json")
            repair = repair_file.get("repair")
            require(isinstance(repair, dict) and repair == cell["Repair+Gold"].get("repair"),
                    f"Repair/results diagnostics mismatch: {folder}")
            require(repair.get("dataset") == dataset and repair.get("seed") == seed
                    and repair.get("query_count") == budget and repair.get("queried_ids") == ids,
                    f"Repair cell identity mismatch: {folder}")
            for field, arg in (("solver_profile", "solver_profile"), ("solver_seconds", "solver_seconds"),
                               ("worker_startup_seconds", "startup_seconds"),
                               ("repair_time_limit_seconds", "repair_seconds")):
                require(repair.get(field) == args[arg], f"Mixed runtime protocol: {folder}/{field}")
            parameters = {key: protocol["repair"][key] for key in (
                "lf_acc_thresh", "instance_acc_thresh", "min_non_abstain_thresh",
                "instance_acc_on_valid", "use_non_abstain")}
            require(repair.get("parameters") == parameters, f"Mixed repair parameters: {folder}")
            require(repair.get("status") in ("repaired", "partial_target_realization", "fallback_original"),
                    f"Unfinished/unknown repair status: {folder}")
            if repair["status"] == "fallback_original":
                require(bool(repair.get("fallback_reason")), f"Fallback reason missing: {folder}")
            for side in ("before", "after"):
                nodes = repair.get(f"nodes_{side}")
                require(isinstance(nodes, list) and bool(nodes)
                        and all(type(value) is int and value >= 1 for value in nodes)
                        and sum(nodes) == repair.get(f"nodes_{side}_total"), f"Invalid node counts: {folder}")
            before, after = repair_file.get("before_rule_stats", {}), repair_file.get("after_rule_stats", {})
            require(before == baseline.get("rule_stats"), f"Original rule stats mismatch: {folder}")
            for side, stats in (("before", before), ("after", after)):
                require(stats.get("n_rows") == len(train_ids), f"Rule-stat training row mismatch: {folder}")
                for metric in ("coverage", "conflict_rate"):
                    number(stats.get(metric), f"{side} {metric}: {folder}", maximum=1)
            target = number(repair.get("target_match_rate"), f"target match: {folder}", maximum=1,
                            nullable=repair["status"] == "fallback_original")
            solver, worker = repair.get("solver") or {}, repair.get("worker") or {}
            diag = {"dataset": dataset, "seed": seed, "budget": budget,
                    "C": selection["selected_C"], "C_selection_status": selection.get("status"),
                    "gold_class_0_count": budget - spam_count, "gold_class_1_count": spam_count,
                    "gold_spam_count": spam_count if dataset == "sms" else None,
                    "coverage_before": before["coverage"], "coverage_after": after["coverage"],
                    "conflict_rate_before": before["conflict_rate"], "conflict_rate_after": after["conflict_rate"],
                    "nodes_before": repair["nodes_before_total"], "nodes_after": repair["nodes_after_total"],
                    "target_match_rate": target, "repair_status": repair["status"],
                    "fallback": repair["status"] == "fallback_original", "fallback_reason": repair.get("fallback_reason"),
                    "solver_status": solver.get("status"), "solver_valid": solver.get("valid"),
                    "solver_proven_optimal": solver.get("proven_optimal"), "worker_status": worker.get("status"),
                    "repair_total_seconds": number(repair.get("total_seconds"), "repair total seconds"),
                    "solver_total_seconds": number(solver.get("total_seconds"), "solver seconds", nullable=True),
                    "tree_seconds": number(repair.get("tree_seconds"), "tree seconds", nullable=True),
                    "repair_label_model_seconds": number(repair_file.get("label_model_seconds"), "label model seconds", nullable=True)}
            for method, row in cell.items():
                diag[f"{method}_classifier_seconds"] = row["classifier_seconds"]
                diag[f"{method}_classifier_status"] = row.get("classifier_status")
            diagnostics.append(diag)
    require(Counter(status.get("repair_statuses", [])) == Counter(d["repair_status"] for d in diagnostics),
            "Root repair status counts disagree with cells")
    return {"root": inputs.root, "input_sha256": inputs.hashes, "config": config, "status": status,
            "budgets": budgets, "seeds": seeds, "dataset": dataset, "rows": rows,
            "indexed": indexed, "diagnostics": diagnostics}


def aggregate(run):
    """Pair methods within a seed/budget before calculating delta summaries."""
    indexed, budgets, seeds = run["indexed"], run["budgets"], run["seeds"]
    summary, paired, per_seed = [], [], []
    for budget, method in [(0, "Weak")] + [(b, m) for b in budgets for m in METHODS]:
        selected = [indexed[(None, 0, "Weak")]] if method == "Weak" else [indexed[(s, budget, method)] for s in seeds]
        item = {"dataset": run["dataset"], "budget": budget, "method": method,
                "n_observations": len(selected), "n_query_seeds": 0 if method == "Weak" else len(seeds)}
        for metric in METRICS:
            stats = numeric_summary([row[metric] for row in selected])
            item.update({f"{metric}_mean": stats["mean"], f"{metric}_sd": stats["sd"]})
        summary.append(item)
    for budget in budgets:
        for comparator in ("Weak+Gold", "Direct"):
            for metric in METRICS:
                deltas = [indexed[(seed, budget, "Repair+Gold")][metric]
                          - indexed[(seed, budget, comparator)][metric] for seed in seeds]
                common = {"dataset": run["dataset"], "budget": budget, "comparison": f"Repair+Gold - {comparator}",
                          "metric": metric}
                stats = numeric_summary(deltas)
                paired.append({**common, "n_pairs": stats["n"], "delta_mean": stats["mean"], "delta_sd": stats["sd"],
                               "wins": sum(delta > TIE_TOLERANCE for delta in deltas),
                               "ties": sum(abs(delta) <= TIE_TOLERANCE for delta in deltas),
                               "losses": sum(delta < -TIE_TOLERANCE for delta in deltas)})
                per_seed.extend({**common, "seed": seed, "delta": delta} for seed, delta in zip(seeds, deltas))
    return {"method_summary": summary, "paired_deltas": paired, "paired_deltas_per_seed": per_seed,
            "cell_diagnostics": run["diagnostics"]}


def make_figures(output, tables, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Direct": "#0072B2", "Weak+Gold": "#E69F00", "Repair+Gold": "#009E73"}
    summary = tables["method_summary"]
    for metric, title in (("macro_f1", "Held-out macro F1"), ("recall_class_1", "Held-out class-1 recall")):
        fig, axis = plt.subplots(figsize=(8, 5))
        weak = next(row for row in summary if row["method"] == "Weak")
        axis.axhline(weak[f"{metric}_mean"], color="#777777", linestyle="--", linewidth=1.5,
                     label="Weak (0 queries; one reference)")
        for method, marker in zip(METHODS, ("o", "s", "^")):
            rows = [row for row in summary if row["method"] == method]
            sds = [row[f"{metric}_sd"] for row in rows]
            axis.errorbar([row["budget"] for row in rows], [row[f"{metric}_mean"] for row in rows],
                          yerr=sds if all(sd is not None for sd in sds) else None,
                          label=method, color=colors[method], marker=marker, capsize=3, linewidth=1.8)
        axis.set(xlabel="Unique training labels queried", ylabel=title,
                 title=f"{run['dataset'].upper()} | fixed split, development evaluation", xticks=run["budgets"])
        # Show the complete mean +/- SD bars, even when SD extends past [0, 1].
        low, high = axis.get_ylim()
        axis.set_ylim(min(0, low), max(1.02, high))
        axis.grid(axis="y", alpha=.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="best", fontsize=9)
        note = (f"Mean +/- sample SD across {len(run['seeds'])} query seeds (ddof=1), not a confidence interval."
                if len(run["seeds"]) > 1 else "One query seed; sample SD is undefined (no error bars).")
        fig.text(.5, .035, note + "\nPartial and fallback repairs are retained; Weak has no seed error bar.",
                 ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, .12, 1, 1))
        fig.savefig(output / f"budget_{metric}.png", dpi=220)
        fig.savefig(output / f"budget_{metric}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


def fmt(value, signed=False):
    return "—" if value is None else format(value, "+.4f" if signed else ".4f")


def mean_sd(mean, sd, signed=False):
    return f"{fmt(mean, signed)} ± {fmt(sd)}"


def write_summary(output, tables, run):
    recall = {"sms": "Spam recall", "agnews": "Business recall", "imdb": "Positive review recall"}[run["dataset"]]
    weak = tables["method_summary"][0]
    statuses = Counter(row["repair_status"] for row in run["diagnostics"])
    lines = [f"# {run['dataset'].upper()} random-query budget summary", "",
             f"Budgets {run['budgets']}, query seeds {run['seeds']}, one fixed split and {len(run['diagnostics'])} budget/seed pairs.",
             f"Each seed uses nested query prefixes up to {max(run['budgets'])} labels. Budgets count cumulative training queries.",
             "Test results were inspected during development.", "",
             "Direct uses the queried gold labels. Weak+Gold adds original weak labels and Repair+Gold adds repaired weak labels. "
             "All three methods share the gold examples within each seed and budget.",
             "Larger C gives weaker regularization. Direct-only cross-validation on the queried labels selects one shared C.",
             f"{recall} is the proportion of test examples in that class recovered. Macro-F1 averages the two class F1 scores.", "",
             f"The single zero-query Weak reference has macro-F1 {fmt(weak['macro_f1_mean'])} "
             f"and {recall.lower()} {fmt(weak['recall_class_1_mean'])}.", "",
             "| Budget | Method | Macro-F1 mean ± sample SD | Class 1 recall mean ± sample SD |",
             "|---:|---|---:|---:|"]
    for row in tables["method_summary"][1:]:
        lines.append(f"| {row['budget']} | {row['method']} | "
                     f"{mean_sd(row['macro_f1_mean'], row['macro_f1_sd'])} | "
                     f"{mean_sd(row['recall_class_1_mean'], row['recall_class_1_sd'])} |")
    lines += ["", f"Sample SD uses ddof=1 and describes variation across {len(run['seeds'])} query seeds on this split. "
              "SD is not a confidence interval. With a single seed, SD is shown as —.", "",
              "Subtract the baseline score within each budget and seed before averaging. Positive differences favor repair.", "",
              "| Budget | Paired comparison | Metric | Mean difference ± sample SD | Wins/ties/losses |",
              "|---:|---|---|---:|---:|"]
    for row in tables["paired_deltas"]:
        if row["metric"] in ("macro_f1", "recall_class_1"):
            lines.append(f"| {row['budget']} | {row['comparison']} | {row['metric']} | "
                         f"{mean_sd(row['delta_mean'], row['delta_sd'], signed=True)} | "
                         f"{row['wins']}/{row['ties']}/{row['losses']} |")
    lines += ["", "Wins and losses use unrounded differences with a tie tolerance of 1e-12. Budgets reuse nested query prefixes.", "",
              "Status counts include all partial repairs and fallbacks with completed classification evaluations: "
              + ", ".join(f"{key}={count}" for key, count in sorted(statuses.items())) + ".", "",
              "| Seed | Budget | C | Gold class 1 | Coverage before→after | Conflict before→after | Nodes before→after | Target match | Repair status | Repair seconds |",
              "|---:|---:|---:|---:|---|---|---|---:|---|---:|"]
    for row in run["diagnostics"]:
        lines.append(f"| {row['seed']} | {row['budget']} | {row['C']:g} | {row['gold_class_1_count']} | "
                     f"{fmt(row['coverage_before'])}→{fmt(row['coverage_after'])} | "
                     f"{fmt(row['conflict_rate_before'])}→{fmt(row['conflict_rate_after'])} | "
                     f"{row['nodes_before']}→{row['nodes_after']} | {fmt(row['target_match_rate'])} | "
                     f"{row['repair_status']} | {row['repair_total_seconds']:.2f} |")
    lines += ["", "On SMS, gold class 1 counts queried spam. Coverage and conflict rates use all training examples. "
              "Target match measures agreement between rule outputs and solver targets on queried examples. "
              "See diagnostics for fallback reasons. Missing target-match rates remain blank.",
              f"Total run time: {run['status']['elapsed_seconds']:.2f} seconds. Repair times in the table cover only the repair stage. "
              "CSV and JSON outputs detail solver, tree, label-model and classifier timings. Some stages overlap.", "",
              "These results describe the sampled query seeds on the fixed split. Changes in coverage or target match need not improve test scores.", "",
              "[Macro-F1 curves](budget_macro_f1.png) · [Class 1 recall curves](budget_recall_class_1.png) (also available as PDF).",
              "[Summary](summary.json) · [Method statistics](method_summary.csv) · [Paired differences](paired_deltas.csv) · "
              "[Differences per seed](paired_deltas_per_seed.csv) · [Run diagnostics](cell_diagnostics.csv) · [Input manifest](manifest.json)", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def save_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(input_path, output_path, budgets=DEFAULT_BUDGETS, seeds=DEFAULT_SEEDS):
    output = repo_path(output_path)
    # Even an existing empty directory is refused: an explicit new destination is required.
    if output.exists():
        raise FileExistsError(f"Use a new output directory; refusing overwrite: {output}")
    root = repo_path(input_path)
    require(not output.is_relative_to(root), "Summary output must be outside the immutable input run")
    run = validate_run(root, budgets, seeds)
    tables = aggregate(run)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save_json(output / "summary.json", {
        "protocol_version": run["config"]["protocol_version"], "dataset": run["dataset"], "budgets": run["budgets"], "seeds": run["seeds"],
        "sd_definition": "Sample SD (ddof=1) across query seeds on one fixed split; not a confidence interval; null for n=1",
        "weak_reference": "One zero-query observation, no query-seed replicates or SD",
        "paired_tie_tolerance": TIE_TOLERANCE, "run_elapsed_seconds": run["status"]["elapsed_seconds"], **tables})
    make_figures(output, tables, run)
    write_summary(output, tables, run)
    save_json(output / "manifest.json", {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": repo_relative(root), "protocol_version": run["config"]["protocol_version"], "dataset": run["dataset"],
        "expected_budgets": run["budgets"], "expected_seeds": run["seeds"],
        "input_sha256": run["input_sha256"], "recorded_experiment_source_sha256": run["config"]["source_sha256"],
        "summary_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(output.iterdir()) if path.is_file()},
        "scope": "Single completed run; all partial/fallback cells retained; descriptive fixed-split development evaluation; no refits"})
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)
    summarize(args.input, args.output, args.expected_budgets, args.expected_seeds)
    print(f"Validated v2 grid; wrote summary, paired diagnostics and PNG/PDF curves to {repo_relative(args.output)}")


if __name__ == "__main__":
    main()
