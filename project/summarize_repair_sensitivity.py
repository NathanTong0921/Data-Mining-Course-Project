"""Report all fixed-C repair comparisons without querying labels or refitting.

python -m project.summarize_repair_sensitivity --input RUN --output NEW_REPORT
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path
import shutil
import statistics


VERSION = "2026-11-02-repair-C-sensitivity-v1"
BASE_SHA = "da6c28c7a478b18ee3d6eca8587fcf941d8b30397a4d7590ba091a8b667eaa79"
DATASETS = ("sms", "agnews")
BUDGETS = (20, 50, 100, 150)
SEEDS = (1, 2, 3)
C_VALUES = (100, 1000, 10000)
METHODS = ("Direct", "Weak+Gold", "Repair+Gold")
METRICS = ("macro_f1", "recall_class_1", "accuracy")
TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(repo_path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(repo_path(path).read_bytes()).hexdigest()


def row_key(row):
    return row["dataset"], row["budget"], row["seed"], row["C"], row["method"]


def validate_rows(rows):
    """A complete fixed grid is required; subsets cannot silently change means."""
    require(isinstance(rows, list) and len(rows) == 222, "Expected exactly 222 result rows")
    expected = {(d, b, s, c, m) for d in DATASETS for b in BUDGETS
                for s in SEEDS for c in C_VALUES for m in METHODS}
    expected |= {(d, 0, None, c, "Weak") for d in DATASETS for c in C_VALUES}
    lookup = {}
    for row in rows:
        require(isinstance(row, dict), "Each result must be an object")
        required = ("dataset", "budget", "seed", "C", "method", "query_count", *METRICS)
        require(all(key in row for key in required), "A result is missing required fields")
        require(type(row["budget"]) is int and type(row["query_count"]) is int,
                "Budget/query count must be integer values")
        require(row["seed"] is None or type(row["seed"]) is int,
                "Seed must be an integer or null")
        require(isinstance(row["C"], Real) and not isinstance(row["C"], bool)
                and math.isfinite(row["C"]), "C must be a finite number")
        require(isinstance(row["dataset"], str) and isinstance(row["method"], str),
                "Dataset and method must be strings")
        key = row_key(row)
        require(key in expected, f"Unexpected result cell: {key}")
        require(key not in lookup, f"Duplicate result cell: {key}")
        require(row["query_count"] == row["budget"], f"Query budget differs: {key}")
        for metric in METRICS:
            value = row[metric]
            require(isinstance(value, Real) and not isinstance(value, bool)
                    and math.isfinite(value) and 0 <= value <= 1,
                    f"Invalid {metric} for {key}")
        if "additional_training_queries" in row:
            require(row["additional_training_queries"] == 0, "Replay acquired new labels")
        if "n_gold" in row:
            require(row["n_gold"] == row["budget"], "Gold count differs from budget")
        if "protocol_version" in row:
            require(row["protocol_version"] == VERSION, "Mixed row protocols")
        lookup[key] = row
    require(set(lookup) == expected, "Missing result cells")
    return lookup


def validate_run(path):
    root = repo_path(path)
    names = ("status.json", "config.json", "protocol_snapshot.json", "results.json")
    loaded = {name: read_json(root / name) for name in names}
    status, config, protocol = (loaded[name] for name in names[:3])
    require(status.get("status") == "completed", "Sensitivity run is not completed")
    require(config.get("protocol_version") == VERSION, "Unsupported run protocol")
    fixed = {"protocol_version": VERSION, "base_protocol_sha256": BASE_SHA,
             "datasets": list(DATASETS), "budgets": list(BUDGETS), "seeds": list(SEEDS),
             "C_values": list(C_VALUES), "model_rows": 222, "primary_paired_rows": 72}
    for key, value in fixed.items():
        require(protocol.get(key) == value, f"Protocol {key} differs from this report's grid")
    require(protocol.get("analysis", {}).get("sign_zero_tolerance") == TOLERANCE,
            "Protocol sign tolerance differs")
    if "protocol" in config:
        require(config["protocol"] == protocol, "Configuration and snapshot protocols differ")
    for key in ("result_rows", "model_rows"):
        if key in status:
            require(status[key] == 222, "Completed status has wrong result count")
    hashes = config.get("source_sha256")
    require(isinstance(hashes, dict) and bool(hashes), "Source code hashes are missing")
    for relative, digest in hashes.items():
        require(isinstance(relative, str) and isinstance(digest, str) and len(digest) == 64
                and all(char in "0123456789abcdef" for char in digest), "Malformed source hash")
    rows = loaded["results.json"]
    validate_rows(rows)
    return {"path": root, "rows": rows, "config": config, "protocol": protocol,
            "input_sha256": {repo_relative(root / name): sha256(root / name) for name in names}}


def sign(value):
    return 1 if value > TOLERANCE else -1 if value < -TOLERANCE else 0


def aggregate(rows):
    lookup = validate_rows(rows)
    paired, summaries, methods, changes = [], [], [], []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for c_value in C_VALUES:
                group = []
                for seed in SEEDS:
                    direct, weak, repair = [lookup[(dataset, budget, seed, c_value, method)]
                                            for method in METHODS]
                    pair = {"dataset": dataset, "budget": budget, "seed": seed, "C": c_value,
                            "delta_repair_weak_gold": repair["macro_f1"] - weak["macro_f1"],
                            "delta_repair_direct": repair["macro_f1"] - direct["macro_f1"],
                            "delta_weak_gold_direct": weak["macro_f1"] - direct["macro_f1"],
                            "delta_recall_class_1": repair["recall_class_1"] - weak["recall_class_1"]}
                    paired.append(pair)
                    group.append(pair)
                values = [row["delta_repair_weak_gold"] for row in group]
                summaries.append({"dataset": dataset, "budget": budget, "C": c_value,
                                  "n_pairs": 3, "delta_mean": statistics.mean(values),
                                  "delta_sd": statistics.stdev(values),
                                  "positive_seeds": sum(sign(value) == 1 for value in values),
                                  "negative_seeds": sum(sign(value) == -1 for value in values),
                                  "tied_seeds": sum(sign(value) == 0 for value in values),
                                  "repair_minus_direct_mean": statistics.mean(
                                      row["delta_repair_direct"] for row in group),
                                  "weak_gold_minus_direct_mean": statistics.mean(
                                      row["delta_weak_gold_direct"] for row in group)})
                for method in METHODS:
                    group_rows = [lookup[(dataset, budget, seed, c_value, method)] for seed in SEEDS]
                    detail = {"dataset": dataset, "budget": budget, "C": c_value,
                              "method": method, "n_seeds": 3}
                    for metric in METRICS:
                        metric_values = [row[metric] for row in group_rows]
                        detail.update({metric + "_mean": statistics.mean(metric_values),
                                       metric + "_sd": statistics.stdev(metric_values)})
                    methods.append(detail)
            for seed in SEEDS:
                values = [lookup[(dataset, budget, seed, c_value, "Repair+Gold")]["macro_f1"]
                          - lookup[(dataset, budget, seed, c_value, "Weak+Gold")]["macro_f1"]
                          for c_value in C_VALUES]
                signs = [sign(value) for value in values]
                changes.append({"dataset": dataset, "budget": budget, "seed": seed,
                                **{f"delta_C_{c}": value for c, value in zip(C_VALUES, values)},
                                "positive_C": signs.count(1), "negative_C": signs.count(-1),
                                "zero_C": signs.count(0), "sign_flip": 1 in signs and -1 in signs,
                                "delta_min": min(values), "delta_max": max(values)})
        for c_value in C_VALUES:
            row = lookup[(dataset, 0, None, c_value, "Weak")]
            detail = {"dataset": dataset, "budget": 0, "C": c_value, "method": "Weak", "n_seeds": 1}
            for metric in METRICS:
                detail.update({metric + "_mean": row[metric], metric + "_sd": None})
            methods.append(detail)
    return {"paired_deltas": paired, "repair_delta_summary": summaries,
            "method_summary": methods, "per_cell_C_signs": changes,
            "scope": "Datasets kept separate; all C values reported, no test-selected winner",
            "sd_definition": "Sample SD across three query seeds at one fixed split; not a confidence interval",
            "dependence": "Nested budgets and repeated C use overlapping data; not independent replications"}


def write_csv(path, rows):
    with repo_path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(output, tables):
    # Plotting libraries are imported only for an explicit report request.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    rows = tables["repair_delta_summary"]
    for axis, dataset, name in zip(axes, DATASETS, ("SMS", "AG News")):
        axis.axhline(0, color="#777777", linewidth=1)
        for c_value, color, marker in zip(C_VALUES, ("#0072B2", "#D55E00", "#009E73"), ("o", "s", "^")):
            local = [row for row in rows if row["dataset"] == dataset and row["C"] == c_value]
            axis.errorbar([row["budget"] for row in local], [row["delta_mean"] for row in local],
                          yerr=[row["delta_sd"] for row in local], label=f"C = {c_value:,}",
                          color=color, marker=marker, linewidth=1.8, capsize=3)
        axis.set(title=name, xlabel="Unique labels already queried", xticks=BUDGETS)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Macro-F1 difference: Repair+Gold - Weak+Gold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .075), ncol=3, frameon=False)
    fig.suptitle("Is the additional value of repair stable across regularization settings?")
    fig.text(.5, .025, "Fixed split; three query seeds; SD, not confidence intervals. "
             "All C reported; development evaluation.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .18, 1, .93))
    fig.savefig(output / "repair_gain_by_C.png", dpi=220)
    fig.savefig(output / "repair_gain_by_C.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_summary(output, tables):
    lines = ["# Repair-value sensitivity to downstream regularization", "",
             "This report reuses fixed queries and cached original/repaired weak labels. "
             "Only classifier C changes. All three predeclared C values are retained; "
             "none is chosen using test performance.", "",
             "Primary difference: Repair+Gold minus Weak+Gold at the same dataset, budget, seed and C.", "",
             "| Dataset | Budget | C | Mean difference | Sample SD | Positive / negative / tied seeds |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in tables["repair_delta_summary"]:
        lines.append(f"| {row['dataset']} | {row['budget']} | {row['C']} | {row['delta_mean']:+.4f} | "
                     f"{row['delta_sd']:.4f} | {row['positive_seeds']} / {row['negative_seeds']} / {row['tied_seeds']} |")
    lines += ["", "![Fixed-C sensitivity](repair_gain_by_C.png)", "", "## Within-cell sign reversals", ""]
    for dataset in DATASETS:
        count = sum(row["sign_flip"] for row in tables["per_cell_C_signs"] if row["dataset"] == dataset)
        lines.append(f"- {dataset}: {count} / 12 budget/seed cells include both positive and negative differences across C.")
    lines += ["", "A zero-to-positive change alone is not counted as a sign reversal. "
              "Numerical sign tolerance is 1e-12. All 24 cells appear in [the sign table](C_sign_changes.csv).", "",
              "## Boundaries", "",
              "Three query seeds share one test split. Budgets are nested and C refits reuse the same data. "
              "Standard deviations are not confidence intervals; the 72 pairs are not independent replications. "
              "Datasets are not pooled. Weak is one zero-query reference per dataset/C without a seed SD.", "",
              "Consistent signs only support robustness within these three C values and the current classifier, "
              "features, weights, rules and split. Reversals qualify the repair-value conclusion. "
              "Neither outcome proves universal necessity or absence of value. This does not establish "
              "each method's best independently tuned performance or the cause of cross-dataset differences.", "",
              "Previously observed test results make this a development sensitivity analysis, not untouched confirmation. "
              "Historical rule-creation costs remain unknown.", "",
              "Detailed tables: [method means](method_summary.csv), [all pairs](paired_deltas.csv), "
              "[all model scores](results.csv), [protocol](protocol_snapshot.json).", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def summarize(input_path, output_path):
    source, output = repo_path(input_path), repo_path(output_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new/empty report directory; existing results are preserved")
    require(output != source and source not in output.parents,
            "Report output must be outside the source run")
    run = validate_run(source)
    tables = aggregate(run["rows"])
    output.mkdir(parents=True, exist_ok=True)
    compact_keys = ("dataset", "budget", "seed", "C", "method", "query_count", *METRICS)
    compact = [{key: row[key] for key in compact_keys} for row in run["rows"]]
    write_csv(output / "results.csv", compact)
    for name in ("paired_deltas", "repair_delta_summary", "method_summary"):
        write_csv(output / f"{name}.csv", tables[name])
    write_csv(output / "C_sign_changes.csv", tables["per_cell_C_signs"])
    (output / "summary.json").write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(source / "protocol_snapshot.json", output / "protocol_snapshot.json")
    make_figure(output, tables)
    write_summary(output, tables)
    # Refuse to certify a report if its input files changed during generation.
    for name, digest in run["input_sha256"].items():
        require(sha256(name) == digest, f"Source changed during summary: {name}")
    manifest = {"status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_run": repo_relative(source), "protocol_version": VERSION,
                "input_sha256": run["input_sha256"],
                "recorded_experiment_source_sha256": run["config"]["source_sha256"],
                "report_source_sha256": {"project/summarize_repair_sensitivity.py": sha256(__file__)},
                "new_label_queries": 0, "refits": 0,
                "output_sha256": {repo_relative(path): sha256(path) for path in sorted(output.iterdir()) if path.is_file()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    tables = summarize(args.input, args.output)
    print(f"Saved {len(tables['paired_deltas'])} paired comparisons and all-C figures to {args.output}")
    return tables


if __name__ == "__main__":
    main()
