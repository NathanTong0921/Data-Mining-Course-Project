"""Summarize all cached-supervision factorial arms without fitting models.

python -m project.summarize_repair_mechanism --input RUN --output NEW_REPORT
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

VERSION = "2026-11-03-weak-label-mechanism-v1"
BASE_SHA = "da6c28c7a478b18ee3d6eca8587fcf941d8b30397a4d7590ba091a8b667eaa79"
DATASETS = ("sms", "agnews")
BUDGETS = (20, 50, 100, 150)
SEEDS = (1, 2, 3)
ARMS = ("original", "old_only", "new_only", "full")
WEIGHTINGS = ("class_balanced", "uniform_weak")
CONTRASTS = ("total", "old_without_new", "new_without_old", "old_with_new", "new_with_old", "interaction")
FORMULAS = dict(zip(CONTRASTS, ("F11 - F00", "F10 - F00", "F01 - F00", "F11 - F01", "F11 - F10",
                               "F11 - F10 - F01 + F00")))
METRICS = ("macro_f1", "recall_class_1", "accuracy")
COUNTS = ("n_gold", "n_weak", "n_old_weak", "n_new_weak")
MASSES = ("weight_gold", "weight_weak", "weight_old_weak", "weight_new_weak")
TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(repo_path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(repo_path(path).read_bytes()).hexdigest()


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=TOLERANCE)


def sign(value):
    return 1 if value > TOLERANCE else -1 if value < -TOLERANCE else 0


def row_key(row):
    return tuple(row[key] for key in ("dataset", "budget", "seed", "weighting", "arm"))


def validate_rows(rows):
    require(isinstance(rows, list) and len(rows) == 192, "Expected exactly 192 results")
    expected = {(d, b, s, w, a) for d in DATASETS for b in BUDGETS for s in SEEDS
                for w in WEIGHTINGS for a in ARMS}
    lookup = {}
    required = ("dataset", "budget", "seed", "weighting", "arm", "C", "query_count", *METRICS, *COUNTS, *MASSES)
    for row in rows:
        require(isinstance(row, dict) and all(key in row for key in required), "Missing result fields")
        require(all(isinstance(row[key], str) for key in ("dataset", "weighting", "arm")), "Invalid grid names")
        require(all(type(row[key]) is int for key in ("budget", "seed", "query_count", *COUNTS)),
                "Grid/count fields must be integers")
        key = row_key(row)
        require(key in expected, f"Unexpected grid cell: {key}")
        require(key not in lookup, f"Duplicate grid cell: {key}")
        require(row["query_count"] == row["n_gold"] == row["budget"], f"Budget/gold mismatch: {key}")
        require(finite(row["C"]) and row["C"] in (100, 1000, 10000), f"Invalid source C: {key}")
        for metric in METRICS:
            require(finite(row[metric]) and 0 <= row[metric] <= 1, f"Invalid {metric}: {key}")
        require(all(row[name] >= 0 for name in COUNTS), f"Negative cohort count: {key}")
        require(row["n_old_weak"] + row["n_new_weak"] == row["n_weak"], f"Weak cohort counts do not sum: {key}")
        require(all(finite(row[name]) and 0 <= row[name] <= 1 + TOLERANCE for name in MASSES),
                f"Invalid cohort mass: {key}")
        require(close(row["weight_gold"] + row["weight_weak"], 1), f"Total source mass differs: {key}")
        require(close(row["weight_old_weak"] + row["weight_new_weak"], row["weight_weak"]),
                f"Weak cohort masses do not sum: {key}")
        require(close(row["weight_gold"], .5 if row["n_weak"] else 1)
                and close(row["weight_weak"], .5 if row["n_weak"] else 0), f"Wrong source masses: {key}")
        for count, weight in (("n_old_weak", "weight_old_weak"), ("n_new_weak", "weight_new_weak")):
            require((row[count] == 0 and close(row[weight], 0)) or (row[count] > 0 and row[weight] > 0),
                    f"Empty/nonempty cohort mass mismatch: {key}")
        if row["weighting"] == "uniform_weak" and row["n_weak"]:
            require(close(row["weight_old_weak"], row["weight_weak"] * row["n_old_weak"] / row["n_weak"]),
                    f"Uniform-weak cohort mass differs from count share: {key}")
        if "additional_training_queries" in row:
            require(row["additional_training_queries"] == 0, "Replay acquired additional labels")
        if "protocol_version" in row:
            require(row["protocol_version"] == VERSION, "Mixed row protocols")
        lookup[key] = row
    require(set(lookup) == expected, "Missing factorial grid cells")
    for dataset in DATASETS:
        for budget in BUDGETS:
            for seed in SEEDS:
                cell = [lookup[(dataset, budget, seed, w, a)] for w in WEIGHTINGS for a in ARMS]
                require(len({row["C"] for row in cell}) == 1, "C differs across arms/weightings")
                for arm in ARMS:
                    first, second = [lookup[(dataset, budget, seed, w, arm)] for w in WEIGHTINGS]
                    require(all(first[name] == second[name] for name in COUNTS), "Counts differ between weighting tracks")
                for weighting in WEIGHTINGS:
                    original, old, new, full = [lookup[(dataset, budget, seed, weighting, arm)] for arm in ARMS]
                    require(original["n_new_weak"] == old["n_new_weak"] == 0, "Old-only arms contain new weak samples")
                    require(original["n_old_weak"] == new["n_old_weak"]
                            and old["n_old_weak"] == full["n_old_weak"]
                            and new["n_new_weak"] == full["n_new_weak"], "Factorial cohort membership counts differ")
                    require(old["n_old_weak"] <= original["n_old_weak"], "Old-only arm increases original support")
    return lookup


def validate_run(path):
    root = repo_path(path)
    names = ("status.json", "config.json", "protocol_snapshot.json", "results.json")
    files = {name: read_json(root / name) for name in names}
    status, config, protocol = (files[name] for name in names[:3])
    require(status.get("status") == "completed", "Mechanism run is not completed")
    require(config.get("protocol_version") == VERSION, "Unsupported mechanism run")
    expected = {"protocol_version": VERSION, "base_protocol_sha256": BASE_SHA, "datasets": list(DATASETS),
                "budgets": list(BUDGETS), "seeds": list(SEEDS), "arms": list(ARMS),
                "weightings": list(WEIGHTINGS), "model_rows": 192, "factorial_rows": 48, "endpoint_parities": 48}
    for key, value in expected.items():
        require(protocol.get(key) == value, f"Protocol {key} differs")
    require(protocol.get("analysis", {}).get("sign_zero_tolerance") == TOLERANCE, "Sign tolerance differs")
    for name, formula in FORMULAS.items():
        require(protocol.get("contrasts", {}).get(name) == formula, f"Contrast definition differs: {name}")
    if "protocol" in config:
        require(config["protocol"] == protocol, "Config and snapshot protocols differ")
    for key, count in (("result_rows", 192), ("model_rows", 192), ("factorial_rows", 48), ("new_label_queries", 0)):
        if key in status:
            require(status[key] == count, f"Completed status has wrong {key}")
    hashes = config.get("source_sha256")
    require(isinstance(hashes, dict) and bool(hashes), "Source hashes are missing")
    require(all(isinstance(path, str) and isinstance(digest, str) and len(digest) == 64
                and all(char in "0123456789abcdef" for char in digest) for path, digest in hashes.items()),
            "Malformed source hash")
    validate_rows(files["results.json"])
    return {"path": root, "rows": files["results.json"], "config": config,
            "input_sha256": {repo_relative(root / name): sha256(root / name) for name in names}}


def factorial_contrasts(f00, f10, f01, f11):
    values = {"total": f11 - f00, "old_without_new": f10 - f00, "new_without_old": f01 - f00,
              "old_with_new": f11 - f01, "new_with_old": f11 - f10, "interaction": f11 - f10 - f01 + f00}
    require(close(values["total"], values["old_without_new"] + values["new_without_old"] + values["interaction"]),
            "Factorial interaction identity failed")
    require(close(values["total"], values["old_without_new"] + values["new_with_old"])
            and close(values["total"], values["new_without_old"] + values["old_with_new"]),
            "Factorial path identity failed")
    return values


def aggregate(rows):
    lookup = validate_rows(rows)
    factorial, contrasts, methods, cohorts = [], [], [], []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for weighting in WEIGHTINGS:
                block = []
                for seed in SEEDS:
                    source = [lookup[(dataset, budget, seed, weighting, arm)] for arm in ARMS]
                    values = [row["macro_f1"] for row in source]
                    row = {"dataset": dataset, "budget": budget, "seed": seed,
                           "weighting": weighting, "C": source[0]["C"],
                           **dict(zip(("F00", "F10", "F01", "F11"), values)),
                           **factorial_contrasts(*values),
                           "old_lost": source[0]["n_old_weak"] - source[1]["n_old_weak"]}
                    factorial.append(row)
                    block.append(row)
                group = {"dataset": dataset, "budget": budget, "weighting": weighting}
                for contrast in CONTRASTS:
                    values = [row[contrast] for row in block]
                    contrasts.append({**group, "contrast": contrast, "n_seeds": 3,
                                      "mean": statistics.mean(values), "sd": statistics.stdev(values),
                                      "positive_seeds": sum(sign(value) == 1 for value in values),
                                      "negative_seeds": sum(sign(value) == -1 for value in values),
                                      "tied_seeds": sum(sign(value) == 0 for value in values)})
                for arm in ARMS:
                    group_rows = [lookup[(dataset, budget, seed, weighting, arm)] for seed in SEEDS]
                    for output, keys in ((methods, METRICS), (cohorts, (*COUNTS, *MASSES))):
                        detail = {**group, "arm": arm, "n_seeds": 3}
                        for name in keys:
                            values = [row[name] for row in group_rows]
                            detail.update({name + "_mean": statistics.mean(values), name + "_sd": statistics.stdev(values)})
                        output.append(detail)
    return {"factorial_deltas": factorial, "contrast_summary": contrasts,
            "method_summary": methods, "cohort_summary": cohorts,
            "scope": "Cached hard-weak-label interventions; all four arms and both weight tracks retained",
            "sd_definition": "Sample SD across three query seeds at one fixed split; not a confidence interval",
            "interpretation": "Neither changed old labels nor new weak labels are verified corrections. "
            "Addition changes weak composition and per-row weights; isolated effects need not add to total.",
            "dependence": "Nested budgets and reused arms/weights/test data are not independent replications"}


def write_csv(path, rows):
    with repo_path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(output, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    curves = (("old_without_new", "Old changes alone", "#0072B2", "o"),
              ("new_without_old", "New supervision alone", "#D55E00", "s"),
              ("total", "Full repair", "#009E73", "^"))
    names = {"sms": "SMS", "agnews": "AG News", "class_balanced": "Class-balanced weak labels",
             "uniform_weak": "Uniform weak-label weights"}
    for row_index, weighting in enumerate(WEIGHTINGS):
        for column, dataset in enumerate(DATASETS):
            axis = axes[row_index, column]
            axis.axhline(0, color="#777777", linewidth=1)
            for contrast, label, color, marker in curves:
                local = [row for row in tables["contrast_summary"] if row["dataset"] == dataset
                         and row["weighting"] == weighting and row["contrast"] == contrast]
                axis.errorbar([row["budget"] for row in local], [row["mean"] for row in local],
                              yerr=[row["sd"] for row in local], label=label, color=color,
                              marker=marker, linewidth=1.8, capsize=3)
            axis.set(title=f"{names[dataset]} | {names[weighting]}", xticks=BUDGETS)
            if row_index == 1:
                axis.set_xlabel("Unique labels already queried")
            if column == 0:
                axis.set_ylabel("Macro-F1 difference from original")
            axis.grid(axis="y", alpha=.2)
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .085), ncol=3, frameon=False)
    fig.suptitle("What changes in repair supervision contribute to downstream performance?")
    fig.text(.5, .055, "Isolated old and new effects need not sum to full repair: interaction is reported separately.",
             ha="center", fontsize=9)
    fig.text(.5, .025, "Fixed split; three query seeds; sample SD, not confidence intervals. Both weight tracks retained; development ablation.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .15, 1, .95))
    fig.savefig(output / "mechanism_contrasts.png", dpi=220)
    fig.savefig(output / "mechanism_contrasts.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_summary(output, tables):
    lines = ["# Factorial ablation of repaired weak supervision", "",
             "All four cached-label arms and both predeclared weighting tracks are reported. "
             "Each dataset/seed/budget shares its original paid-CV C across all eight models. "
             "This report performs no model fits, queries or selection of a test-score winner.", "",
             "| Arm | Original support | Originally uncovered support |",
             "|---|---|---|", "| F00 / original | Original labels | Abstain |",
             "| F10 / old_only | Repaired labels | Abstain |",
             "| F01 / new_only | Original labels | Repaired labels |",
             "| F11 / full | Repaired labels | Repaired labels |", "",
             "Gold overrides each arm once. 'Old' denotes the original weak-label support after excluding paid positions. "
             "Changes on old support may include flips or abstentions; they are not known corrections. "
             "These hybrids intervene on hard weak-label inputs and need not correspond to a realizable rule set.", "",
             "## All conditional contrasts", "",
             "F is held-out macro-F1 within one matched block. Formulas:", ""]
    lines.extend(f"- {name}: `{formula}`." for name, formula in FORMULAS.items())
    lines += ["", "The two isolated effects do not generally sum to total: "
              "total = old_without_new + new_without_old + interaction. "
              "Classifier fitting, reweighting and nonlinear F1 can produce interaction; no causal percentage attribution is made.", "",
              "![Old/new supervision and full repair](mechanism_contrasts.png)", ""]
    for weighting in WEIGHTINGS:
        lines += [f"## {weighting}", "",
                  "| Dataset | Budget | Contrast | Mean | Sample SD | Positive / negative / tied seeds |",
                  "|---|---:|---|---:|---:|---:|"]
        for row in tables["contrast_summary"]:
            if row["weighting"] == weighting:
                lines.append(f"| {row['dataset']} | {row['budget']} | {row['contrast']} | {row['mean']:+.4f} | "
                             f"{row['sd']:.4f} | {row['positive_seeds']} / {row['negative_seeds']} / {row['tied_seeds']} |")
        lines.append("")
    loss_cells = {(row["dataset"], row["budget"], row["seed"]) for row in tables["factorial_deltas"] if row["old_lost"] > 0}
    lines += ["## Weighting and interpretation", "",
              "The class-balanced track preserves the v2 weighting formula, not identical per-row weights across arms. "
              "Uniform-weak preserves gold balancing and source masses while dividing weak mass equally over included weak samples. "
              "Adding new weak samples still dilutes old weak weights. Neither track isolates a pure causal coverage effect.", "",
              f"{len(loss_cells)} / 24 source cells lose weak support on originally covered, unpaid positions. "
              "When there is no loss, the uniform-weak original/old_only and new_only/full comparisons can hold support and "
              "per-position weights fixed while changing old-support labels; exact equality is checked by the runner. "
              "This report validates cohort totals but does not independently certify per-position membership or label correctness.", "",
              "All 48 matched blocks are retained. Three query seeds share a fixed split; budgets, arms and weight tracks reuse data. "
              "SD is not a confidence interval and blocks are not independent replications. Datasets are not pooled.", "",
              "Previous test outcomes informed development. This is not untouched confirmation, a new repair algorithm, "
              "or evidence of universal repair necessity. Initial rule-creation costs and the adequacy of stronger supervised baselines remain outside this ablation.", "",
              "Tables: [all model scores and cohorts](results.csv), [all factorial blocks](factorial_deltas.csv), "
              "[all contrast statistics](contrast_summary.csv), [method statistics](method_summary.csv), "
              "[cohort statistics](cohort_summary.csv), [protocol](protocol_snapshot.json).", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def summarize(input_path, output_path):
    source, output = repo_path(input_path), repo_path(output_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new/empty report directory")
    require(output != source and source not in output.parents, "Report must be outside source run")
    run = validate_run(source)
    tables = aggregate(run["rows"])
    output.mkdir(parents=True, exist_ok=True)
    compact_keys = ("dataset", "budget", "seed", "weighting", "arm", "C", "query_count", *METRICS, *COUNTS, *MASSES)
    write_csv(output / "results.csv", [{name: row[name] for name in compact_keys} for row in run["rows"]])
    for name in ("factorial_deltas", "contrast_summary", "method_summary", "cohort_summary"):
        write_csv(output / f"{name}.csv", tables[name])
    (output / "summary.json").write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(source / "protocol_snapshot.json", output / "protocol_snapshot.json")
    make_figure(output, tables)
    write_summary(output, tables)
    for name, digest in run["input_sha256"].items():
        require(sha256(name) == digest, f"Source changed during summary: {name}")
    manifest = {"status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
                "protocol_version": VERSION, "source_run": repo_relative(source), "input_sha256": run["input_sha256"],
                "recorded_experiment_source_sha256": run["config"]["source_sha256"],
                "report_source_sha256": {"project/summarize_repair_mechanism.py": sha256(__file__)},
                "new_label_queries": 0, "refits": 0,
                "output_sha256": {repo_relative(p): sha256(p) for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    tables = summarize(args.input, args.output)
    print(f"Saved {len(tables['factorial_deltas'])} factorial blocks with all six contrasts to {args.output}")
    return tables


if __name__ == "__main__":
    main()
