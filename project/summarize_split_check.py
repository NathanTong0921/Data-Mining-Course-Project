"""Score saved predictions from two grouped splits; pair methods only within a split."""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
from collections import Counter
import math
from pathlib import Path
import statistics

import numpy as np

from project import summarize_representation as rep
from project.encode_minilm import list_hash
from project.summarize_budget_v2 import require, save_json
from project.summarize_repair_sensitivity import read_json, sha256, write_csv


OLD_SEED = 20261012
NEW_SEED = 20261104
NEW_VERSION = "2026-11-04-split-robustness-v1"
METHOD_FIELDS = ("C", "n_gold", "n_weak", "weight_gold", "weight_weak", "source_class_counts_and_weights")


def confusions(truth, prediction):
    return {"positive_test": int(np.sum(truth == 1)), "negative_test": int(np.sum(truth == 0)),
            "false_positives": int(np.sum((truth == 0) & (prediction == 1))),
            "false_negatives": int(np.sum((truth == 1) & (prediction != 1))),
            "abstentions": int(np.sum(prediction == -1))}


def validate_new(fresh, new_rep, old_sources, data, original_encoder):
    cfg = read_json(new_rep / "config.json")
    protocol = read_json(new_rep / "protocol_snapshot.json")
    require(cfg["protocol"] == protocol and protocol["protocol_version"] == "2026-11-04-split-minilm-v1"
            and protocol["split_seed"] == NEW_SEED and protocol["encoder"] == original_encoder,
            "MiniLM source encoder or split differs")
    status = read_json(new_rep / "status.json")
    boundary = read_json(new_rep / "evaluation_boundary.json")
    require(status["status"] == "completed" and status["result_rows"] == 74 and status["split_seed"] == NEW_SEED
            and boundary["fitted_method_count"] == 74 and boundary["all_requested_fits_completed"]
            and boundary["evaluated_after_all_fits"] and not boundary["test_labels_used_for_selection_or_tuning"],
            "Incomplete MiniLM replay or wrong scoring boundary")
    require(all(cfg[k] == 0 for k in ("new_label_queries", "rule_refits", "label_model_refits", "new_C_selections")),
            "Unexpected changes during MiniLM replay")
    minis = read_json(new_rep / "results.json")
    require(len(minis) == 74 and all(r["representation"] == "minilm" for r in minis), "Invalid MiniLM grid")
    rows, split_info, frozen_inputs = [], {}, {}
    for d in rep.DATASETS:
        root, previous = fresh[d], old_sources[d]
        require(repo_path(cfg["source_paths"][d]) == root, "MiniLM replay points to a different run")
        base_cfg, base_status = read_json(root / "config.json"), read_json(root / "status.json")
        before, split = (read_json(p / "split.json") for p in (previous, root))
        protocol = read_json(previous / "protocol_snapshot.json")
        protocol["split"]["seed"] = NEW_SEED
        protocol["protocol_version"] = NEW_VERSION
        require(base_status["status"] == "completed" and base_status["result_rows"] == 37
                and base_status["split_seed"] == NEW_SEED and len(base_status["repair_statuses"]) == 12
                and protocol == read_json(root / "protocol_snapshot.json") == base_cfg["protocol"]
                and repo_path(base_cfg["reference_path"]) == previous
                and before["split_seed"] == OLD_SEED and split["split_seed"] == NEW_SEED,
                f"Wrong fresh or reference split in {d}")
        require(sha256(data[d]) == base_cfg["data_manifest"]["content"]["csv_sha256"]
                == read_json(previous / "config.json")["data_manifest"]["content"]["csv_sha256"],
                "Author corpus differs between splits")
        old_train, old_test = set(before["train_ids"]), set(before["test_ids"])
        train, test = set(split["train_ids"]), set(split["test_ids"])
        require(old_train | old_test == train | test and test != old_test and not (train & test)
                and len(train) == len(split["train_ids"]) and len(test) == len(split["test_ids"]),
                "Corpus or new partition IDs inconsistent")
        info = {"old_train": len(old_train), "old_test": len(old_test), "new_train": len(train),
                "new_test": len(test), "shared_test": len(old_test & test),
                "old_train_new_test": len(old_train & test)}
        require(info["shared_test"] == read_json(root / "split_overlap.json")["old_test_new_test"],
                "Saved test overlap is inconsistent")
        order = {r["id"]: (r["partition"], r["clean_text_sha256"]) for r in split["records"]}
        require(all(order[i][0] == "train" for i in train) and all(order[i][0] == "test" for i in test)
                and not ({order[i][1] for i in train} & {order[i][1] for i in test}), "Train/test text overlap")
        rep.validate_ledgers(root)
        within_seeds = []
        for s in rep.SEEDS:
            old_paid, new_paid = [read_json(p / f"seed_{s}/budget_150/paid_prefix.json")["entries"]
                                  for p in (previous, root)]
            within_seeds.append(len({r["id"] for r in old_paid} & {r["id"] for r in new_paid}))
        info["paid_overlap_at_150_same_seed"] = within_seeds
        info["repair_statuses"] = dict(Counter(base_status["repair_statuses"]))
        split_info[d] = info
        frozen_inputs[d] = {"source_results_sha256": sha256(root / "results.json"),
                            "author_data_sha256": sha256(data[d]), "new_split_sha256": sha256(root / "split.json"),
                            "original_split_sha256": sha256(previous / "split.json")}
        base_rows = read_json(root / "results.json")
        for row in base_rows:
            require(row["dataset"] == d and row["protocol_version"] == NEW_VERSION, "Wrong TF-IDF result source")
            rows.append({**row, "representation": "tfidf"})
    indexed = rep.index_grid(rows + minis)
    return indexed, split_info, frozen_inputs


def score_partition(indexed, source, feature_run, split_seed, d, data):
    split = read_json(source / "split.json")
    ids = split["test_ids"]
    truth = rep.heldout_labels(data, ids)
    output = []
    for (dataset, representation, seed, budget, method), row in indexed.items():
        if dataset != d:
            continue
        name = method.replace("+", "_") + "_test_predictions.csv"
        folder = Path(".") if seed is None else Path(f"seed_{seed}/budget_{budget}")
        if split_seed == NEW_SEED and representation == "tfidf":
            path = source / folder / name
        else:
            path = feature_run / d / representation / folder / name
            require(artifact_path(row["prediction_file"], feature_run) == path and
                    row["prediction_sha256"] == sha256(path), f"Unexpected prediction file at {path}")
        if split_seed == NEW_SEED:
            # The three budgeted methods use exactly the same paid training IDs and C.
            target = read_json(source / folder / (method.replace("+", "_") + "_training.json"))
            paid = [] if seed is None else read_json(source / folder / "paid_prefix.json")["entries"]
            paid_ids = [e["id"] for e in paid]
            require(len(set(paid_ids)) == budget and all(split["train_ids"][e["position"]] == e["id"]
                    and e["label"] in (0, 1) for e in paid) and target.get("paid_ids", []) == paid_ids,
                    "Paid IDs disagree with training records")
            c = 1000 if seed is None else read_json(source / folder / "C_selection.json")["selected_C"]
            require(row["C"] == c and all(row[k] == target[k] for k in METHOD_FIELDS), "Training/C mismatch")
            if representation == "minilm":
                require(row["paid_ids_sha256"] == list_hash(paid_ids), "Replayed query IDs differ")
        prediction = rep.predictions(path, ids)
        metrics = rep.scores(truth, prediction)
        require(all(math.isclose(row[k], v, rel_tol=0, abs_tol=1e-12) for k, v in metrics.items()),
                f"Metric does not agree with saved prediction: {path}")
        output.append(dict(split_seed=split_seed, dataset=d, representation=representation, seed=seed,
                    budget=budget, method=method, C=row["C"], **metrics, **confusions(truth, prediction)))
    return output


def comparison_tables(per_split):
    pairs, summaries = [], []
    for split_seed, indexed in per_split.items():
        within, summary = rep.paired_tables(indexed)
        pairs.extend(dict(split_seed=split_seed, **row) for row in within)
        summaries.extend(dict(split_seed=split_seed, **row) for row in summary)
    return pairs, summaries


def strict_order_count(paired, split_seed, budget):
    rows = [r for r in paired if (r["split_seed"], r["dataset"], r["representation"], r["budget"])
            == (split_seed, "sms", "minilm", budget)]
    require(len(rows) == len(rep.SEEDS), "Missing SMS contrast")
    return sum(r["direct"] - r["repair"] > rep.TOL and r["repair"] - r["original"] > rep.TOL for r in rows)


def plot_repair_gain(output, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = {(r["split_seed"], r["dataset"], r["representation"], r["budget"]): r["repair_minus_original_mean"]
             for r in summaries}
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0), sharey="row")
    for row, (dataset, name) in enumerate((("sms", "SMS"), ("agnews", "AG News"))):
        for col, (representation, rep_name) in enumerate((("tfidf", "TF-IDF"), ("minilm", "MiniLM"))):
            ax = axes[row, col]
            ax.axhline(0, color="#555555", linewidth=1)
            for seed, label, style, color in ((OLD_SEED, "Original split", "o--", "#0072B2"),
                                              (NEW_SEED, "New split", "s-", "#D55E00")):
                values = [table[seed, dataset, representation, b] for b in rep.BUDGETS]
                ax.plot(rep.BUDGETS, values, style, color=color, linewidth=1.8,
                        markersize=5, label=label)
            ax.set(title=f"{name}  /  {rep_name}", xticks=rep.BUDGETS)
            ax.grid(axis="y", alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel("Queried labels")
            if col == 0:
                ax.set_ylabel("Macro-F1 gain from repair")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .075, 1, 1))
    fig.savefig(output / "repair_gain_across_splits.png", dpi=175)
    plt.close(fig)


def report(pairs, summaries, models, info):
    table = {(r["split_seed"], r["dataset"], r["representation"], r["budget"]): r for r in summaries}
    lines = ["# Sensitivity of repair gains to the grouped train/test split", "",
             "SMS and binary AG News use two splits grouped by cleaned text. Each split has its own queries, C selection, repairs and classifier fits. "
             "Methods within each split and budget share the same gold labels. The representations are TF-IDF and frozen MiniLM.", "",
             "Direct (D) uses gold alone. Original (W) and Repaired (R) add weak labels. The tables report macro-F1. "
             "R−W isolates the difference associated with editing rules, and R−D compares repaired supervision with direct training.", "",
             "## Prespecified comparisons", ""]
    for b in (100, 150):
        counts = [strict_order_count(pairs, s, b) for s in (OLD_SEED, NEW_SEED)]
        lines.append(f"- SMS, MiniLM and {b} labels: seeds with Direct > Repaired > Original: "
                     f"first split {counts[0]}/3, second split {counts[1]}/3.")
    for rep_id, title in (("tfidf", "TF-IDF"), ("minilm", "MiniLM")):
        counts = [sum(table[s, "agnews", rep_id, b]["repair_minus_original_mean"] < -rep.TOL
                      for b in rep.BUDGETS) for s in (OLD_SEED, NEW_SEED)]
        lines.append(f"- AG News with {title}: budgets with a negative mean repair gain: first split {counts[0]}/4, second split {counts[1]}/4.")
    lines.extend(["", "![Mean repair gain in macro-F1 by split](repair_gain_across_splits.png)", "",
                  "Each point averages paired differences across three query seeds. Positive values favor repair. "
                  "The panels share a vertical scale within each dataset."])
    for d, title in (("sms", "SMS"), ("agnews", "AG News")):
        ov = info[d]
        label = "spam" if d == "sms" else "Business"
        lines.extend(["", f"## {title}", "", f"First test split: {ov['old_test']} examples ({ov['old_test_positives']} {label}). "
                      f"Second test split: {ov['new_test']} examples ({ov['new_test_positives']} {label}). "
                      f"The test sets share {ov['shared_test']} examples.", "",
                      "| Representation | Labels | D second | W second | R second | R−W first | R−W second ± SD | Second R−W positive/negative/tied | R−D first | R−D second |",
                      "|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|"])
        for rep_id, display in (("tfidf", "TF-IDF"), ("minilm", "MiniLM")):
            for b in rep.BUDGETS:
                old, new = [table[s, d, rep_id, b] for s in (OLD_SEED, NEW_SEED)]
                signs = "/".join(str(new["repair_minus_original_" + sign]) for sign in ("positive", "negative", "tied"))
                lines.append(f"| {display} | {b} | {new['direct_mean']:.4f} | {new['original_mean']:.4f} | "
                             f"{new['repair_mean']:.4f} | {old['repair_minus_original_mean']:+.4f} | "
                             f"{new['repair_minus_original_mean']:+.4f} ± {new['repair_minus_original_sd']:.4f} | "
                             f"{signs} | {old['repair_minus_direct_mean']:+.4f} | {new['repair_minus_direct_mean']:+.4f} |")
        weak = [r for r in models if r["split_seed"] == NEW_SEED and r["budget"] == 0 and r["dataset"] == d]
        values = {r["representation"]: r["macro_f1"] for r in weak}
        lines += ["", f"Second split, zero-query Weak: TF-IDF {values['tfidf']:.4f}, MiniLM {values['minilm']:.4f}. "
                  f"Of 12 repair attempts on the second split, {ov['repair_statuses'].get('repaired', 0)} met all targets, "
                  f"{ov['repair_statuses'].get('partial_target_realization', 0)} met them partially, "
                  f"and {ov['repair_statuses'].get('fallback_original', 0)} used the original rules."]
    lines += ["", "## Comparing complete training configurations", "",
              "This exploratory comparison at 150 SMS labels varies both the representation and the training labels. Values are mean macro-F1.", "",
              "| Split | MiniLM Direct | TF-IDF Repaired + gold |", "|---|---:|---:|"]
    for s, label in ((OLD_SEED, "First"), (NEW_SEED, "Second")):
        direct = table[s, "sms", "minilm", 150]["direct_mean"]
        repaired = table[s, "sms", "tfidf", 150]["repair_mean"]
        lines.append(f"| {label} | {direct:.4f} | {repaired:.4f} |")
    lines += ["", "To isolate the repair gain, compare R with W using the same representation.", "",
              "## Missed spam and false alarms", "",
              "MiniLM at 150 labels on the full test set of each split. Counts and recall are averaged over three query seeds.", "",
              "| Split | Method | Spam texts | Ordinary texts | Spam recall | Mean false negatives | Mean false positives |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for s, label in ((OLD_SEED, "First"), (NEW_SEED, "Second")):
        for method in rep.METHODS:
            cells = [r for r in models if (r["split_seed"], r["dataset"], r["representation"], r["budget"], r["method"])
                     == (s, "sms", "minilm", 150, method)]
            recall, fn, fp = [statistics.mean(r[k] for r in cells)
                              for k in ("recall_class_1", "false_negatives", "false_positives")]
            lines.append(f"| {label} | {method} | {cells[0]['positive_test']} | {cells[0]['negative_test']} | "
                         f"{recall:.1%} | {fn:.1f} | {fp:.1f} |")
    lines += ["", "## Scope", "",
              "Scores are paired within a split, seed and budget, then averaged over three seeds. The two splits overlap. "
              "The same seed queries different examples on different splits. Budgets use nested prefixes. Sample SD describes query variation. "
              "The first test set was inspected during development. Changing the split changes training examples, feedback and test examples together. "
              "Initial rules and the frozen encoder are existing resources. Rule-writing costs and pretraining overlap are unknown.", "",
              "See [model scores and error counts](model_scores.csv), [paired results by seed](paired_by_split.csv) "
              "and [budget summaries](summary_by_split.csv)."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "sms-input", "agnews-input", "minilm-input", "sms-data", "agnews-data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    original, mini, out = (repo_path(path) for path in (args.original, args.minilm_input, args.output))
    fresh = {d: repo_path(getattr(args, d + "_input")) for d in rep.DATASETS}
    data = {d: repo_path(getattr(args, d + "_data")) for d in rep.DATASETS}
    old_cfg = read_json(original / "config.json")
    old_sources = {d: repo_path(old_cfg["source_paths"][d]) for d in rep.DATASETS}
    require(all(not out.is_relative_to(root) for root in (original, mini, *fresh.values(), *old_sources.values())),
            "Report cannot be written inside a source run")
    if out.exists():
        raise FileExistsError(f"Choose a new report directory: {out}")
    old_idx = rep.validate(original)
    new_idx, info, hashes = validate_new(fresh, mini, old_sources, data, old_cfg["protocol"]["encoder"])
    models = []
    for seed, indexed, sources, run in ((OLD_SEED, old_idx, old_sources, original), (NEW_SEED, new_idx, fresh, mini)):
        for d in rep.DATASETS:
            local = score_partition(indexed, sources[d], run, seed, d, data[d])
            info[d]["old_test_positives" if seed == OLD_SEED else "new_test_positives"] = local[0]["positive_test"]
            models.extend(local)
    pairs, summaries = comparison_tables({OLD_SEED: old_idx, NEW_SEED: new_idx})
    require((len(models), len(pairs), len(summaries)) == (296, 96, 32), "Incomplete two-split comparison")
    rendered = report(pairs, summaries, models, info)
    out.mkdir(parents=True)
    for file, rows in (("model_scores.csv", models), ("paired_by_split.csv", pairs), ("summary_by_split.csv", summaries)):
        write_csv(out / file, rows)
    plot_repair_gain(out, summaries)
    (out / "README.md").write_text(rendered, encoding="utf-8")
    save_json(out / "verification.json", {"models_rescored": len(models), "within_split_paired_cells": len(pairs),
              "old_representation_results_sha256": sha256(original / "results.json"),
              "new_minilm_results_sha256": sha256(mini / "results.json"), "source_hashes": hashes,
              "datasets": info})
    print(f"Verified {len(models)} model results over two splits; report at {out}")


if __name__ == "__main__":
    main()
