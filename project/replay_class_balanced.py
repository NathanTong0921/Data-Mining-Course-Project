"""Exploratory cached-label replay after observing the original SMS outcome.

Only class weights WITHIN each supervision source change. Gold labels are read
exclusively from the completed runs' query ledgers. There is no label acquisition,
rule repair, weak-label refit, hyperparameter search, or untouched-test claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from project.run_experiments import (
    LABEL_MODEL_SEED, LOGREG_C, classification_metrics, environment_record,
    feature_frame, load_data, partition_indices, save_json, training_targets,
)
from project.summarize_results import (
    DATASETS, DISPLAY_NAMES, METHODS, METHOD_COLORS, budget_summary, read_json,
    validate_run,
)


PROTOCOL_PATH = Path(__file__).resolve().with_name("balanced_diagnostic_protocol.json")


def balanced_training_targets(weak, gold, method):
    """Preserve source mass and divide it equally among its observed classes."""
    positions, targets, _, detail = training_targets(weak, gold, method)
    weights = np.zeros(len(targets), dtype=float)
    counts = {}
    offset = 0
    for source in ("gold", "weak"):
        size = detail[f"n_{source}"]
        labels = targets[offset:offset + size]
        mass = detail[f"weight_{source}"]
        classes, frequencies = np.unique(labels, return_counts=True)
        for label, frequency in zip(classes, frequencies):
            local = np.flatnonzero(labels == label) + offset
            weights[local] = mass / (len(classes) * frequency)
        counts[source] = {"class_0": int(np.count_nonzero(labels == 0)),
                          "class_1": int(np.count_nonzero(labels == 1)),
                          "present_classes": len(classes),
                          "weight_total": float(weights[offset:offset + size].sum()),
                          "class_0_weight": float(weights[offset:offset + size][labels == 0].sum()),
                          "class_1_weight": float(weights[offset:offset + size][labels == 1].sum())}
        offset += size
    detail["source_class_counts_and_weights"] = counts
    return positions, targets, weights, detail


def gold_prefix(entries, budget, train_position):
    """Return only labels already present in the paid prefix; never query more."""
    if budget < 0 or budget > len(entries):
        raise ValueError("Budget must be within the existing query ledger")
    result = {}
    for entry in entries[:budget]:
        sample_id, label = entry["id"], entry["label"]
        if sample_id not in train_position or label not in (0, 1):
            raise ValueError("Ledger contains an invalid training ID or binary label")
        position = train_position[sample_id]
        if position in result:
            raise ValueError("Duplicate query in a paid prefix")
        result[position] = int(label)
    return result


def fit_downstream(x_train, x_test, weak, gold, method, *, balance=True):
    if balance:
        positions, targets, weights, detail = balanced_training_targets(weak, gold, method)
    else:
        positions, targets, weights, detail = training_targets(weak, gold, method)
        detail["source_class_counts_and_weights"] = {}
        offset = 0
        for source in ("gold", "weak"):
            size = detail[f"n_{source}"]
            labels, source_weights = targets[offset:offset + size], weights[offset:offset + size]
            detail["source_class_counts_and_weights"][source] = {
                "class_0": int(np.count_nonzero(labels == 0)),
                "class_1": int(np.count_nonzero(labels == 1)),
                "present_classes": len(np.unique(labels)),
                "weight_total": float(source_weights.sum()),
                "class_0_weight": float(source_weights[labels == 0].sum()),
                "class_1_weight": float(source_weights[labels == 1].sum()),
            }
            offset += size
    start = time.perf_counter()
    classes = np.unique(targets)
    detail["coefficient_l2_norm"] = None
    detail["intercept"] = None
    if len(classes) < 2:
        constant = int(classes[0]) if len(classes) else -1
        prediction_train = np.full(x_train.shape[0], constant, dtype=int)
        prediction_test = np.full(x_test.shape[0], constant, dtype=int) if x_test is not None else None
        detail["classifier_status"] = "one_class_constant" if len(classes) else "no_training_labels_abstain"
    else:
        model = LogisticRegression(C=LOGREG_C, solver="liblinear", max_iter=1000,
                                   random_state=LABEL_MODEL_SEED, class_weight=None)
        model.fit(x_train[positions], targets, sample_weight=weights)
        prediction_train = model.predict(x_train).astype(int)
        prediction_test = model.predict(x_test).astype(int) if x_test is not None else None
        detail.update(classifier_status="fitted", classifier_iterations=int(model.n_iter_.max()),
                      coefficient_l2_norm=float(np.linalg.norm(model.coef_)),
                      intercept=model.intercept_.tolist())
    detail.update(
        classifier_seconds=time.perf_counter() - start,
        class_balanced_within_source=balance,
        total_training_weight=float(weights.sum()),
        target_positive_fraction=float((targets == 1).mean()) if len(targets) else None,
        weighted_target_positive_mass=float(weights[targets == 1].sum()),
        train_prediction_positive_rate=float((prediction_train == 1).mean()),
        train_prediction_abstain_rate=float((prediction_train == -1).mean()),
        additional_training_queries=0,
    )
    # This diagnostic uses only the already queried labels supplied to this
    # method. No unqueried training truth is available to this function.
    positives = [position for position, label in gold.items() if label == 1] if method != "Weak" else []
    detail["queried_gold_positive_count"] = len(positives)
    detail["queried_gold_train_recall_positive"] = float((prediction_train[positives] == 1).mean()) if positives else None
    return prediction_test, detail


def cache_labels(path, train_ids, expected_shape=None, *, with_ids=False):
    path = repo_path(path)
    with np.load(path, allow_pickle=False) as content:
        weak = np.asarray(content["weak_labels"], dtype=int)
        matrix = np.asarray(content["lf_matrix"], dtype=int)
        if with_ids and content["ids"].tolist() != train_ids:
            raise ValueError(f"Cached weak-label IDs do not match the saved training order: {path}")
    if (weak.shape != (len(train_ids),) or matrix.ndim != 2 or matrix.shape[0] != len(train_ids)
            or not np.isin(weak, [-1, 0, 1]).all() or not np.isin(matrix, [-1, 0, 1]).all()):
        raise ValueError(f"Invalid cached weak-label arrays: {path}")
    if expected_shape is not None and matrix.shape != expected_shape:
        raise ValueError(f"Repaired LF matrix shape differs from original: {path}")
    if not np.array_equal(weak == -1, np.all(matrix == -1, axis=1)):
        raise ValueError(f"Abstention mask differs between LF matrix and weak labels: {path}")
    return weak, matrix.shape


def prepare_inputs(root, protocol):
    budgets, seeds = protocol["budgets"], protocol["seeds"]
    prepared, paths, source_configs = {}, [PROTOCOL_PATH], {}
    # Both original runs must be complete before loading any training input.
    runs = {dataset: validate_run(root, dataset, "budget", budgets, seeds) for dataset in DATASETS}
    for dataset, run in runs.items():
        folder, config = run["folder"], run["config"]
        source_configs[dataset] = config
        expected_downstream = {
            "tfidf_max_features": 20000, "tfidf_ngrams": [1, 2], "tfidf_min_df": 1,
            "tfidf_sublinear_tf": True, "logreg_C": 100.0, "solver": "liblinear", "max_iter": 1000,
        }
        if any(config.get("downstream", {}).get(key) != value for key, value in expected_downstream.items()):
            raise ValueError(f"Source downstream settings differ from the fixed replay configuration: {dataset}")
        data_path = repo_path(config["arguments"]["data"])
        data, info = load_data(data_path)
        if info["source_sha256"] != config["data"]["source_sha256"]:
            raise ValueError(f"Raw data snapshot has changed: {data_path}")
        split = read_json(folder / "split.json")
        features = feature_frame(data)
        train_index, test_index, _, _ = partition_indices(
            features, data["split"].to_numpy() if "split" in data else None, config["arguments"]["split_seed"])
        train = features.iloc[train_index].reset_index(drop=True)
        test = features.iloc[test_index].reset_index(drop=True)
        if train.id.tolist() != split["train_ids"] or test.id.tolist() != split["test_ids"]:
            raise ValueError(f"Recomputed feature-only split differs from saved source split: {dataset}")
        recorded = {item["id"]: item for item in split["records"]}
        for sample in data[["id", "raw_text_sha256", "clean_text_sha256"]].to_dict(orient="records"):
            if sample["id"] not in recorded or any(recorded[sample["id"]][key] != sample[key]
                                                    for key in ("raw_text_sha256", "clean_text_sha256")):
                raise ValueError(f"Saved text hashes differ from replay input: {dataset}")
        # The curator exposes only held-out truth; training truth is discarded.
        test_truth = data.iloc[test_index].label.to_numpy(copy=True)
        del data
        baseline_path = folder / "train_baseline_labels.npz"
        weak, matrix_shape = cache_labels(baseline_path, train.id.tolist(), with_ids=True)
        repaired, ledgers = {}, {}
        paths.extend([data_path, baseline_path] + [folder / name for name in
                      ("config.json", "results.json", "status.json", "split.json")])
        for seed in seeds:
            seed_folder = folder / f"seed_{seed}"
            ledger_path = seed_folder / "query_ledger.jsonl"
            entries = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            # validate_run already checked order, IDs, budgets and split membership.
            if any(entry.get("label") not in (0, 1) for entry in entries):
                raise ValueError(f"Invalid binary queried label: {ledger_path}")
            ledgers[seed] = entries
            paths.extend([ledger_path, seed_folder / "query_order.json"])
            for budget in budgets:
                cache = seed_folder / f"budget_{budget}" / "train_repaired_labels.npz"
                repaired[(seed, budget)], _ = cache_labels(cache, train.id.tolist(), matrix_shape)
                paths.append(cache)
        prepared[dataset] = {"train": train, "test": test, "test_truth": test_truth,
                             "weak": weak, "repaired": repaired, "ledgers": ledgers}
    return prepared, paths, source_configs


def plot_summary(table, output, budgets, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.hashsalt": "rulecleaner-exploratory-class-balance"})
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    for axis, dataset in zip(axes, DATASETS):
        group = table[table.dataset == dataset]
        weak = group[group.method == "Weak"].iloc[0]
        axis.axhline(weak.macro_f1_mean, linestyle="--", color=METHOD_COLORS["Weak"], label="Weak (0 labels)")
        for method, marker in zip(METHODS, ["o", "s", "^"]):
            selected = group[group.method == method].sort_values("budget")
            axis.errorbar(selected.budget, selected.macro_f1_mean, yerr=selected.macro_f1_std,
                          color=METHOD_COLORS[method], marker=marker, capsize=3, label=method)
        axis.set(title=DISPLAY_NAMES[dataset], xlabel="Previously queried training labels reused",
                 ylim=(0, 1.02), xticks=budgets)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Macro F1 on reused test split")
    figure.suptitle("Exploratory replay: class balance within each supervision source", fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .085), ncol=4, frameon=False)
    figure.text(.5, .05, f"Mean ± 1 query-seed SD ({len(seeds)} seeds); fixed original splits; no additional training queries.",
                ha="center", fontsize=9)
    figure.text(.5, .016, "Motivated by the original SMS test outcome. These reused-test results are exploratory, not independent confirmation.",
                ha="center", fontsize=8.5)
    figure.subplots_adjust(left=.075, right=.985, top=.84, bottom=.29, wspace=.14)
    figure.savefig(output / "exploratory_macro_f1.png", dpi=220)
    figure.savefig(output / "exploratory_macro_f1.svg", metadata={"Date": None})
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/diagnostic_balanced"))
    args = parser.parse_args(argv)
    root, output = repo_path(args.root), repo_path(args.output)
    if output.exists():
        raise FileExistsError(f"Exploratory replay requires a new output directory; refusing to overwrite {output}")
    protocol = read_json(PROTOCOL_PATH)
    if (protocol.get("budgets") != [20, 50, 100, 150] or protocol.get("seeds") != [1, 2, 3]
            or protocol.get("datasets") != list(DATASETS) or protocol.get("new_training_label_queries") != 0):
        raise ValueError("The frozen exploratory protocol differs from this implementation")
    prepared, input_paths, source_configs = prepare_inputs(root, protocol)
    input_hashes = {repo_relative(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}
    budgets, seeds = protocol["budgets"], protocol["seeds"]
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "analysis_type": "exploratory sensitivity analysis after observing original SMS test degeneracy",
        "test_disclosure": protocol["test_disclosure"], "frozen_protocol": protocol,
        "frozen_protocol_sha256": hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
        "new_training_label_queries": 0, "gold_source": "original query ledger prefixes only",
        "new_rule_repairs": 0, "new_label_model_fits": 0, "hyperparameter_search": False,
        "changed_factor": "class balance within each supervision source; source mass unchanged",
        "C": LOGREG_C, "class_weight_parameter": None,
        "planned_balanced_model_procedures": 74, "planned_original_training_only_anchors": 2,
        "source_configs": source_configs, "environment": environment_record(),
    }
    save_json(output / "config.json", config)
    start = time.perf_counter()
    try:
        pending, anchors = [], []
        for dataset in DATASETS:
            source = prepared[dataset]
            train, test = source["train"], source["test"]
            positions = dict(zip(train.id, range(len(train))))
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000,
                                         lowercase=False, sublinear_tf=True)
            x_train = vectorizer.fit_transform(train.text)
            x_test = vectorizer.transform(test.text)
            procedures = [(None, 0, "Weak", source["weak"], {})]
            for seed in seeds:
                for budget in budgets:
                    gold = gold_prefix(source["ledgers"][seed], budget, positions)
                    for method in METHODS:
                        weak = source["repaired"][(seed, budget)] if method == "Repair+Gold" else source["weak"]
                        procedures.append((seed, budget, method, weak, gold))
            for seed, budget, method, weak, gold in procedures:
                prediction, detail = fit_downstream(x_train, x_test, weak, gold, method)
                row = {"dataset": dataset, "seed": seed, "budget": budget, "method": method,
                       "mode": "exploratory_balanced_replay", "query_count_reused": budget,
                       "new_training_queries": 0, "tfidf_vocabulary_size": len(vectorizer.vocabulary_),
                       **detail, "_prediction": prediction}
                pending.append(row)
                target = output / dataset
                if seed is not None:
                    target = target / f"seed_{seed}" / f"budget_{budget}"
                target.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"id": test.id, "prediction": prediction}).to_csv(
                    target / f"{method.replace('+', '_')}_test_predictions.csv", index=False)
                is_anchor = dataset == "sms" and (method == "Weak" or (seed == 1 and budget == 150 and method == "Direct"))
                if is_anchor:
                    # No test matrix is passed to original-weight anchors, so
                    # they cannot produce any new held-out score or prediction.
                    no_test_prediction, original_detail = fit_downstream(
                        x_train, None, weak, gold, method, balance=False)
                    assert no_test_prediction is None
                    for weighting, anchor_detail in [("original", original_detail), ("source_class_balanced", detail)]:
                        anchors.append({"dataset": dataset, "seed": seed, "budget": budget,
                                        "method": method, "weighting": weighting, **anchor_detail})
                print(f"exploratory {dataset} {method} seed={seed} B={budget}; no new queries", flush=True)
        if len(pending) != 74 or len(anchors) != 4:
            raise ValueError("Unexpected number of exploratory models or training-only anchor records")
        # Evaluate reused held-out labels only after all fixed procedures finish.
        rows = []
        for row in pending:
            prediction = row.pop("_prediction")
            rows.append({**row, **classification_metrics(prepared[row["dataset"]]["test_truth"], prediction, row["dataset"])})
        save_json(output / "results.json", rows)
        pd.json_normalize(rows).to_csv(output / "results.csv", index=False)
        save_json(output / "training_anchor_comparison.json", anchors)
        pd.json_normalize(anchors).to_csv(output / "training_anchor_comparison.csv", index=False)
        grouping = {(dataset, "budget"): {"rows": [row for row in rows if row["dataset"] == dataset]}
                    for dataset in DATASETS}
        table = budget_summary(grouping, budgets)
        table.to_csv(output / "budget_summary.csv", index=False)
        plot_summary(table, output, budgets, seeds)
        manifest = {"analysis_type": config["analysis_type"], "input_sha256": input_hashes,
                    "protocol": protocol, "protocol_sha256": config["frozen_protocol_sha256"],
                    "new_training_label_queries": 0,
                    "code_sha256": {repo_relative(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                                    [Path(__file__).resolve(), Path(__file__).with_name("run_experiments.py"),
                                     Path(__file__).with_name("summarize_results.py")]}}
        save_json(output / "manifest.json", manifest)
        save_json(output / "status.json", {"status": "completed", "balanced_result_rows": len(rows),
                                            "original_training_only_anchor_fits": 2,
                                            "additional_training_queries": 0,
                                            "elapsed_seconds": time.perf_counter() - start})
    except Exception as error:
        save_json(output / "status.json", {"status": "failed", "error": repr(error),
                                            "elapsed_seconds": time.perf_counter() - start})
        raise
    print(f"Saved exploratory cached-label replay to {output}", flush=True)


if __name__ == "__main__":
    main()
