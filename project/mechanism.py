"""Measure how edits to rule votes, labels, coverage and weights affect a classifier."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project.experiment import load_partition, make_features
from project.label_changes import case_study, label_changes, sms_cohorts, weak_quality
from project.training import fit_classifier, fit_label_model, metrics, predict_votes


def ablation_labels(old, new):
    covered = old >= 0
    return {
        "original": old,
        "edit_existing": np.where(covered, new, -1),
        "add_new": np.where(covered, old, new),
        "full": new,
    }


def majority(votes):
    difference = np.sum(votes == 1, axis=1) - np.sum(votes == 0, axis=1)
    return np.select([difference > 0, difference < 0], [1, 0], default=-1)


def vote_conditions(original, repaired, original_model):
    old_votes, new_votes = original["train_votes"], repaired["train_votes"]
    repaired_model = fit_label_model(new_votes)
    return {
        "A_original_votes_original_model": original["weak"],
        "B_original_votes_refit_model": predict_votes(repaired_model, old_votes),
        "C_repaired_votes_original_model": predict_votes(original_model, new_votes),
        "D_repaired_votes_refit_model": repaired["weak"],
        "M0_original_majority": majority(old_votes),
        "M1_repaired_majority": majority(new_votes),
    }


def read_labels(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ("train_votes", "weak")}


def analyze_cell(cell, metadata, train, test, features, original, original_model, analyses, ablation_reps, tables):
    condition = json.loads((cell / "condition.json").read_text(encoding="utf-8"))
    key = dict(**metadata, seed=condition["seed"], budget=condition["budget"],
               repair_status=condition["repair_status"])
    c_value = condition["C"]
    gold = {entry["position"]: entry["label"] for entry in condition["queries"]}
    repaired = read_labels(cell / "repair.npz")
    old, new = original["weak"], repaired["weak"]

    def record(table, **row):
        tables[table].append({**key, **row})

    def score(representation, weak, **weights):
        prediction = fit_classifier(*features[representation], weak, gold, c_value, **weights)
        return metrics(test.label.to_numpy(), prediction)

    if "ablation" in analyses:
        for rep, balanced in product(ablation_reps, (True, False)):
            weighting = "class_balanced" if balanced else "uniform_weak"
            base = None
            for arm, weak in ablation_labels(old, new).items():
                result = score(rep, weak, balanced=balanced)
                if arm == "original":
                    base = result["macro_f1"]
                record("ablation", representation=rep, weighting=weighting, arm=arm, **result,
                       delta_macro_f1=result["macro_f1"] - base)

    if "votes" in analyses or "weights" in analyses:
        direct = score("tfidf", None)
    if "votes" in analyses:
        for arm, weak in vote_conditions(original, repaired, original_model).items():
            result = score("tfidf", weak)
            record("votes", arm=arm, direct_macro_f1=direct["macro_f1"], **result,
                   **weak_quality(weak, train.label.to_numpy(), gold))

    if "weights" in analyses:
        record("weights", route="Direct", weak_mass=0.0, **direct)
        for (route, weak), mass in product((("Original+Gold", old), ("Repaired+Gold", new)), (.1, .25, .5)):
            record("weights", route=route, weak_mass=mass, **score("tfidf", weak, weak_mass=mass))

    if "labels" in analyses:
        for change in label_changes(old, new, train.label.to_numpy(), gold):
            record("label_changes", **change)
        if key["dataset"] == "sms":
            for cohort in sms_cohorts(train, old, new, gold):
                record("sms_cohorts", **cohort)
        else:
            case = case_study(key["dataset"], train, original, repaired, gold, cell)
            if case:
                record("examples", **case)


GROUPS = {
    "ablation": ["representation", "weighting", "arm"],
    "votes": ["arm"],
    "weights": ["route", "weak_mass"],
    "label_changes": ["true_class"],
    "sms_cohorts": ["cohort"],
}


def write_tables(tables, output):
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        if name == "examples":
            (output / "examples.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            continue
        data = pd.DataFrame(rows)
        data.to_csv(output / f"{name}.csv", index=False)
        groups = ["dataset", "policy", "budget", *GROUPS[name]]
        measures = data.columns.difference([*groups, "split_seed", "seed", "repair_status"]).tolist()
        for suffix, by in (("means", groups), ("split_means", [*groups, "split_seed"])):
            grouped = data.groupby(by, sort=False)
            means = grouped[measures].mean()
            means["settings"] = grouped.size()
            if "macro_f1" in measures:
                means["macro_f1_sd"] = grouped.macro_f1.std()
            if "delta_macro_f1" in measures:
                means["delta_macro_f1_sd"] = grouped.delta_macro_f1.std()
            means.to_csv(output / f"{name}_{suffix}.csv")


def included(value, selected):
    return selected is None or value in selected


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    tables = defaultdict(list)
    seen = set()
    if "votes" in args.analyses:
        import torch
        torch.set_num_threads(1)
    for path in sorted(args.input.rglob("split.json")):
        folder = path.parent
        split = json.loads(path.read_text(encoding="utf-8"))
        dataset, split_seed = split["dataset"], split["split_seed"]
        if not included(dataset, args.datasets) or not included(split_seed, args.splits):
            continue
        cells = []
        for file in sorted(folder.glob("seed_*/budget_*/condition.json")):
            seed = int(file.parent.parent.name.removeprefix("seed_"))
            budget = int(file.parent.name.removeprefix("budget_"))
            if included(seed, args.seeds) and included(budget, args.budgets):
                cells.append(file.parent)
        if not cells:
            continue
        train, test = load_partition(Path(split["data"]), split_seed)
        if train.id.tolist() != split["train_ids"] or test.id.tolist() != split["test_ids"]:
            raise ValueError(f"Data rows do not align with the selected split: {folder}")
        if dataset == "sms" and "labels" in args.analyses:
            messages = pd.read_csv(split["data"], usecols=["id", "text"], dtype=str).set_index("id")
            train["keyword_match"] = messages.loc[train.id, "text"].str.contains(
                r"\b(?:prize|claim)\b", case=False, regex=True).to_numpy()
        ablation_reps = (args.representations or split["representations"]) if "ablation" in args.analyses else []
        reps = list(ablation_reps)
        if set(args.analyses) & {"votes", "weights"} and "tfidf" not in reps:
            reps.append("tfidf")
        embeddings = Path(split["embeddings"]) if split.get("embeddings") else None
        features = make_features(train, test, reps, embeddings) if reps else {}
        original = read_labels(folder / "baseline.npz")
        model = fit_label_model(original["train_votes"]) if "votes" in args.analyses else None
        meta = dict(dataset=dataset, split_seed=split_seed, policy=split.get("policy", "random"))
        for cell in cells:
            key = (dataset, split_seed, meta["policy"], cell.parent.name, cell.name)
            if key in seen:
                raise ValueError(f"Duplicate condition {key}. Select one input study per run.")
            seen.add(key)
            analyze_cell(cell, meta, train, test, features, original, model, args.analyses, ablation_reps, tables)
    if not seen:
        raise ValueError("No completed conditions matched the input directory and filters.")
    write_tables(tables, args.output)
    if args.figures:
        from project.mechanism_figures import render
        render(args.output)
    print(f"Wrote mechanism results for {len(seen)} conditions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="A split directory or the root of one experiment.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analyses", nargs="+", choices=("ablation", "votes", "weights", "labels"),
                        required=True)
    parser.add_argument("--datasets", nargs="+", choices=("sms", "agnews", "imdb"))
    parser.add_argument("--splits", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument("--representations", nargs="+", choices=("tfidf", "minilm"),
                        help="Ablation features. Vote and weight experiments use TF-IDF.")
    parser.add_argument("--figures", action="store_true", help="Draw the matching figures from these conditions.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
