"""Train the paired RuleCleaner and direct-supervision experiments from data."""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
from time import perf_counter
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from project.text import clean_text
from project.training import fit_classifier, fit_label_model, metrics, predict_votes, select_c


def load_partition(data_path, split_seed):
    frame = pd.read_csv(data_path, usecols=["id", "text", "label"], dtype={"id": str, "text": str})
    if frame.isna().any().any() or frame.id.duplicated().any():
        raise ValueError("Training data must contain unique IDs, texts and labels for every row")
    if not frame.label.isin([0, 1]).all():
        raise ValueError("Expected binary reference labels")
    frame["text"] = frame.text.map(clean_text)
    frame = frame.dropna(subset=["text"]).reset_index(drop=True)
    frame["cid"] = np.arange(len(frame))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=split_seed)
    train, test = next(splitter.split(frame.text, groups=frame.text))
    return frame.iloc[train].reset_index(drop=True), frame.iloc[test].reset_index(drop=True)


def make_features(train, test, representations, embeddings=None):
    features = {}
    if "tfidf" in representations:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, max_features=20000,
                                     min_df=1, sublinear_tf=True)
        features["tfidf"] = vectorizer.fit_transform(train.text), vectorizer.transform(test.text)
    if "minilm" in representations:
        if embeddings is None:
            raise ValueError("Pass the MiniLM feature directory with --embeddings")
        folder = Path(embeddings)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        ids, blocks = [], []
        corpus = pd.concat([train, test]).set_index("id")
        for partition in ("train", "test"):
            record = manifest["partitions"][partition]
            order = record["ids"]
            block = np.load(folder / f"{partition}.npy", allow_pickle=False)
            if block.shape != (len(order), 384) or not np.isfinite(block).all():
                raise ValueError("Expected one finite 384-dimensional MiniLM feature vector per ID")
            if "texts_sha256" in record:
                texts = corpus.loc[order, "text"].tolist()
                payload = json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode()
                if hashlib.sha256(payload).hexdigest() != record["texts_sha256"]:
                    raise ValueError("The embedded texts differ from the input corpus")
            ids.extend(order)
            blocks.append(block)
        index = pd.Index(ids)
        if not index.is_unique or set(index) != set(corpus.index):
            raise ValueError("The embedding IDs must match the cleaned dataset")
        matrix = np.concatenate(blocks)
        features["minilm"] = tuple(matrix[index.get_indexer(frame.id)] for frame in (train, test))
    return features


def write_json(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


@contextmanager
def measure(timings, stage, **condition):
    start = perf_counter()
    yield
    timings.append({**condition, "stage": stage, "seconds": perf_counter() - start})


def apply_supervision(rules, train, test, path, timings, **condition):
    from project.adapter import apply_rules

    with measure(timings, "apply_rules", **condition):
        train_votes, test_votes = apply_rules(rules, train), apply_rules(rules, test)
    with measure(timings, "aggregate_votes", **condition):
        model = fit_label_model(train_votes)
        weak, test_prediction = predict_votes(model, train_votes), predict_votes(model, test_votes)
    np.savez_compressed(path, train_votes=train_votes.astype(np.int8),
                        test_votes=test_votes.astype(np.int8), weak=weak.astype(np.int8),
                        test_prediction=test_prediction.astype(np.int8))
    return train_votes, weak, test_prediction


def run(args):
    data = args.data or Path("data") / f"{args.dataset}.csv"
    representations = list(dict.fromkeys(args.representations))
    train, test = load_partition(data, args.split_seed)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.budgets)) != len(args.budgets):
        raise ValueError("Each seed and budget should be specified once")
    budgets = sorted(args.budgets)
    if budgets[0] < 1 or budgets[-1] > len(train):
        raise ValueError("Budgets must be positive and fit in the training pool")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.output}")
    split = {"dataset": args.dataset, "data": Path(os.path.relpath(data)).as_posix(),
             "embeddings": Path(os.path.relpath(args.embeddings)).as_posix() if args.embeddings else None,
             "split_seed": args.split_seed, "policy": args.policy, "representations": representations,
             "seeds": args.seeds, "budgets": budgets,
             "train_ids": train.id.tolist(), "test_ids": test.id.tolist()}
    write_json(args.output / "split.json", split)
    if args.split_only:
        return
    import torch
    from project.adapter import build_rules
    from project.repair import repair_rules
    from project.selection import query_orders

    torch.set_num_threads(1)
    # TF-IDF supplies the shared paid-label CV even for a MiniLM-only run.
    timings = []
    with measure(timings, "prepare_text_features"):
        matrices = make_features(train, test, {*representations, "tfidf"}, args.embeddings)
    train_text = train[["id", "cid", "text"]]
    test_text = test[["id", "cid", "text"]]
    groups = np.array([hashlib.sha256(text.encode()).hexdigest() for text in train.text])
    original_votes, original_weak, original_test = apply_supervision(
        build_rules(args.dataset), train_text, test_text, args.output / "baseline.npz", timings,
        ruleset="original")
    results = []
    for seed in args.seeds:
        with measure(timings, "selection", seed=seed):
            orders = query_orders(args.policy, train, matrices["tfidf"][0], original_votes,
                                  original_weak, seed, budgets)
        for budget in budgets:
            folder = args.output / f"seed_{seed}" / f"budget_{budget}"
            folder.mkdir(parents=True)
            positions = np.asarray(orders[budget], dtype=int)
            if (len(positions) != budget or len(set(positions)) != budget or
                    np.any(positions < 0) or np.any(positions >= len(train))):
                raise ValueError("Sampler returned invalid training positions")
            queried = train.iloc[positions].reset_index(drop=True)
            queries = [{"id": row.id, "position": int(pos), "label": int(row.label)}
                       for pos, row in zip(positions, queried.itertuples(), strict=True)]
            gold = {entry["position"]: entry["label"] for entry in queries}
            cell = {"seed": seed, "budget": budget}
            with measure(timings, "paid_label_cv", **cell):
                c_value = select_c(matrices["tfidf"][0], groups, queries, seed)
            with measure(timings, "rule_repair", **cell):
                rules, repair = repair_rules(args.dataset, queried, seed=seed)
            with (folder / "effective_rules.pkl").open("wb") as stream:
                pickle.dump(rules, stream)
            _, repaired_weak, repaired_test = apply_supervision(
                rules, train_text, test_text, folder / "repair.npz", timings, ruleset="repaired", **cell)
            condition = {"seed": seed, "budget": budget, "queries": queries, "C": c_value,
                         "repair_status": repair["status"], "repair": repair}
            if args.policy.startswith("oracle_"):
                inspected = (len(train) if args.policy == "oracle_true_stratified" else
                             int(np.count_nonzero(original_weak != -1)))
                condition["privileged_training_labels_inspected"] = inspected
            write_json(folder / "condition.json", condition)
            predictions = {("snorkel", "original"): original_test, ("snorkel", "repaired"): repaired_test}
            for representation in representations:
                x_train, x_test = matrices[representation]
                for name, weak in (("Direct", None), ("Weak+Gold", original_weak), ("Repair+Gold", repaired_weak)):
                    with measure(timings, "fit_and_predict", representation=representation, method=name, **cell):
                        predictions[representation, name] = fit_classifier(x_train, x_test, weak, gold, c_value)
            table = {"id": test.id}
            for (representation, method), pred in predictions.items():
                table[f"{representation}_{method}"] = pred
                results.append(({"dataset": args.dataset, "split_seed": args.split_seed,
                                 "policy": args.policy, "seed": seed, "budget": budget,
                                 "representation": representation, "method": method}, pred))
            pd.DataFrame(table).to_csv(folder / "predictions.csv", index=False)
            print(f"{args.dataset} {args.policy} split={args.split_seed} seed={seed} "
                  f"budget={budget} repair={repair['status']}", flush=True)
    # Score held-out texts only after training all requested conditions.
    rows = [{**condition, **metrics(test.label, prediction)} for condition, prediction in results]
    pd.DataFrame(rows).to_csv(args.output / "scores.csv", index=False)
    pd.DataFrame(timings).to_csv(args.output / "timings.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sms", "agnews", "imdb"), required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split-seed", type=int, default=20261012)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--budgets", type=int, nargs="+", default=[20, 50, 100, 150])
    parser.add_argument("--policy", choices=("random", "predicted_stratified", "disagreement_diversity",
                        "direct_uncertainty", "oracle_true_stratified", "oracle_paper_feedback"), default="random")
    parser.add_argument("--representations", nargs="+", choices=("tfidf", "minilm"), default=["tfidf"])
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-only", action="store_true", help="Write the split for frozen MiniLM encoding")
    with threadpool_limits(limits=1):
        run(parser.parse_args())


if __name__ == "__main__":
    main()
