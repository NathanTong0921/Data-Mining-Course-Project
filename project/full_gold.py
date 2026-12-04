"""Train separate gold-only or weak-only reference classifiers."""
import argparse
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from project.experiment import load_partition, make_features
from project.training import fit_classifier, fit_label_model, metrics, predict_votes


def run(args):
    data = args.data or Path("data") / f"{args.dataset}.csv"
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.output}")
    rows = []
    for split_seed in args.split_seeds:
        train, test = load_partition(data, split_seed)
        matrices = make_features(train, test, args.representations, args.embeddings)
        if args.reference == "full-gold":
            gold = dict(enumerate(train.label))
            weak = None
            c_values = (100, 1000, 10000)
        else:
            import torch
            from project.adapter import build_rules, apply_rules

            torch.set_num_threads(1)
            votes = apply_rules(build_rules(args.dataset), train[["id", "cid", "text"]])
            weak = predict_votes(fit_label_model(votes), votes)
            gold = {}
            c_values = (1000,)
        predictions = {}
        for rep, (x_train, x_test) in matrices.items():
            for c_value in c_values:
                predictions[rep, c_value] = fit_classifier(x_train, x_test, weak, gold, c_value)
        table = {"id": test.id}
        for (rep, c_value), prediction in predictions.items():
            table[f"{rep}_C{c_value}"] = prediction
            rows.append({"dataset": args.dataset, "split_seed": split_seed, "reference": args.reference,
                         "representation": rep, "C": c_value, "gold_count": len(gold),
                         "weak_count": int((weak != -1).sum()) if weak is not None else 0,
                         **metrics(test.label, prediction)})
        pd.DataFrame(table).to_csv(args.output / f"predictions_{split_seed}.csv", index=False)
    pd.DataFrame(rows).to_csv(args.output / "scores.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sms", "agnews", "imdb"), required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--reference", choices=("full-gold", "weak-only"), default="full-gold")
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[20261012, 20261104])
    parser.add_argument("--representations", choices=("tfidf", "minilm"), nargs="+", default=["tfidf"])
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.split_seeds)) != len(args.split_seeds):
        parser.error("Choose distinct split seeds.")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
