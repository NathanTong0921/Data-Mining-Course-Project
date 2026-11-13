"""Verify a completed TF-IDF / MiniLM replay, then compare matched budgets."""
from __future__ import annotations
from project.portable_paths import repo_path, artifact_path

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from project.summarize_budget_v2 import (
    DEFAULT_BUDGETS as BUDGETS, DEFAULT_SEEDS as SEEDS, METHODS, require,
    save_json, validate_run as validate_baseline,
)
from project.summarize_repair_sensitivity import read_json, sha256, write_csv


DATASETS = ("sms", "agnews")
REPRESENTATIONS = ("tfidf", "minilm")
TOL = 1e-12
DIFFERENCES = ("repair_minus_original", "repair_minus_direct", "original_minus_direct",
               "direct_change", "repair_increment_change")


def index_grid(rows):
    expected = {(d, r, s, b, m) for d in DATASETS for r in REPRESENTATIONS
                for s in SEEDS for b in BUDGETS for m in METHODS}
    expected.update((d, r, None, 0, "Weak") for d in DATASETS for r in REPRESENTATIONS)
    indexed = {}
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "representation", "seed", "budget", "method"))
        require(key in expected and key not in indexed and type(row["budget"]) is int
                and (row["seed"] is None or type(row["seed"]) is int), f"Invalid cell {key}")
        require(row.get("additional_training_queries") == 0
                and row.get("n_gold") == row.get("query_count") == row["budget"], f"Budget mismatch {key}")
        indexed[key] = row
    require(set(indexed) == expected, "Incomplete representation grid")
    return indexed


def heldout_labels(path, ids):
    wanted = set(ids)
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sid = row["id"]
            if sid in wanted:
                require(sid not in labels and row["label"] in ("0", "1"), "Invalid test truth")
                labels[sid] = int(row["label"])
    require(set(labels) == wanted, "Some test IDs have no truth")
    return np.array([labels[sid] for sid in ids])


def predictions(path, ids):
    frame = pd.read_csv(path, dtype={"id": str})
    require(frame.columns.tolist() == ["id", "prediction"] and frame.id.tolist() == ids,
            f"Prediction schema or test row order mismatch in {path}")
    require(frame.prediction.isin([-1, 0, 1]).all(), f"Invalid predictions in {path}")
    return frame.prediction.to_numpy()


def scores(y, p):
    f1, recalls = [], []
    for label in (0, 1):
        true_count = int(np.sum(y == label))
        pred_count = int(np.sum(p == label))
        correct = int(np.sum((y == label) & (p == label)))
        recalls.append(correct / true_count if true_count else 0)
        f1.append(2 * correct / (true_count + pred_count) if true_count + pred_count else 0)
    return {"macro_f1": statistics.mean(f1), "accuracy": float(np.mean(y == p)),
            "recall_class_1": recalls[1], "recall_class_0": recalls[0]}


def validate_ledgers(root):
    for seed in SEEDS:
        seed_root = root / f"seed_{seed}"
        ledger = [json.loads(line) for line in (seed_root / "query_ledger.jsonl").read_text(
            encoding="utf-8").splitlines()]
        require(len(ledger) == max(BUDGETS) and len({e["id"] for e in ledger}) == len(ledger)
                and all(e["seed"] == seed and e["cumulative_unique_queries"] == i
                        for i, e in enumerate(ledger, start=1)), "Invalid ledger count")
        for budget in BUDGETS:
            paid = read_json(seed_root / f"budget_{budget}/paid_prefix.json")["entries"]
            require([(e["id"], e["label"]) for e in paid] ==
                    [(e["id"], e["label"]) for e in ledger[:budget]], "Ledger and paid prefix disagree")


def validate(root):
    status = read_json(root / "status.json")
    require(status["status"] == "completed" and status["result_rows"] == 148, "Incomplete run")
    config = read_json(root / "config.json")
    protocol = read_json(root / "protocol_snapshot.json")
    require(protocol == config["protocol"] and protocol["protocol_version"] == "2026-11-04-representation-v1",
            "Unexpected or inconsistent protocol")
    require(all(config.get(k) == 0 for k in ("new_label_queries", "rule_refits",
                                              "label_model_refits", "new_C_selections")), "Unexpected replay changes")
    boundary = read_json(root / "evaluation_boundary.json")
    require(boundary["fitted_method_count"] == 148 and boundary["all_requested_fits_completed"] is True
            and boundary["evaluated_after_all_fits"] is True
            and boundary["test_labels_used_for_selection_or_tuning"] is False, "Invalid evaluation boundary")
    indexed = index_grid(read_json(root / "results.json"))
    seen_paths = set()
    for dataset in DATASETS:
        source = repo_path(config["source_paths"][dataset])
        data = repo_path(config["data_paths"][dataset])
        base = validate_baseline(source)
        require(base["dataset"] == dataset, "Source dataset mismatch")
        require(sha256(data) == base["config"]["data_manifest"]["content"]["csv_sha256"],
                "Prepared data differ from v2")
        validate_ledgers(source)
        test_ids = read_json(source / "split.json")["test_ids"]
        truth = heldout_labels(data, test_ids)
        for (seed, budget, method), base_row in base["indexed"].items():
            folder = source if seed is None else source / f"seed_{seed}/budget_{budget}"
            file = f"{method.replace('+', '_')}_test_predictions.csv"
            original = predictions(folder / file, test_ids)
            paid = [] if seed is None else read_json(folder / "paid_prefix.json")["entries"]
            ids_json = json.dumps([e["id"] for e in paid], ensure_ascii=False, separators=(",", ":"))
            paid_hash = hashlib.sha256(ids_json.encode("utf-8")).hexdigest()
            for rep in REPRESENTATIONS:
                row = indexed[(dataset, rep, seed, budget, method)]
                require(row["paid_ids_sha256"] == paid_hash and row["source_selected_C"] == base_row["C"],
                        f"Paid IDs or selected C mismatch in {folder}")
                for field in ("C", "n_gold", "n_weak", "weight_gold", "weight_weak",
                              "source_class_counts_and_weights"):
                    require(row[field] == base_row[field], f"{rep} differs from v2 for {field}: {folder}/{method}")
                path = artifact_path(row["prediction_file"], root)
                expected = root / dataset / rep / folder.relative_to(source) / file
                require(path == expected and path.is_relative_to(root) and path not in seen_paths,
                        f"Ambiguous prediction path {path}")
                seen_paths.add(path)
                require(sha256(path) == row["prediction_sha256"], f"Prediction hash mismatch in {path}")
                current = predictions(path, test_ids)
                for name, value in scores(truth, current).items():
                    require(math.isclose(value, row[name], rel_tol=0, abs_tol=TOL),
                            f"Recomputed {name} mismatch in {path}")
                if rep == "tfidf":
                    require(np.array_equal(current, original), f"TF-IDF parity failed in {path}")
    return indexed


def paired_tables(indexed):
    paired, summaries = [], []
    for d in DATASETS:
        for b in BUDGETS:
            for rep in REPRESENTATIONS:
                local = []
                for s in SEEDS:
                    direct, original, repair = [indexed[(d, rep, s, b, m)] for m in METHODS]
                    old_direct, old_original, old_repair = [indexed[(d, "tfidf", s, b, m)] for m in METHODS]
                    delta = repair["macro_f1"] - original["macro_f1"]
                    row = dict(dataset=d, budget=b, seed=s, representation=rep, C=direct["C"],
                               direct=direct["macro_f1"], original=original["macro_f1"], repair=repair["macro_f1"],
                               repair_minus_original=delta, repair_minus_direct=repair["macro_f1"] - direct["macro_f1"],
                               original_minus_direct=original["macro_f1"] - direct["macro_f1"],
                               direct_change=direct["macro_f1"] - old_direct["macro_f1"],
                               repair_increment_change=delta - (old_repair["macro_f1"] - old_original["macro_f1"]),
                               direct_recall_class_1=direct["recall_class_1"],
                               original_recall_class_1=original["recall_class_1"],
                               repair_recall_class_1=repair["recall_class_1"])
                    local.append(row)
                paired.extend(local)
                summary = dict(dataset=d, budget=b, representation=rep, n_pairs=len(local))
                for key in ("direct", "original", "repair", *DIFFERENCES, "direct_recall_class_1",
                            "original_recall_class_1", "repair_recall_class_1"):
                    vals = [row[key] for row in local]
                    summary[key + "_mean"] = statistics.mean(vals)
                    summary[key + "_sd"] = statistics.stdev(vals)
                    if key in DIFFERENCES:
                        summary[key + "_positive"] = sum(x > TOL for x in vals)
                        summary[key + "_negative"] = sum(x < -TOL for x in vals)
                        summary[key + "_tied"] = sum(abs(x) <= TOL for x in vals)
                summaries.append(summary)
    return paired, summaries


def report(indexed, summaries):
    lines = ["# 换用预训练文本表示后，修复规则还值得吗？", "",
             "此前的分类器用词和词组的 TF-IDF 表示文本。这次让所有方法共用一个冻结的 MiniLM 英文句子编码器，"
             "再用同样的逻辑回归训练分类器。对每种方法，更换文本表示时保持人工标签、规则输出、样本权重和正则化参数 C 相同。", "",
             "**读表**　数值为 macro-F1，越大越好。Direct 只使用人工标签；原规则组（W）和修复组（R）"
             "都用同一批人工标签训练，另加入原规则或修复后规则产生的弱标签。R−W 衡量修复这一步的额外价值；"
             "R−Direct 衡量整个修复方案相对只用人工标签训练的差距。", ""]
    for d, title in zip(DATASETS, ("SMS 垃圾短信识别", "AG News 商业与科技新闻分类")):
        rows = [row for row in summaries if row["dataset"] == d]
        before, after = [r for r in rows if r["budget"] == 150]
        zero = [indexed[(d, rep, None, 0, "Weak")]["macro_f1"] for rep in REPRESENTATIONS]
        lines.extend([f"## {title}", "",
            f"150 个标签时，Direct 从 {before['direct_mean']:.4f} 变为 {after['direct_mean']:.4f}；"
            f"修复的平均额外价值从 {before['repair_minus_original_mean']:+.4f} 变为 {after['repair_minus_original_mean']:+.4f}。"
            f"零查询、只用原规则的参考分数分别为 {zero[0]:.4f} 和 {zero[1]:.4f}。", "",
            "| 人工标签数 | 表示 | Direct | 原规则＋人工 | 修复＋人工 | R−W 均值 ± SD | R−W 正/负/平 | R−Direct 均值 |",
            "|---:|---|---:|---:|---:|---:|:---:|---:|"])
        for row in rows:
            name = "TF-IDF" if row["representation"] == "tfidf" else "MiniLM"
            lines.append(f"| {row['budget']} | {name} | {row['direct_mean']:.4f} | {row['original_mean']:.4f} | "
                         f"{row['repair_mean']:.4f} | {row['repair_minus_original_mean']:+.4f} ± "
                         f"{row['repair_minus_original_sd']:.4f} | {row['repair_minus_original_positive']}/"
                         f"{row['repair_minus_original_negative']}/{row['repair_minus_original_tied']} | "
                         f"{row['repair_minus_direct_mean']:+.4f} |")
        if d == "sms":
            lines.extend(["", f"150 个标签时，Direct 找回真实垃圾短信的平均比例由 "
                          f"{before['direct_recall_class_1_mean']:.1%} 变为 {after['direct_recall_class_1_mean']:.1%}。"
                          f"在 MiniLM 下，原规则组为 {after['original_recall_class_1_mean']:.1%}，"
                          f"修复组为 {after['repair_recall_class_1_mean']:.1%}。"])
        lines.append("")
    lines.extend(["## 怎样使用这些结果", "",
        "每行均值来自相同数据划分上的三个查询种子。先对相同预算、相同种子做差，再计算均值与样本标准差（SD）。"
        "预算逐步包含先前查询，多个预算共用测试集。SD 描述随机抽到不同人工标签时的波动，不能当作泛化置信区间。", "",
        "两个表示共用原先在已查询标签上选出的 C，以便单独比较表示的改变。"
        "该实验没有搜索各方法的最优配置。MiniLM 利用了预训练知识，其预训练文本与测试语料是否重叠未知。"
        "留出集在此前开发中已经看过，适合检验结论在这些设置下是否稳定。"
        "[本轮 MiniLM 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/"
        "c9745ed1d9f207416be6d2e6f8de32d1f16199bf/README.md)", "",
        "全部 148 组预测均按 v2 测试 ID 重算指标，74 组 TF-IDF 预测逐行匹配 v2；"
        "24 组付费前缀、共同 C 及训练来源计数和权重已核对。本轮新增查询 0 次。", "",
        "各组合的人工标签数、C、方法得分、配对差及类别 1 的召回率见 [逐种子结果](paired_by_seed.csv)。"
        "所有差值的均值、样本标准差和正负次数见 [按预算汇总](summary_by_budget.csv)。", ""])
    return "\n".join(lines)


def summarize(source, destination):
    root, output = repo_path(source), repo_path(destination)
    require(not output.is_relative_to(root), "Report must be outside the immutable input run")
    if output.exists():
        raise FileExistsError(f"Choose a new report folder: {output}")
    indexed = validate(root)
    paired, summaries = paired_tables(indexed)
    output.mkdir(parents=True)
    write_csv(output / "paired_by_seed.csv", paired)
    write_csv(output / "summary_by_budget.csv", summaries)
    (output / "README.md").write_text(report(indexed, summaries), encoding="utf-8")
    save_json(output / "verification.json", dict(verified_models=len(indexed), baseline_prediction_parities=74,
        source_budget_cells=24, paired_blocks=len(paired), new_label_queries=0,
        input_results_sha256=sha256(root / "results.json"), input_config_sha256=sha256(root / "config.json")))
    print(f"Verified {len(indexed)} predictions and 74 v2 parities; report written to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.input, args.output)
