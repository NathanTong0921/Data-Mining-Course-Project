"""Compare two completed v2 random-budget grids without pooling datasets.

python -m project.compare_budget_v2 --sms-input SMS_RUN --agnews-input AG_RUN --output NEW_DIR
"""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from project import summarize_budget_v2 as single


DATASETS = ("sms", "agnews")
NAMES = {"sms": "SMS", "agnews": "AG News"}
COMPARISONS = ("Repair+Gold - Weak+Gold", "Repair+Gold - Direct")


def validate_pair(sms_path, agnews_path, budgets=single.DEFAULT_BUDGETS, seeds=single.DEFAULT_SEEDS):
    """Require matched experimental settings, while permitting different corpora."""
    runs = {dataset: single.validate_run(path, budgets, seeds)
            for dataset, path in zip(DATASETS, (sms_path, agnews_path))}
    for dataset, run in runs.items():
        single.require(run["dataset"] == dataset, f"Expected {dataset} input, found {run['dataset']}")
    sms, agnews = runs["sms"], runs["agnews"]
    single.require(sms["config"]["protocol"] == agnews["config"]["protocol"]
                   and sms["input_sha256"]["protocol_snapshot.json"]
                   == agnews["input_sha256"]["protocol_snapshot.json"],
                   "Cross-dataset protocol snapshots differ")
    single.require(sms["config"]["runtime_overrides"] == agnews["config"]["runtime_overrides"],
                   "Cross-dataset runtime settings differ")
    single.require(bool(sms["config"].get("source_sha256"))
                   and sms["config"]["source_sha256"] == agnews["config"].get("source_sha256"),
                   "Cross-dataset source hashes differ")
    return runs


def aggregate_pair(runs):
    """Concatenate separately computed statistics; every output retains dataset."""
    tables = {name: [] for name in ("method_summary", "paired_deltas", "paired_deltas_per_seed", "cell_diagnostics")}
    for dataset in DATASETS:
        for name, rows in single.aggregate(runs[dataset]).items():
            tables[name].extend(rows)
    return tables


def make_figures(output, tables, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Direct": "#0072B2", "Weak+Gold": "#E69F00", "Repair+Gold": "#009E73"}
    budgets, seeds = runs["sms"]["budgets"], runs["sms"]["seeds"]
    sd_note = (f"Mean +/- sample SD across {len(seeds)} query seeds (ddof=1); not a confidence interval."
               if len(seeds) > 1 else "One query seed per dataset; sample SD is undefined.")

    def decorate(fig, axes, ylabel, footer):
        for axis, dataset in zip(axes, DATASETS):
            axis.set(title=NAMES[dataset], xlabel="Unique training labels queried", xticks=budgets)
            axis.grid(axis="y", alpha=.23)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .115),
                   ncol=len(labels), frameon=False, fontsize=9)
        fig.text(.5, .035, sd_note + "\n" + footer, ha="center", fontsize=8)
        fig.subplots_adjust(left=.075, right=.985, bottom=.29, top=.82, wspace=.13)

    def errorbar(axis, rows, metric, *, color, marker, label):
        values = [row[metric] for row in rows]
        sd_key = "delta_sd" if metric == "delta_mean" else "macro_f1_sd"
        sds = [row[sd_key] for row in rows]
        axis.errorbar([row["budget"] for row in rows], values,
                      yerr=sds if all(sd is not None for sd in sds) else None,
                      color=color, marker=marker, linewidth=1.7, capsize=3, label=label)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    fig.suptitle("V2 classification by annotation budget", fontsize=13, y=.96)
    for axis, dataset in zip(axes, DATASETS):
        selected = [row for row in tables["method_summary"] if row["dataset"] == dataset]
        weak = next(row for row in selected if row["method"] == "Weak")
        axis.axhline(weak["macro_f1_mean"], color="#777777", linestyle="--", label="Weak (0 queries)")
        for method, marker in zip(single.METHODS, ("o", "s", "^")):
            rows = [row for row in selected if row["method"] == method]
            errorbar(axis, rows, "macro_f1_mean", color=colors[method], marker=marker, label=method)
    # Keep one scale and complete error bars in both panels.
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(min(0, low), max(1.02, high))
    decorate(fig, axes, "Held-out macro F1", "One fixed split per dataset; no pooling. Weak is one reference per dataset without SD.")
    fig.savefig(output / "compare_macro_f1.png", dpi=220)
    fig.savefig(output / "compare_macro_f1.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    fig.suptitle("Repair+Gold: paired differences within each dataset", fontsize=13, y=.96)
    for axis, dataset in zip(axes, DATASETS):
        axis.axhline(0, color="#777777", linewidth=1, linestyle="--")
        for comparison, color, marker in zip(COMPARISONS, ("#009E73", "#0072B2"), ("o", "s")):
            rows = [row for row in tables["paired_deltas"] if row["dataset"] == dataset
                    and row["metric"] == "macro_f1" and row["comparison"] == comparison]
            errorbar(axis, rows, "delta_mean", color=color, marker=marker, label=comparison)
    low, high = axes[0].get_ylim()
    bound = max(abs(low), abs(high), .01)
    axes[0].set_ylim(-bound, bound)
    decorate(fig, axes, "Paired macro F1 difference", "Pair by budget and seed within a dataset; partial and fallback repairs retained. Development evaluation.")
    fig.savefig(output / "compare_paired_macro_f1.png", dpi=220)
    fig.savefig(output / "compare_paired_macro_f1.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_summary(output, tables, runs):
    budgets, seeds = runs["sms"]["budgets"], runs["sms"]["seeds"]
    lines = ["# SMS 与 AG News：v2 随机查询预算对比", "",
             f"两组运行均完成预算 {budgets}、查询种子 {seeds} 的完整网格，协议快照、运行设置及实验源码哈希一致。"
             "每个数据集使用各自的固定训练/测试划分。以下逐数据集报告，没有跨数据集平均 F1 或合并种子。", "",
             "先看各数据集内部 Repair+Gold 相对 Weak+Gold 的同种子配对差，再比较这种变化是否随数据集而变。"
             "两个任务的原始 F1 高低不能直接解释为同一种方法在某个任务上更有效。", ""]
    for dataset in DATASETS:
        primary = [row for row in tables["paired_deltas"] if row["dataset"] == dataset
                   and row["comparison"] == COMPARISONS[0] and row["metric"] == "macro_f1"]
        signs = Counter("正" if row["delta_mean"] > single.TIE_TOLERANCE else
                        "负" if row["delta_mean"] < -single.TIE_TOLERANCE else "零" for row in primary)
        values = "；".join(f"预算 {row['budget']}：{single.fmt(row['delta_mean'], signed=True)}" for row in primary)
        lines.append(f"- {NAMES[dataset]}：主要比较的平均 macro-F1 配对差为 {values}。"
                     f"{signs['正']} 个预算为正、{signs['负']} 个为负、{signs['零']} 个为零；这只是当前网格的描述。")
    lines += ["", f"表中“均值 ± SD”使用 {len(seeds)} 个查询种子的样本标准差（ddof=1），不是置信区间。"
              "种子只改变训练标签查询顺序，并未生成新的独立测试集；各预算又共享嵌套前缀，不能把不同预算当作独立重复。"
              f"每个种子累计最多查询 {max(budgets)} 个标签，预算不相加。单种子 SD 显示为 —。", "",
              "Gold 是花费预算得到的正确训练标签，同一预算和种子的三种有查询方法共用它。"
              "Direct 只使用 Gold；Weak+Gold 同时使用原规则弱标签；Repair+Gold 使用修复后弱标签。"
              "C 是分类器的正则化参数，由当前 Gold 的 Direct-only 交叉验证选择并在这三种方法间共享。", "",
              "类别1召回率是该类真实测试样本中被正确识别的比例：SMS 的类别1是垃圾短信，AG News 的类别1是 Business。"
              "macro-F1 是各自两个类别 F1 的平均。Weak 是每个数据集各一次的零查询参考，SD 不适用。", "",
              "| 数据集 | 累计预算 | 方法 | macro-F1 均值 ± SD | 类别1召回率均值 ± SD |",
              "|---|---:|---|---:|---:|"]
    for row in tables["method_summary"]:
        lines.append(f"| {NAMES[row['dataset']]} | {row['budget']} | {row['method']} | "
                     f"{single.mean_sd(row['macro_f1_mean'], row['macro_f1_sd'])} | "
                     f"{single.mean_sd(row['recall_class_1_mean'], row['recall_class_1_sd'])} |")
    lines += ["", "配对差先在同一数据集、预算、种子内计算，再取均值与样本 SD。"
              "正值表示 Repair+Gold 该指标更高。胜/平/负按未四舍五入的配对差判定，平局容差 1e-12。", "",
              "| 数据集 | 预算 | 配对比较 | 指标 | 差值均值 ± SD | 胜/平/负 |",
              "|---|---:|---|---|---:|---:|"]
    for row in tables["paired_deltas"]:
        if row["metric"] in ("macro_f1", "recall_class_1"):
            metric = "macro-F1" if row["metric"] == "macro_f1" else "类别1召回率"
            lines.append(f"| {NAMES[row['dataset']]} | {row['budget']} | {row['comparison']} | {metric} | "
                         f"{single.mean_sd(row['delta_mean'], row['delta_sd'], signed=True)} | "
                         f"{row['wins']}/{row['ties']}/{row['losses']} |")
    lines += ["", "部分修复和回退全部保留，没有因状态或测试效果而排除组合。"]
    for dataset in DATASETS:
        counts = Counter(row["repair_status"] for row in runs[dataset]["diagnostics"])
        lines.append(f"- {NAMES[dataset]}：" + "；".join(f"{key}={value}" for key, value in sorted(counts.items()))
                     + f"；整次运行 {runs[dataset]['status']['elapsed_seconds']:.2f} 秒。")
    lines += ["", "结果依赖数据集、已有规则、所查询样本和固定划分，不能从这些并列观察判定差异的原因。"
              "此前已查看测试结果，本次属于开发评价，不是未接触测试集的独立确认，也不是完整论文数值复现。"
              "少量查询种子不能支持稳定优劣或统计显著性结论。", "",
              "[同尺度 macro-F1 曲线](compare_macro_f1.png) · [同尺度配对差曲线](compare_paired_macro_f1.png)；各有同名 PDF。",
              "[完整数据](summary.json) · [方法统计](method_summary.csv) · [配对差](paired_deltas.csv) · "
              "[逐种子配对差](paired_deltas_per_seed.csv) · [逐格诊断](cell_diagnostics.csv) · [来源清单](manifest.json)", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def compare(sms_path, agnews_path, output_path, budgets=single.DEFAULT_BUDGETS, seeds=single.DEFAULT_SEEDS):
    output = repo_path(output_path)
    if output.exists():
        raise FileExistsError(f"Use a new output directory; refusing overwrite: {output}")
    for path in (sms_path, agnews_path):
        single.require(not output.is_relative_to(repo_path(path)), "Output must be outside both immutable input runs")
    runs = validate_pair(sms_path, agnews_path, budgets, seeds)
    tables = aggregate_pair(runs)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    single.save_json(output / "summary.json", {
        "protocol_version": single.VERSION, "datasets": list(DATASETS),
        "budgets": runs["sms"]["budgets"], "seeds": runs["sms"]["seeds"],
        "aggregation_scope": "Separate dataset statistics; no pooled raw F1 or cross-dataset paired seeds",
        "sd_definition": "Sample SD (ddof=1) across query seeds conditional on each fixed split; not a confidence interval",
        "weak_reference": "One zero-query observation per dataset; no query-seed SD",
        "paired_tie_tolerance": single.TIE_TOLERANCE, **tables})
    make_figures(output, tables, runs)
    write_summary(output, tables, runs)
    single.save_json(output / "manifest.json", {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_roots": {dataset: repo_relative(run["root"]) for dataset, run in runs.items()},
        "protocol_version": single.VERSION, "expected_budgets": runs["sms"]["budgets"], "expected_seeds": runs["sms"]["seeds"],
        "input_sha256": {dataset: run["input_sha256"] for dataset, run in runs.items()},
        "recorded_experiment_source_sha256": {dataset: run["config"]["source_sha256"] for dataset, run in runs.items()},
        "report_source_sha256": {"project/compare_budget_v2.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                 "project/summarize_budget_v2.py": hashlib.sha256(Path(single.__file__).read_bytes()).hexdigest()},
        "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(output.iterdir()) if path.is_file()},
        "scope": "Two datasets kept separate; partial/fallback retained; fixed-split development evaluation; no refits"})
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sms-input", type=Path, required=True)
    parser.add_argument("--agnews-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-budgets", type=int, nargs="+", default=list(single.DEFAULT_BUDGETS))
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=list(single.DEFAULT_SEEDS))
    args = parser.parse_args(argv)
    compare(args.sms_input, args.agnews_input, args.output, args.expected_budgets, args.expected_seeds)
    print(f"Validated separate SMS/AG News grids; comparison saved to {repo_relative(args.output)}")


if __name__ == "__main__":
    main()
