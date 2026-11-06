# 四方法预算实验结果

这是统一 v2 流程的开发实验。Weak 为零查询参考；其余三种方法在每个种子和预算下共享同一批已查询标签及同一个 C。

| 方法 | seed | 查询数 | C | macro-F1 | 垃圾短信召回率 | 准确率 | 修复状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| Weak | — | 0 | 1000.0 | 0.4616 | 0.0069 | 0.8383 | — |
| Direct | 1 | 50 | 100.0 | 0.4715 | 0.0069 | 0.8678 | — |
| Weak+Gold | 1 | 50 | 100.0 | 0.4678 | 0.0069 | 0.8567 | — |
| Repair+Gold | 1 | 50 | 100.0 | 0.6774 | 0.2569 | 0.9011 | partial_target_realization |

主要比较：Repair+Gold − Weak+Gold，观察修复规则是否在相同正确标签之外增加价值。
- seed 1，预算 50：macro-F1 差值 +0.2097。

## 规则修改案例

按运行顺序、原规则序号及已查询样本顺序确定，最多展示两个。案例说明规则输出的变化，不代表测试泛化收益；测试结果不参与案例选择。

### 案例 1：seed 1，预算 50，规则 0

样本 ID：`author_sms_8695`；正确标签：`0`；规则输出：`-1` → `0`。

标签含义：-1=弃权；SMS 的 0=普通短信、1=垃圾短信；AG News 的 0=Technology、1=Business。

样本文本（只来自已查询训练集）：

```text
small problem in auction: punj now asking tiwary
```

修复前该样本经过的条件：

- `keyword_predicate-word-(lor,going,da)`：不满足。
- 输出：`-1`。

修复后该样本经过的条件：

- `keyword_predicate-word-(lor,going,da)`：不满足。
- `keyword_predicate-word-(ur)`：不满足。
- `keyword_predicate-word-(important)`：不满足。
- `keyword_predicate-word-(use)`：不满足。
- `keyword_predicate-word-(anyway)`：不满足。
- `keyword_predicate-word-(home)`：不满足。
- `keyword_predicate-word-(university)`：不满足。
- `keyword_predicate-word-(yes)`：不满足。
- 输出：`0`。

[查看完整规则与案例](rule_cases.json)。

### 案例 2：seed 1，预算 50，规则 1

样本 ID：`author_sms_7222`；正确标签：`0`；规则输出：`-1` → `0`。

标签含义：-1=弃权；SMS 的 0=普通短信、1=垃圾短信；AG News 的 0=Technology、1=Business。

样本文本（只来自已查询训练集）：

```text
i.ll post her out l8r. in class
```

修复前该样本经过的条件：

- `keyword_predicate-word-(txt,www,free)`：不满足。
- 输出：`-1`。

修复后该样本经过的条件：

- `keyword_predicate-word-(txt,www,free)`：不满足。
- `keyword_predicate-word-(service)`：不满足。
- `keyword_predicate-word-(show)`：不满足。
- `keyword_predicate-word-(text)`：不满足。
- `keyword_predicate-word-(get)`：不满足。
- `keyword_predicate-word-(small)`：不满足。
- `keyword_predicate-word-(dear)`：不满足。
- `keyword_predicate-word-(told)`：不满足。
- 其余 2 个条件见完整案例文件。
- 输出：`0`。

[查看完整规则与案例](rule_cases.json)。

## 如何解释

单个预算和种子只用于接通并理解实验，不支持稳定优劣结论。应保留部分修复与回退运行，再按固定协议扩展预算和种子。

C 由当前已付费标签上的 Direct-only 分组交叉验证选出，并共享给三种有查询方法；不是逐方法最优调参。Weak 使用预先固定 C=1000。

此前 SMS／AG News 测试结果已被查看；本次属于开发评价，不是未接触测试数据的独立确认，也不是完整论文数值复现。
