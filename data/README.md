# 数据来源与准备

此目录仅提交 SMS 和 AG News 的来源清单及历史数据哈希；文本数据、原始下载包和 NLTK 资源不进入 Git。

完成 [环境安装](../docs/SETUP.md) 后，在仓库根目录运行：

```bash
python -m project.prepare_data --dataset sms
python -m project.prepare_data --dataset agnews --skip-nltk
```

这里的 `python` 应来自已经安装项目依赖的 Python 3.12 虚拟环境。Windows 也可显式使用 `.venv\Scripts\python.exe`，Linux 使用 `.venv/bin/python`。

准备脚本会生成 `sms.csv`、`agnews.csv` 和 `nltk_data/`，并重新写入对应 manifest。若来源发生变化，保留 manifest 差异并核对，不要直接将新快照混入历史结果。

SMS 标签为 `0=ham, 1=spam`。AG News 使用 Sci/Tech 与 Business 二分类，分别映射为 `0` 和 `1`。当前数据来自公开替代来源，未确认与论文作者的 PostgreSQL 导出逐字一致。

本次提交的来源记录：

- [SMS manifest](sms_manifest.json)
- [AG News manifest](agnews_manifest.json)
