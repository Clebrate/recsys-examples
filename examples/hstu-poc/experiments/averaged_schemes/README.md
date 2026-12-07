# A/B/C 跨批次汇总

本目录按用户指定口径，对同模型、批量、历史长度和候选数的同类方案，平均各批次已经报告的延迟。不新增硬件测量，不重新混合单请求样本，不把缺测补零。

- [中文结果、17 种主方案和全部 132 个平均点](RESULTS.md)
- [每种方案的数据路径、等待方式和资源](SCHEMES.md)
- [平均结果 CSV](averaged_latencies.csv)，包含未舍入均值、来源批次、各批输入值和两种加速比
- [本次全部输入 CSV](source_latencies.csv)，160 条阶段聚合记录
- [主图 PNG](scheme_latency_speedup.png) / [SVG](scheme_latency_speedup.svg)
- [形状趋势 PNG](shape_trends.png) / [SVG](shape_trends.svg)

## 输入与归并

A 为 2026-12-03 最初单网卡复现；B 为同日双网卡实验；C 为 2026-12-07 网络对照。每批已有延迟是三轮请求均值的中位数，分块大小补充实验只有一轮。按出现批次等权平均；分块大小不同的补充点分别保留。

| 批次 | 原始数据 | 阶段聚合行数 |
|---|---|---:|
| A | [latency.csv](../initial_reproduction/latency.csv) | 56 |
| B | [multinic_final.jsonl](../rdma_extensions/data/run1/multinic_final.jsonl) | 24 |
| C | [transport.jsonl](../transport_study/run1/transport.jsonl) | 80 |

只有四类跨批次归并：重算、显存已就绪、单网卡显存直达逐层等待、CPU 逐块提交加直接显存进度通知。逐层类属于相同高层数据路径和等待粒度，具体提交、事件实现有差别。全量、逐层、融合等待、逐块保持独立；进度通知转发和跨 GPU 的 KV 数据中转保持独立。

这些是跨批次描述性汇总，不是新的同机配对测量。邻 GPU 中转使用额外网卡、CPU 工作线程及邻 GPU 显存、拷贝和 NVLink 资源。重算是同形状计算耗时参考，合成输入与缓存路径不同；显存已就绪参考不含远端取数。

## 重新生成

Python 3.9 或更高版本；生成图片需要 Matplotlib。建议安装 Noto Sans CJK 字体以显示中文；没有该字体时可通过 Matplotlib 配置使用其它中文字体。

```bash
python -m venv /tmp/hstu-average-report-venv
/tmp/hstu-average-report-venv/bin/pip install matplotlib
/tmp/hstu-average-report-venv/bin/python examples/hstu-poc/experiments/averaged_schemes/build_report.py
```

也可通过 `--input` 和 `--output` 指定输入 CSV 和产物目录。脚本验证 160 条输入、132 条均值、主配置 17 种方案，以及每条输入恰好归并一次。`aggregation.json` 记录输入 SHA256 和统计口径。图片是静态科研图，PNG 可直接查看，SVG 可导出编辑。
