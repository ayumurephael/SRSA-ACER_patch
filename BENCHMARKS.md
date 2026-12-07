# 真实数据评测

每次测评固定语料发行版、模型 checkpoint 和指标源码版本。按协议和 checkpoint 分开建输出目录。评测入口严格加载全量模型权重，随后移除训练专用重建模块，只计算干净输入的两个诊断输出。

## 逐点异常检测

```bash
python -m pip install -e '.[benchmarks,industrial]'
srsa-evaluate prepare --data benchmarks --assets tsad metrics
srsa-evaluate tsb --checkpoint /path/to/step-030000.pt --data benchmarks --output results/30k/tsb
srsa-evaluate timercd --checkpoint /path/to/step-030000.pt --data benchmarks --output results/30k/timercd
```

| 协议 | 单变量 | 多变量 | 评分范围 | 窗宽 / 步幅 |
|---|---:|---:|---|---|
| TSB-AD Eva | 350 | 180 | 官方 Eva 清单的完整序列，排除 Tuning | 2048 / 1024 |
| TimeRCD 表 1 | 700 | 68 | 16 个来源，保留行上按文件名指定的参考前缀切出的后缀 | 5000 / 2500 |

保留原始行号并对齐缺测处理。用指定参考前缀拟合各通道中心与尺度，在重叠窗口覆盖的时刻对有效 logit 取平均后计算 sigmoid。输出包括逐点分数、逐序列指标、每个指标的有效分母和分组汇总。TimeRCD 的 Affiliation-F、F1_T、Standard-F1 与 VUS-PR 调用固定版本的作者代码。默认使用其 fast 指标网格。TSB-AD 的指标直接使用官方实现。锁定的源码对象列在 `shifted_attention/evaluation/*_lock.json`。[TSB-AD](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5) · [TimeRCD](https://github.com/thu-sail-lab/Time-RCD/tree/768bb4e2b019280bd47eb116ef976ca1b8360b0f)

## 根因定位

```bash
srsa-evaluate prepare --data benchmarks --assets msds msds-services
srsa-evaluate rca --checkpoint /path/to/step-030000.pt --data benchmarks \
  --ledger benchmarks/rca/msds.json --output results/30k/msds
srsa-evaluate rca --checkpoint /path/to/step-030000.pt --data benchmarks \
  --ledger benchmarks/rca/msds-direct-service-logs.json --output results/30k/msds-services
```

每个事件在登记表冻结的候选通道内排名。默认使用给定事件区间，窗宽 512、步幅 128，候选得分取各子窗有效概率的最大值。多个直接目标可同时命中。结果包括逐事件证据、Hit@1、MRR、AP、Recall@k、AC@k 等指标。另传 `--threshold` 时按固定源校准阈值生成告警，报告告警匹配后的指标。MSDS 度量代理和直接注入服务使用各自的候选单位与真值。

SWaT 或 WADI.A2 需要本地授权数据与同发行版的目标事件表。用 `srsa-evaluate industrial --spec release-spec.json --data benchmarks` 导入；随后对输出的 ledger 运行相同的 `rca` 命令。spec 固定候选 ID 到源文件列的映射、攻击与正常记录位置、标签编码、时间字段、时区及事件 JSON。事件登记包含起止时间、直接目标、覆盖状态和上游证据。具体字段与校验见 [导入器](shifted_attention/evaluation/adapters.py) 和 [按事件评分](shifted_attention/evaluation/rca.py)。

本库的基准命令可复用已有的准备目录。项目平台上冻结的额外面板沿用平台原有评分脚本，通过 `Predictor.window`、`Predictor.root` 或模型的干净前向读取 SRSA 输出。训练权重及评测数据另行存放。
