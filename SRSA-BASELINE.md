# SRSA · Soft-Routed Spatiotemporal Attention

SRSA 对多变量观测窗口同时输出逐点异常分数和逐通道根因排名。每个通道先在自己的时间轴上建立表征，再按窗口内容构造两个带权邻居组合。每个查询块在「组合 × 源块时间」上读取证据。模型是离线、双向的，允许同时预测多个根因。仓库包含训练、断点恢复、合成验证、真实基准推理和有数值参照的单元测试。

本轮正式训练使用 **SRSA-256**（每流 256 维）。四卡与六卡共用的训练参数保存在 [正式训练配方](presets/srsa256/recipe.json)，启动、查看计划及断点恢复见[训练与恢复](#训练与恢复)。通用构造器 `SRSA()` 和未指定 `--stream-width` 的训练命令默认每流 512 维。

## 模型

| 配置 | 正式训练模型 F · SRSA-256 |
|---|---|
| 分块和编码 | 非重叠的 8 行，尾部补齐。输入包含标准化值、实测位、真实行位与物理时钟位置编码 |
| 主干 | 8 个独立双流块，时间流及关系流各 256 维。时间、关系与读出均为 8 头 |
| 软路由 | 每头 2 槽，路由投影为 32 维。在异通道共同可见的块上计算可学习逆温度的 log-mean-exp；在每个源时刻对可见邻居重新归一化 |
| 跨时间读取 | 对所有槽与可见源块联合归一化。有符号的相对位置偏置在 ±8 块处截断；读取范围覆盖整窗。每头逐坐标门在输出投影前作用 |
| 根因输出 | 每通道用 4 个共享种子沿时间做 PMA，再压缩、跨通道自注意力，生成独立 logit |
| 异常输出 | 展开至逐点 512 维，2 个种子沿实测通道做 PMA，再压缩并映射成逐点 logit |
| 参数 | 训练模型 29,509,059。移除训练专用重建头及 mask 向量后 28,982,978 |

计算细节可在 [模型与读出](shifted_attention/model.py)、[分块路由与反向](shifted_attention/srsa.py) 和 [直接计算的数值参照](tests/test_srsa_operator.py) 中定位。关系值可携带上一层的关系状态，路由及时间匹配只从时间流产生。单通道输入的关系流严格为零。

## 安装与模型接口

在 Python 3.10+ 环境安装与设备匹配的 PyTorch，再运行以下命令。分布式训练使用 Linux、CUDA 和 NCCL。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

```python
import torch
from shifted_attention import ModelConfig, SRSA

net = SRSA(ModelConfig.for_system("F", stream_width=256)).eval()
x = torch.randn(1, 97, 4)                     # 已按参考段归一化；轴为 B,T,N
observed = torch.isfinite(x)
time = torch.arange(97, dtype=torch.float64)[None, :]
channel_valid = torch.ones(1, 4, dtype=torch.bool)
with torch.inference_mode():
    out = net(x, observed, time, channel_valid)
    point_score = torch.where(out["anomaly_valid"], out["anomaly_logits"].sigmoid(), 0)
    root_score = torch.where(out["root_valid"], out["root_logits"].sigmoid(), 0)
```

变长批次可传入形状为 `[B,T]` 的 `row_valid` 标记填充。测评时按候选集与根因真值的可用性筛选排名。模型的输入只含观测和有效性信息。

## 训练与恢复

正式语料使用 Data-Generator 的 `replacement-2016k-v2`。七种通道宽度各有 288,000 个训练窗，共 2,016,000 窗。须待根目录 `COMPLETE.json` 生成后启动，训练器核对生成来源、训练清单和冻结的验证、测试及校准版本。通过 `SRSA_INDEX_CACHE` 可将可重建的索引写入独立目录。历史 `round1-1680k-v1` 仍按原采样与调度复现。新版训练使用独立的空输出目录。[发行生成器](https://github.com/ayumurephael/Data-Generator)

```bash
python presets/srsa256/run.py --print-plan
export CORPUS=/data1/zhangchen/2026-12-04/release-2016k-data-generator
export SRSA_INDEX_CACHE=/data1/zhangchen/2026-12-04/reader-cache
export OUTPUT=/path/to/srsa256/checkpoints/seed-17
python presets/srsa256/run.py
# 训练中断后，从同一 OUTPUT 的最新完整检查点恢复
python presets/srsa256/run.py --resume
```

201.6 万窗发行版的六卡加速配置使用 `--execution-profile wide-tiles-v1`。在独立的新输出目录中启动时执行：

```bash
python presets/srsa256/run.py --nproc-per-node 6 --execution-profile wide-tiles-v1
```

查看配置可追加 `--print-plan`，接续已有完整快照时追加 `--resume`。该配置将接收通道、源位置、查询时间和解码 patch 的分块大小依次设为 64、512、256、64。它使用正式配方的 BF16/FP32 运算、编码与解码激活重计算、全局分母和原始采样顺序。浮点加法的顺序会随分块改变。`run.json` 的 `plan.execution_model_config` 和快照的 `execution_model_config` 记录实际分块。`contract.model_config` 记录用于严格校验的基础配方。部署时核对每个逻辑 rank 可能分配到的最大训练形状，以及验证批量 2 的峰值显存。

默认六卡，每卡累积 4 个单窗微批。四卡时，设置四个可见设备并运行 `python presets/srsa256/run.py --nproc-per-node 4`，每卡累积 6 个单窗微批。查看计划和断点恢复时传入相同的卡数。两种配方每次更新均使用 24 窗。30,000 次更新计划使用 720,000 个窗口。干净视图计算根因 BCE 和逐点异常 BCE；共享参数的另一视图在每个通道独立以 0.15 的概率遮整块，必要时均匀恢复一块，仅在被遮且原来实测的标量上计算 MSE。每项按此次全局更新的有效元素数分别归一化，三个系数均为 1。空分母的项贡献零。两个视图共享相同的原始窗口。

正式配方使用 seed 17，验证批量为 2，每个 rank 使用 1 个数据加载 worker。AdamW 的峰值学习率为 `3e-4`，3,000 步线性预热后余弦退火至 `3e-5`，betas 为 (0.9, 0.95)，权重衰减 0.05，梯度全局范数裁剪为 1。每 1,000 步保存可恢复快照，在第 8,000、16,000、24,000、30,000 步用完整的 168,000 窗选择集更新最佳模型。随后使用 168,000 窗独立校准集及 336,000 窗合成测试集。程序核对配置、语料、日程和分布式设置。`run.json`、`parameter-ledger.json`、`performance.json` 和 `complete.json` 分别记录计划、参数、资源与最终结果。

`--system` 可选择 F（完整 SRSA）、B（同宽错位对照）、A（关闭重建）、H192/H512（错位历史对照）以及 Kmerge（合并两槽轨迹）。精确分块可由 `--channel-chunk`、`--source-chunk`、`--time-chunk` 和 `--patch-chunk` 调整。数据集成测试使用 `SSTER_INTEGRATION_DATA` 指向生成器的测试规模发行版。采用已发布 TimeRCD 权重的可选测试读取 `AUTHOR_BASELINE_ASSETS`。

### 256 维双流与限时训练

`--system F --stream-width 256` 使用八个独立编码层。两条流各宽 256，时间和关系注意力均为八头（每头 32 维），每头两个 32 维软路由槽。联合表征宽 512，读出为八头（每头 64 维）。G1 门、两个诊断头和遮蔽重建均参与训练，共 29,509,059 个参数。省略宽度开关时，完整模型默认每流 512 维，训练参数共 117,868,227 个。评测与恢复按 checkpoint 保存的配置构建模型。

正式启动器从配方逐项传入参数，对新发行版启用八层编码器和逐点解码器的激活重计算，按长窗训练配置分块，开启 rank 均衡和遮蔽重建。训练在装有 `flock` 的 Linux 单节点使用四张或六张可见 GPU。只查看计划可在 CPU 环境运行。

通用 CLI 的 `--recovery-interval` 默认 0。启用后，额外间隔保存含优化器、逐 rank RNG 和消费游标的 `step-XXXXXX.pt` 并更新 `latest.pt`。这些快照的 `checkpoint_kind=recovery`，只在 `--interval` 的选模步或最终步计算选择统计并有资格更新 `best.pt`。使用通用 CLI 的 `--defer-final-evaluation` 时，`training-complete.json` 记录训练已达计划步数，`complete.json` 在完整独立校准和测试结束后生成。

`--selection-windows` 默认使用整个既有选择半区。设置窗口数时，程序在同一半区按通道数、直接故障数、故障模式和机制族分层，按各层占比分配最大余数配额。每层按版本化窗口 ID 哈希挑选，再按 ID 排序，成员与训练种子无关。`selection-subset.json` 保存窗口清单、各层配额与 SHA-256；恢复时核对同一子集。选择子集的分数应单列报告，校准和测试仍分别覆盖原完整独立分区。

默认启用编码器与点解码器的激活重计算。实测显存允许时，可在首次启动的参数数组中加入 `--no-checkpoint-blocks` 或 `--no-checkpoint-decoder`；恢复使用同一配置。每次启动后的前五步以及之后的每 50 步记录 UTC 时间戳、当前更新耗时及跨恢复累计训练秒数。累计训练时间排除选择、校准与测试阶段。

新版训练在预算内按原配方／持续扩展和健康／故障分配窗口，再按通道数、故障数和模式、指定模板与强度、主故障持续区间和物理窗宽细分。各层按库存比例分配整数名额，每轮无放回。相邻的同类入选样本分散至训练进度的四个部分，各部分内部打散。30,000 步、全局批量 24 共用 720,000 个窗口；原配方健康／故障分别为 120,000／480,000，持续扩展健康／故障分别为 24,000／96,000。窗口配额和有效监督点数可通过 `python -m shifted_attention.consumption --dataset "$CORPUS" --seed 17 --budget 720000 --output sampling.json` 核查。

新版 `--balance-ranks` 使用清单中的实际保留行数 T、通道数和当前模型配置估算双视图计算量。稀疏采样后 T 可以小于物理窗宽 w，完整的 4,096／8,192 行会进入模型。每个全局批次选定后，程序仅调整 24 窗在各卡内的位置，每卡窗数为 24 除以卡数。较大 microbatch 会计入两个轴上的补齐开销。检查点保存规范抽取顺序及实际物理卡位，恢复时校验数据清单、采样和调度版本。

## 测评

`srsa-evaluate` 严格加载 checkpoint，在干净输入上运行两个诊断头。TSB-AD 面板、TimeRCD 论文协议及按事件根因排名的命令和数据要求见 [评测说明](BENCHMARKS.md)。
