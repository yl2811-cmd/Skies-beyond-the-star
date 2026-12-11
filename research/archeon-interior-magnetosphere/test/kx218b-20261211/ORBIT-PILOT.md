# KX218B 第一阶段 · 质量比覆盖、参考轨道与首次微调

在本机 Apple Silicon 上，原版 SPOCK 已通过发布包的 19 项巨撞仿真器测试。用作者随包的 100 个共振系统重算稳定概率，ROC AUC 为 **0.96875**，作者测试阈值为 0.93。先前本机按 Lammers §3.2 生成的另一批 100 个十行星系统，其终态 |ΔLz/Lz|、|ΔE/E| 中位数分别为 **0.586% 和 1.204%**。后者是原版仿真器的总体守恒检查。原始权重、发布包测试数据的 SHA-256、逐系统输出和运行条件见 [原版复现记录](results/orbit-pilot-v1/upstream.json)。[失稳模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC8501828/) · [巨撞模型](https://arxiv.org/html/2408.08873v1)

**本次训练的量很具体。** 三颗天体从给定初态自然演化，先观测一个内轨道周期 P。已存活到 1P 时，估计在 4P、8P、16P 前首次进入两颗天体出生 Hill 半径之和的累计概率，以及给定近遇后哪一对最先进入。轨道标签来自双精度牛顿引力，材料、吸积、场阻尼、逃逸和碎屑输出均屏蔽。这里的巨–岩指质量组合，点质量轨道积分没有气包层。root 09 的真实出生轨迹保留作全系统盲测。

## 首批覆盖表

每行列出独立自然初态，包含该质量的系统之间可以重叠。每个系统最多跟踪 16P，达到第一对近遇时停止。无事件记录保留观测截止时间。状态误差取两套积分在同一时刻、同一恒星参考系中位置和速度各分量的最大差，位置单位 a₁，速度单位 √(GM★/a₁)。耗时是四个 CPU 工作进程并行时单例的墙钟中位数。

| 测试范围 | 可用 / 总数 | 可用系统中的首次近遇 | 最大状态差 | 单例耗时 |
|---|---:|---:|---:|---:|
| 原质量域 10⁻⁷–10⁻⁴ | 100 / 100 | 5 | 6.01×10⁻⁸ | 0.102 s |
| Atlas 的质量比 3.147×10⁻⁴ | 25 / 25 | 3 | 2.03×10⁻⁸ | 0.103 s |
| root 09 场晋级质量的 0.8 倍 | 25 / 25 | 3 | 2.03×10⁻⁸ | 0.103 s |
| 同一晋级质量的 1.2 倍 | 25 / 25 | 5 | 2.15×10⁻⁸ | 0.095 s |
| q = 10⁻²⁰ | 25 / 25 | 1 | 3.85×10⁻⁸ | 0.108 s |
| q = 10⁻² | 25 / 25 | 24 | 4.81×10⁻⁷ | 0.015 s |

Atlas 与 0.8 倍晋级线两行来自同一组系统。晋级线取 0.01 M⊕ 对 0.91 M☉ 的比值，约 3.30×10⁻⁸，本表验证阈值两侧的**单体轨道**。最轻端唯一一次近遇包含该小行星；把其引力质量置零、保留初始位置速度，25 个系统的最大状态变化为 3.98×10⁻¹³。最重端 24 次近遇中有 21 次涉及 q=10⁻² 的巨行星。有限质量/质量为零的误差逐例记录，在较大的小行星上可有明显差异。[逐轨迹初态与误差](results/orbit-pilot-v1/orbits.jsonl) · [可复算汇总](results/orbit-pilot-v1/coverage.json)

每个系统从相同笛卡尔状态分别启动 DOP853 和 REBOUND IAS15。前者对首次向内穿越求根，后者独立扫过每个接受步，再在前者给出的时刻重算状态并检查收紧 IAS15 容差的变化。近遇须同一对、时差落在两个 IAS15 接受步内，边界半径相对误差 ≤2×10⁻⁶；状态差 ≤2×10⁻⁶，IAS15 能量和角动量相对漂移 ≤2×10⁻⁸。400 个首批系统中 392 个通过，含 104 个近遇和 288 个到窗末仍无事件的系统。5 个初态已经在近遇区，另 3 个数值不一致。另做了 20 个局部双体受控入射，以解析双曲线检验实体表面接触与外部近心点，最大计时误差占入射飞行时间 5.84×10⁻¹⁴ 以内。受控入射不参与事件率估计。[积分器依据](https://arxiv.org/abs/1409.4779) · [受控几何结果](results/orbit-pilot-v1/passages.json)

## Mac 微调和独立留出结果

用新增的 2,000 个自然系统训练与评估。1,985 个通过数值检查，其中 1,892 个满足“已存活到 1P”的预测前提。按初态 ID 分成训练 1,329、验证 191、测试 372。同一系统的重复积分共用一个 ID。测试集含 83 次近遇。轨道半径比、偏心率等采样范围见 [初态生成器](qualification/orbit_pilot.py)。这些是紧凑的合成三体，root 09 中远巨行星对整盘的长期扰动仍需专门验证。

移植的是下载版 `CollisionMergerClassifier` 的输入层及三对分类权重。输入含第一轨的 16 次真实轨道快照、均值、样本标准差及当前相对几何；质量在取对数前保持双精度。离散时间风险输出为新增层。微调对照先冻结原层 8 轮，再解冻；按验证集的联合损失选轮次。原版 `DeepRegressor` 仍用自身 10⁴P 时序做上述原域复现，长期时钟权重尚待扩域训练。训练用 Apple GPU/MPS，重载权重后在 CPU 上可直接预测。

| 在同一留出集上的做法 | 16P Brier 分数 ↓ | 联合负对数似然 ↓ | 已发生近遇时的配对正确率 |
|---|---:|---:|---:|
| 仅用训练集发生率 | 0.1737 | — | — |
| 冻结 SPOCK 原层，训练新增层 | 0.1034 | 0.7475 | 65.1% |
| 微调 SPOCK 原层 | **0.1008** | **0.7296** | **65.1%** |
| 同结构从头训练 | 0.0929 | 0.7039 | 67.5% |

微调模型预测平均发生率 25.2%，实际为 22.3%。按架构分层、以系统为单位做 2,000 次配对重采样。微调减去冻结模型的 Brier 差，其 95% 区间为 [−0.0064, +0.0014]；微调减去从头训练为 [−0.0015, +0.0174]。这批样本还无法确立哪种初始化更好。原域组仅 4 次近遇、小行星组仅 3 次，分组概率校准仍有较大抽样误差。CPU 与 MPS 对同一权重的留出集最大 logit 差为 4.1×10⁻⁶ 以内。[训练评估](results/orbit-pilot-v1/hill-training.json) · [逐系统概率](results/orbit-pilot-v1/hill-holdout.json) · [实验权重和选中轮次的优化器状态](results/orbit-pilot-v1/hill.pt)

## 把随访延到 1,024P

另取 64 个独立初态，每类 16 个，不参与训练。沿用短窗的数值设置，只有 23 个通过同样的误差要求。对完全相同的初态，把 DOP853 相对容差由 2×10⁻¹¹ 收紧到 2×10⁻¹³，最大步长从 P/32 减至 P/64，IAS15 也改用更严的一对容差。验收阈值维持原值，有 **54 / 64** 个通过，两档均通过的轨道对事件种类和相遇双方判定一致。加严后，31 个系统出现近遇，其中 **16 个首次近遇在 16P 以后**；23 个直到 1,024P 仍无近遇。剩余 10 个中，1 个出生即在近遇区，9 个存在相位、边界或首次事件分歧。这说明训练窗结束后的样本应保持右删失。更长期应以独立微扰轨道的分布标注混沌分岔。当前权重仍只输出 16P 以内的风险。[同一起点的标准积分](results/orbit-pilot-v1/long-check.jsonl) · [加严积分](results/orbit-pilot-v1/long-tight.jsonl)

## 物理数据与后续五项

已取得 Emsenhuber、Asphaug、Cambioni、Gabriel、Schwartz、Melikyan 与 Denton 的 *A New Database of Giant Impacts over a Wide Range of Masses and with Material Strength: A First Analysis of Outcomes*，PSJ 5, 59 (2024)，原样保留出版社机器可读表 2，按 CC BY 4.0 署名。表有 1,250 个不同算例，目标体质量实际为 0.000101069–4.99131 M⊕。首遇与最终状态分别核算两大残体和碎屑，使用撞击体质量还原效率、用系统总质量检查闭合。在质量份额非负、闭合差 ≤10⁻⁵ 的基本筛选下，首遇有 1,210 行，最终状态有 1,213 行（另排除标为未演化到终点的案例）。该筛选只检查数表内部一致性，物理误差还需按材料、分辨率与实验分组评估。表 2 未用于这次轨道时钟训练。[出版社原文及许可](https://doi.org/10.3847/PSJ/ad2178) · [本地机器可读原表](results/orbit-pilot-v1/psjad2178t2_mrt.txt)

场吸积与动力学摩擦的参考数据仍需独立的带质量星子盘，碎片与潮汐需要材料分域验证，尘埃仍走原场方程并待逐项对照。此次计时只覆盖造数、训练和组件测试。root 09 完整演化的精度与端到端加速尚待测量。

## 本地运行

在本目录执行。示例含三颗天体的太阳质量、半长轴（AU）、偏心率与以弧度计的轨道角度；几何超出试验的采样范围时会返回状态。开始时已发生 Hill 近遇或第一轨内进入近遇区也会单独返回。

```bash
runner="$HOME/Library/Application Support/SKBS/KX218B-spock-20261211/run.sh"
result=results/orbit-pilot-v1
"$runner" -B ml_fork/predict_hill.py qualification/example-trio.json "$result/hill.pt"
"$runner" -B qualification/test_pilot.py
"$runner" -B ml_fork/checkpoint_archive.py "$result/hill.pt"
"$runner" -B qualification/coverage.py "$result"
```

复算首批和微调请指定新的本地输出目录。轨道 JSONL 保存初态、观测截止、参考状态、事件对、监督掩码及单例耗时。前两批旧版行的 `horizon_periods` 和 `precision` 缺省值分别为 16 和 standard。

```bash
out=$(mktemp -d)
"$runner" -B qualification/orbit_pilot.py "$out/orbits.jsonl" --workers 4
"$runner" -B qualification/orbit_pilot.py "$out/extension.jsonl" --start 100 --per-family 500 --workers 4
"$runner" -B qualification/orbit_pilot.py "$out/long-check.jsonl" --start 600 --per-family 16 --periods 1024
"$runner" -B qualification/orbit_pilot.py "$out/long-tight.jsonl" --start 600 --per-family 16 --periods 1024 --precision tight
"$runner" -B qualification/passages.py "$out/passages.json"
"$runner" -B ml_fork/hill_transfer.py "$out/extension.jsonl" "$out" --device mps
```
