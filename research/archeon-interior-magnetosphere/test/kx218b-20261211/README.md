# KX218B：巨撞阶段 ML 仿真器的 fork（2026-12-11 起，试验）

作者 12-11：「可以试一次，然后对比之前几次A的模拟……或者说在它的基础上做些改进来适配archeon的情况。建立KX218B，看能否成功」；「218B算是对这个东西的一个fork改进，为了适配小说设定」。
记号：[R] 读到或量到的，[I] 推断或估计。

## 0. 是什么、不是什么

- KX218B = SPOCK 2.1.1 的 GiantImpactPhaseEmulator（Lammers et al. 2024，本地 PDF `literature-nbshortcut-20261113/lammers2024`）的 fork，目标是适配 Archeon 的设定。
- 和 bc2 里的 B 层（混合 N 的 LOD）是两回事。两者什么关系由作者定。这里不动 bc2、A 的冻结树、任何 KX218 安装。
- 这一轮只做第一步：原样的仿真器在 A 式设定（论文自己的设定）和 C 式设定（Archeon root 09）下能不能用、差在哪。还没有改仿真器。

## 1. 安装（只在独立 venv）

- venv：`~/Library/Application Support/SKBS/KX218B-spock-20261211/venv`（基于 psim-kx210 的 cpython 3.11.16，冻结的 KX218 venv 不碰）。spock 2.1.1、rebound 4.6.0、torch 2.15、xgboost 2.1.4、celmech 1.5.8；补装 ipython、pandas（spock 导入时要，pyproject 没写）。
- xgboost 在 Mac 上要 libomp：不装 brew，`run.sh` 把 `DYLD_LIBRARY_PATH` 指到 torch 自带的 `libomp.dylib`。所有运行都经 `run.sh`。
- **`count_sims.sh` 数不到这些进程**（路径里有空格 "Application Support"，解析失败）。数法：`ps -Ao command | grep "[n]body_ref.py\|[e]mu_run.py"`，caffeinate 包装行也会匹配，要减半。

## 2. 和“之前几次 A 的模拟”怎么比

- A 的判定运行（A1–A8、P1–P4，`paper11/A-CLOSE-20261210.md`）都是 ≤ 0.1 Myr 的星子增长窗口；仿真器只管之后的巨撞阶段。两者在时间上没有重叠，不能逐条对。
- 所以按 A 的原则（论文在它自己的设定下，对不上就是代码错）另选巨撞阶段的论文锚：**Kokubo & Genda 2010**（本地 PDF `literature-stages-20261111/M/kokubo2010-spin-giant-impact`），1 M☉、无巨行星、16 个原行星、50 条 N 体、表 1 完全合并一行。
- 起点构造 `scripts/kx218b_ic.py` 先对论文核过 [R]：KG10 §2.1 的标准盘给出 16 个原行星、2.29 M⊕、j/M 0.949 j⊕（论文 16、约 2.3、0.95）。相邻间距按外侧原行星的 Hill 半径（a' = a + 10 r_H(a')）；按内侧或平均会得到 18 / 17 个。

## 3. 测试

| 编号 | 起点 | 仿真器 | 参照 |
|---|---|---|---|
| T0 | Lammers §3.2 自己的测试起点（10 颗、1 M☉），100 个 | 原样 | 论文报的 Lz、E 误差中位 0.8 %、1.8 %，每个约 2 秒 |
| T1（A 式） | KG10 标准盘，50 个 | 原样，tmax 3×10⁸ 年 | KG10 表 1 完全合并行 |
| T2（C 式） | KG10 的造法套到 root 09（0.91 M☉，岩质 2.615 M⊕ 在 0.771–3.068 AU，斜率 −1.5，head-09 的 Atlas 0.3 MJ @3.733 AU、冰巨星 0.0535 MJ @9.080 AU，e 0.03）：21 个原行星 0.071–0.190 M⊕，共 2.48 M⊕ | v0：巨行星当行星；v1：去掉巨行星（只作夹逼） | 自己的 N 体（下行），同一起点 |

N 体参照 `scripts/nbody_ref.py`：REBOUND TRACE（head-09 的 r_crit_hill 3、PARTIAL_BS），一碰就合并（动量守恒），抛出半径 150 AU（head-09），dt 10 d（内边周期的 1/26）；另一条 dt 4 d 作步长对照。8 条带巨行星、4 条不带，每条 2 小时上限，能续跑（`RESUME=1`）。

两边都没有星子场：root 09 出生时 54 % 的岩质（1.46 M⊕）在场里，这里按 KG10 的造法全部放进原行星。这是 A 式比较的前提，不是 Archeon 的真实初态。

## 4. 结果

（运行中，见下次更新。）

早期单例 [R]：
- KG10 一个起点：仿真器停在 6 个体、最大 0.52 M⊕；KG10 N 体平均 3.1 个、最大 1.26 M⊕。
- root 09 v0 一个起点：第一步就把 Atlas 从 3.73 AU 挪到 16.9 AU，Lz 误差 111 %、E 74 %。巨行星超出训练域（m/M⋆ 训练范围 10⁻⁷–10⁻⁴，Atlas 3.1×10⁻⁴）。

## 5. 0.01 M⊕ 以下怎么办（作者 12-11 的问题，设计草案，未实现）

六项需求的扩域顺序、训练数据来源、Mac 微调与验收见 [SPOCK 扩域与微调计划书](SPOCK-TRAINING-PLAN.md)。

## 第一阶段实现与回滚

独立三体积分、Mac 微调权重、未见初态的结果与运行入口见 [第一阶段结果](ORBIT-PILOT.md)。本页开头的原版试验保留作历史记录。

按作者约定，每次得到阶段性成果后由一个 Sol agent 将源码、复现摘要及对应模型权重上传到 Skies Beyond the Star 的 GitHub 备份分支，发布递增的版本标签，重新下载核对 SHA-256。v0.0.0 保存实际使用的 SPOCK 2.1.1 原版及其作者署名与许可，v0.1.0 保存第一次微调。原始训练数据按来源在本地管理。每版权重也按内容散列在本地独立归档，[阶段清单](results/orbit-pilot-v1/stage.json) 指向可恢复的权重版本。[GitHub 版本索引](https://github.com/yl2811-cmd/Skies-beyond-the-star/blob/backup/kx218b/research/archeon-interior-magnetosphere/test/kx218b-20261211/versions/README.md)

第二次微调的扩域时钟、作者数据重放、独立外测与恢复入口见 [v0.2.0 长期近遇时钟](LONG-CLOCK.md)。

第三版保留第二版时钟，增加用 SPH 原始表训练的 [岩质碰撞材料模型](CONTACT-MATERIAL.md)，含按阈值分配质量的统一入口。

第四版增加[基于来向轨道抽样的巨–岩近遇与潮汐规则](RELATIVE-FLYBY.md)。
