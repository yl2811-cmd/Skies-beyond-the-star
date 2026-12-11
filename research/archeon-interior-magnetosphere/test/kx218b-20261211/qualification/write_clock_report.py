"""Render release results using verified receipts after training and public-entry checks."""
import json
from pathlib import Path
import sys


def render(root):
    read=lambda name:json.loads((root/name).read_text())
    rep=read("deep-training.json");stage=read("stage.json")
    modes=rep["metrics"];files=["early.receipt.json","author-resonant.receipt.json","author-random.receipt.json"]
    local,source,external=[read(f) for f in files]
    lines=["# KX218B v0.2.0 · 第二次微调：长期近遇时钟","",
           "这版从 SPOCK 2.1.1 的 DeepRegressor 第一个 SWAG 成员的平均权重出发。共享编码器和原域回归层均参与微调。"
           "估计量是时间窗内首次进入一对天体出生 Hill 半径之和的概率。","",
           "扩域模式先观察 1 个内轨道周期，输出 4、16、64、256、1,024、4,096、16,384 个周期的累计风险。"
           "数据涵盖紧凑胚胎、巨–岩、巨–巨、小行星–行星，以及更远的第三颗巨行星。原域模式使用作者的短积分特征，"
           "在存活到约 10⁴ 个周期的条件下，输出至 10⁹ 个周期的风险。原域长时结论不能转用到未验证的巨大质量比组合。","",
           f"本机扩域库包含 {local['considered']:,} 个独立编号，{local['eligible']:,} 个满足输入历史条件。"
           f"训练、调参和留出分别为 {rep['local_splits']['train']:,}、{rep['local_splits']['validation']:,}、{rep['local_splits']['test']:,} 个。"
           "相同内盘配不同巨行星距离的配对系统保留在同一划分。各随访长度各自右删失；只有数值解同意的边界才产生标签。","",
           f"原域重放来自作者的 {source['source_rows']:,} 个共振系统，用 {rep['replay_splits']['train']:,} 个训练、"
           f"{rep['replay_splits']['validation']:,} 个调参。外部检验从另一份 {external['source_rows']:,} 个随机系统中预先抽出 "
           f"{rep['external']:,} 个，各含两个绑定在同一初态的微扰终点。两份原档均已按 Zenodo 公布的大小和校验和核验。"
           "作者为 Miles Cranmer 等，数据以 CC BY 4.0 发布。[论文](https://doi.org/10.1073/pnas.2026053118) · "
           "[原始数据](https://doi.org/10.5281/zenodo.5501473)","",
           "| 模式与截止时间 | 有标签 / 未分辨 | 观测发生率 | 微调预测均值 | 微调 Brier ↓ | 冻结 ↓ | 从头训练 ↓ |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for group,edges in (("all",["16","256","1024","16384"]),("published_external",["100000","10000000","1000000000"])):
        for e in edges:
            values=[modes[k]["scores"][group][e] for k in ("transfer","frozen","scratch")]
            v=values[0]
            lines.append(f"| {'扩域' if group=='all' else '原域外测'} {int(e):,} P | {v['known']} / {v['unknown']} | "
                         f"{v['observed']:.1%} | {v['predicted']:.1%} | "+" | ".join(f"{s['brier']:.4f}" for s in values)+" |")
    check=stage["dop_audit_16384"];other=stage["dop_audit_1024"]
    lines+=["","短随访的早期阳性不会混入仅有长随访系统才有资格参加的远期评分。原域计数为两条微扰轨迹的终点数。"
            "每一类架构的误差、不可判定样本对 Brier 的上下界、按共同初态聚类的配对差异区间均留在结果文件中。","",
            f"额外 DOP853 复核在 1,024P 已通过严格状态检查的样本上比较了 {other['comparisons']} 个边界，"
            f"分歧 {other['disagreements']} 个。对 16,384P 预选的 {check['births']} 个初态，"
            f"{check['strict_state_certified']} 个连同状态通过严格复核；全部可对照边界有 {check['raw_disagreements']}/"
            f"{check['raw_boundary_comparisons']} 个判定分歧。晚期混沌轨道不具备逐坐标确定性。","",
            f"训练设备 {rep['device']}，三组对照用时 {rep['seconds']:.1f} 秒，不含造数和下载。"
            f"从归档恢复并经 JSON 入口重放，概率数组最大差 {stage['restore_max_delta']:.2g}。"
            "目前适用于所列无阻尼三体分布；完整 Archeon 盘、剩余场、碎裂和端到端速度尚有各自的验证。","",
            "在 KX218B 目录，以下命令可用本地训练权重预测示例三体的近遇概率。","",
            "```bash",'runner="$HOME/Library/Application Support/SKBS/KX218B-spock-20261211/run.sh"',
            '"$runner" -B ml_fork/predict_deep_clock.py qualification/example-trio.json results/long-clock-v2/deep-clock.pt',
            "```","","[训练评估](results/long-clock-v2/deep-training.json) · [复核与权重清单](results/long-clock-v2/stage.json)"]
    (root.parents[1]/"LONG-CLOCK.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":render(Path(sys.argv[1]))
