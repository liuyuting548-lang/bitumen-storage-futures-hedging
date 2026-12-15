# -*- coding: utf-8 -*-
"""
第四步：敏感性分析——关键参数变化时，最优策略怎么变？
（基准参数已校准：保证金比例 15% 依据上期所公告，冬储成本 100 元/吨依据企业案例）

运行方法：在 IDLE 里打开本文件，按 Run → Run Module（需要和 model_core.py 放在同一个文件夹）
运行前需要先装画图工具（只需装一次），在终端输入：
    python3 -m pip install matplotlib

输出（都在“数据”文件夹里）：
  敏感性分析结果.xlsx               三个实验的全部数字
  Figure6_risk_aversion.png         实验1：风险厌恶程度 λ
  Figure3_margin_budget.png         实验2：保证金资金
  Figure5_demand_uncertainty.png    实验3：用量波动
  Figure4_margin_rate.png           实验4：保证金比例（交易所在剧烈波动时会提高保证金）
  step4_holding_cost_preliminary.png          实验5：冬储成本
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model_core as m

BASE = m.BASE
OUT = m.DATA
DF = m.load_data()
T_END = len(DF) - 1


def solve(p):
    """求解模型，返回最优冬储量、手数、平均成本、CVaR（期货按移仓滚动计算，见 model_core.py）"""
    sc = m.make_scenarios(DF, T_END, p)
    qv, nv = m.solve(sc, p)
    cost = m.cost_vector(qv, nv, sc, p)
    return dict(冬储量_吨=round(qv), 期货手数=nv, 期货套保比例=p["LOT"] * nv / p["D_BAR"],
                冬储加期货覆盖率=(qv + p["LOT"] * nv) / p["D_BAR"],
                平均成本_万元=cost.mean() / 1e4, CVaR_万元=m.cvar(cost, p["ALPHA"]) / 1e4)


def experiment(name, key, values, fixed=None):
    rows = []
    for v in values:
        p = dict(BASE, **(fixed or {}))
        p[key] = v
        r = solve(p)
        r = {key: v, **r}
        rows.append(r)
        print(f"  {key} = {v:<10} → 冬储 {r['冬储量_吨']:>5} 吨，期货 {r['期货手数']:>4} 手，"
              f"平均成本 {r['平均成本_万元']:.1f} 万，CVaR {r['CVaR_万元']:.1f} 万")
    return pd.DataFrame(rows)


# ============ 三个实验 ============
# 保证金放宽到 800 万，让模型能自由选择，以便观察 λ 和用量波动本身的影响
FREE = {"B_MARGIN": 8_000_000, "Q_MAX": 10000}

print("实验 1：风险厌恶程度 λ（保证金和仓库都放宽）")
e1 = experiment("λ", "LAMBDA", [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5], FREE)
print("\n实验 2：可用保证金资金（λ = 1，仓库 6000 吨）")
e2 = experiment("B", "B_MARGIN", [500_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000, 6_000_000, 8_000_000])
print("\n实验 3：用量波动程度（λ = 1，保证金和仓库都放宽）")
e3 = experiment("CV", "D_CV", [0.0, 0.1, 0.2, 0.3, 0.4], FREE)

# 加了覆盖上限后，资金 300 万时手数先被覆盖上限卡住（400 手）；
# 这里用 200 万资金，让保证金约束起作用，以便看清保证金比例的影响
print("\n实验 4：交易所保证金比例（λ = 1，资金 200 万，仓库 6000 吨）")
e4 = experiment("m", "M_RATE", [0.10, 0.12, 0.14, 0.16, 0.18, 0.20], {"B_MARGIN": 2_000_000})
print("\n实验 5：冬储成本（λ = 1，保证金和仓库都放宽）")
e5 = experiment("h", "H_COST", [60, 80, 100, 150, 200, 300], FREE)

with pd.ExcelWriter(os.path.join(OUT, "敏感性分析结果.xlsx")) as w:
    e1.to_excel(w, sheet_name="实验1_风险厌恶", index=False)
    e2.to_excel(w, sheet_name="实验2_保证金", index=False)
    e3.to_excel(w, sheet_name="实验3_用量波动", index=False)
    e4.to_excel(w, sheet_name="实验4_保证金比例", index=False)
    e5.to_excel(w, sheet_name="实验5_冬储成本", index=False)

# ============ 画图（英文标签，方便直接用于英文论文） ============
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def decisions_plot(ax, x, d, xlabel, categorical=False):
    labels = None
    if categorical:  # 横轴取值间隔不均匀时，按等间距排列并标出原值
        labels, x = [f"{v:g}" for v in x], list(range(len(x)))
    ax.plot(x, d["冬储量_吨"], color=BLUE, lw=2, marker="o", ms=6, label="Winter storage (tons)")
    ax.plot(x, d["期货手数"] * 10, color=ORANGE, lw=2, ls=(0, (4, 2)), marker="s", ms=6,
            label="Futures position (tons = lots × 10)")
    ax.set_xlabel(xlabel); ax.set_ylabel("Tons")
    ax.set_title("(a) Optimal decisions", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9)
    if labels:
        ax.set_xticks(x); ax.set_xticklabels(labels)
    style(ax)


# 图2：λ 的影响 + 均值–CVaR 有效前沿
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
decisions_plot(a1, e1["LAMBDA"], e1, "Risk aversion λ", categorical=True)
a2.plot(e1["CVaR_万元"], e1["平均成本_万元"], color=BLUE, lw=2, marker="o", ms=6)
# 结果相同的点合并成一个标签，避免文字重叠
for (cv, mc), g in e1.groupby([e1["CVaR_万元"].round(1), e1["平均成本_万元"].round(1)], sort=False):
    a2.annotate("λ=" + ", ".join(f"{v:g}" for v in g["LAMBDA"]), (cv, mc), textcoords="offset points",
                xytext=(6, 4), fontsize=8, color=MUTED)
a2.set_xlabel("CVaR of procurement cost (10k CNY)"); a2.set_ylabel("Expected cost (10k CNY)")
a2.set_title("(b) Mean–CVaR efficient frontier", loc="left", fontsize=11, color=INK)
style(a2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure6_risk_aversion.png"), dpi=300); plt.close(fig)

# 图3：保证金资金的影响
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
xb = e2["B_MARGIN"] / 1e6
decisions_plot(a1, xb, e2, "Margin budget (million CNY)")
a2.plot(xb, e2["CVaR_万元"], color=BLUE, lw=2, marker="o", ms=6)
a2.set_xlabel("Margin budget (million CNY)"); a2.set_ylabel("CVaR of procurement cost (10k CNY)")
a2.set_title("(b) Tail risk falls as margin funding rises", loc="left", fontsize=11, color=INK)
style(a2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure3_margin_budget.png"), dpi=300); plt.close(fig)

# 图4：用量波动的影响
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
decisions_plot(a1, e3["D_CV"], e3, "Demand uncertainty (coefficient of variation)")
a2.plot(e3["D_CV"], e3["CVaR_万元"], color=BLUE, lw=2, marker="o", ms=6)
a2.set_xlabel("Demand uncertainty (coefficient of variation)"); a2.set_ylabel("CVaR of procurement cost (10k CNY)")
a2.set_title("(b) Tail risk under demand uncertainty", loc="left", fontsize=11, color=INK)
style(a2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure5_demand_uncertainty.png"), dpi=300); plt.close(fig)

# 图5：保证金比例的影响
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
decisions_plot(a1, e4["M_RATE"] * 100, e4, "Exchange margin rate (%)")
a2.plot(e4["M_RATE"] * 100, e4["CVaR_万元"], color=BLUE, lw=2, marker="o", ms=6)
a2.set_xlabel("Exchange margin rate (%)"); a2.set_ylabel("CVaR of procurement cost (10k CNY)")
a2.set_title("(b) Higher margins erode hedging capacity", loc="left", fontsize=11, color=INK)
style(a2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure4_margin_rate.png"), dpi=300); plt.close(fig)

# 图6：冬储成本的影响（运营手段与金融手段的替代关系）
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
decisions_plot(a1, e5["H_COST"], e5, "Winter storage cost (CNY/ton)")
a2.plot(e5["H_COST"], e5["CVaR_万元"], color=BLUE, lw=2, marker="o", ms=6)
a2.set_xlabel("Winter storage cost (CNY/ton)"); a2.set_ylabel("CVaR of procurement cost (10k CNY)")
a2.set_title("(b) Tail risk rises with storage cost", loc="left", fontsize=11, color=INK)
style(a2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "step4_holding_cost_preliminary.png"), dpi=300); plt.close(fig)

print("\n全部完成！结果表和五张图（图2–图6）已保存到“数据”文件夹。")
