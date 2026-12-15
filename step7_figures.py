# -*- coding: utf-8 -*-
"""
第七步：重画 Figure 6 和 Figure 7（加入新基准）

Figure 6（替换 step4 生成的旧版）：仓储成本变化时，模型与“冬储 + 最小方差套保”简单规则的对比
  左图：模型的冬储量和期货吨数随仓储成本的变化；虚线 = 简单规则的做法（不随成本变化）
  右图：如果坚持用简单规则，比模型多付出的平均成本和 CVaR（元/吨）
  使用正文的基准约束（仓容 6000 吨、保证金 300 万元），决策日 = 最后一个交易日

Figure 7（替换 step5 生成的旧版）：11 个冬季决策的样本外超支，五种策略
  数据来自 step6 的输出“基准_显著性_稳健性结果.xlsx”，所以要先运行 step6

运行方法：IDLE 打开本文件 → Run → Run Module（约 30 秒）
输出（“数据”文件夹）：Figure2_holding_cost.png、Figure7_out_of_sample.png、Figure2_数据.xlsx
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import model_core as m
from step6_benchmarks_tests_robustness import policies

# 颜色：每种策略固定一个颜色，所有图保持一致（已通过色盲区分度检验）
C_MODEL, C_MV, C_STORE, C_RULE, C_NOHEDGE = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ================= Figure 6 =================
df = m.load_data()
t = len(df) - 1
rows = []
for h in range(60, 401, 10):
    p = dict(m.BASE, H_COST=h)
    sc = m.make_scenarios(df, t, p)
    pol, _ = policies(sc, p)
    r = dict(仓储成本=h)
    for k in ["model", "storage_mv"]:
        q, n = pol[k]
        c = m.cost_vector(q, n, sc, p)
        r[f"{k}_冬储"] = q
        r[f"{k}_期货吨"] = n * p["LOT"]
        r[f"{k}_平均成本"] = c.mean() / p["D_BAR"]          # 元/吨
        r[f"{k}_CVaR"] = m.cvar(c, p["ALPHA"]) / p["D_BAR"]
    rows.append(r)
    print(f"  仓储成本 {h} 元/吨：模型 冬储 {r['model_冬储']:.0f} 吨 + 期货 {r['model_期货吨']:.0f} 吨")
f6 = pd.DataFrame(rows)
f6["规则多付_平均成本"] = f6["storage_mv_平均成本"] - f6["model_平均成本"]
f6["规则多付_CVaR"] = f6["storage_mv_CVaR"] - f6["model_CVaR"]
f6["规则多付_目标函数"] = f6["规则多付_平均成本"] + m.BASE["LAMBDA"] * f6["规则多付_CVaR"]
f6.to_excel(os.path.join(m.DATA, "Figure2_数据.xlsx"), index=False)
switch = f6.loc[f6["model_冬储"] < 5990, "仓储成本"].min()   # 模型开始减少冬储的成本
print(f"  模型从仓储成本 {switch} 元/吨起开始减少冬储")

x = f6["仓储成本"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
fig.suptitle(f"Above about {switch - 10} CNY/t of holding cost, the model stores less and hedges more than the simple rule",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
# 左图：决策
a1.plot(x, f6["model_冬储"], color=C_MODEL, lw=2, label="Model: storage")
a1.plot(x, f6["model_期货吨"], color=C_MODEL, lw=2, ls=(0, (4, 2)), label="Model: futures")
a1.plot(x, f6["storage_mv_冬储"], color=C_RULE, lw=1.5, alpha=0.9, label="Rule: storage")
a1.plot(x, f6["storage_mv_期货吨"], color=C_RULE, lw=1.5, ls=(0, (4, 2)), alpha=0.9, label="Rule: futures")
a1.axvline(m.BASE["H_COST"], color=INK2, lw=0.8, ls=":")
a1.text(m.BASE["H_COST"] + 4, 6750, "base case", color=INK2, fontsize=8, va="center")
a1.set_xlabel("Holding cost of winter storage (CNY/t)")
a1.set_ylabel("Position (t)")
a1.set_ylim(0, 7000)
a1.set_title("(a) Storage and futures positions", loc="left", fontsize=9.5)
a1.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
style(a1)
# 右图：坚持简单规则的代价
a2.axhline(0, color=INK2, lw=0.8)
a2.plot(x, f6["规则多付_平均成本"], color=INK2, lw=1.5, ls=(0, (4, 2)))
a2.plot(x, f6["规则多付_CVaR"], color=INK2, lw=1.5, ls=(0, (1, 1.5)))
a2.plot(x, f6["规则多付_目标函数"], color=INK, lw=2)
xe = x.iloc[-1]
for col, lab in [("规则多付_平均成本", "Expected cost"), ("规则多付_CVaR", "CVaR"),
                 ("规则多付_目标函数", "Mean + λ·CVaR")]:
    a2.annotate(lab, (xe, f6[col].iloc[-1]), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK)
a2.set_xlim(x.min(), xe + 75)
a2.set_xticks(range(100, 401, 50))
a2.set_xlabel("Holding cost of winter storage (CNY/t)")
a2.set_ylabel("Rule minus model (CNY/t)")
a2.set_title("(b) Extra cost of following the rule instead of the model", loc="left", fontsize=9.5)
style(a2)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(m.DATA, "Figure2_holding_cost.png"), dpi=300)
plt.close(fig)

# ================= Figure 7 =================
res = pd.read_excel(os.path.join(m.DATA, "基准_显著性_稳健性结果.xlsx"), sheet_name="冬季逐年明细")
wide = res.pivot(index="决策日", columns="策略", values="超支_元每吨")
order = [("nohedge", "No hedge", C_NOHEDGE), ("storage", "Storage only", C_STORE),
         ("mv", "Minimum-variance futures hedge", C_MV),
         ("storage_mv", "Storage + minimum-variance rule", C_RULE), ("model", "Model", C_MODEL)]
years = list(wide.index)
xx = np.arange(len(years))
bw = 0.16
fig, ax = plt.subplots(figsize=(11, 4.8))
short = [k for k, d in enumerate(years) if d < 20170101]           # 历史数据不足 3 年的决策点
ax.axvspan(min(short) - 0.5, max(short) + 0.5, color="#f2f2f2", zorder=0)
ax.text(np.mean(short), -1050, "Less than 3 years of\nfutures history", ha="center", va="bottom",
        fontsize=8, color=INK2)
for k, (key, lab, col) in enumerate(order):
    ax.bar(xx + (k - 2) * bw, wide[key], width=bw - 0.02, color=col, label=lab)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(xx)
ax.set_xticklabels([f"Dec {str(d)[:4]}" for d in years])
ax.set_xlim(-0.6, len(years) - 0.4)
ax.set_ylabel("Cost overrun vs. decision-date budget (CNY/t)")
late = wide[wide.index >= 20170101][[k for k, _, _ in order]].max()
fig.suptitle("From 2017, joint storage-and-futures policies avoid the large winter overruns of single-tool hedges",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.905, f"Out of sample, 11 winter decisions. Worst winter from Dec 2017: model {late['model']:.0f}, "
         f"rule {late['storage_mv']:.0f}, minimum-variance hedge {late['mv']:.0f}, storage only {late['storage']:.0f}, "
         f"no hedge {late['nohedge']:.0f} CNY/t", fontsize=9, color=INK2)
ax.legend(frameon=False, ncol=5, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0))
style(ax)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(m.DATA, "Figure7_out_of_sample.png"), dpi=300)
plt.close(fig)
print("\n全部完成！已保存：数据/Figure2_holding_cost.png、数据/Figure7_out_of_sample.png、数据/Figure2_数据.xlsx")
