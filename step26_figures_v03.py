# -*- coding: utf-8 -*-
"""
step26_figures_v03.py —— Draft v0.3 的新图（Figure 2–5）

需要先运行过：step20（基差风险_直接检验.xlsx）、step22（回测重构_结果.xlsx）、
step24（临界持有成本.xlsx）、step24c（临界持有成本_多抽样.xlsx、冬储路径.csv）。
输出：数据/Figure2_threshold_v03.png … Figure5_basis_test_v03.png
运行时间：几秒。
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "数据")

# 分类色（固定顺序，不循环）与文字色
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 300,
})


def save(fig, name):
    path = os.path.join(DATA, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("已保存", path)


# ---------- Figure 2：临界持有成本的比较静态 ----------
cs = pd.read_excel(os.path.join(DATA, "临界持有成本.xlsx"), "比较静态")
br = cs[cs["维度"].str.startswith("基差风险")]
ka = cs[cs["维度"].str.startswith("需求不确定")]

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
a = ax[0]
a.plot(br["每吨基差风险"], br["理论h_crit"], color=C[0], label="Proposition 1")
a.plot(br["每吨基差风险"], br["数值h星"], "o", color=C[1], ms=7,
       markeredgecolor="white", markeredgewidth=1.5, label="Full scenarios (step B)")
a.set_xlabel("Basis risk per tonne, $\\sigma_P\\sqrt{1-\\rho^2}$ (CNY/t)")
a.set_ylabel("Critical holding cost (CNY/t)")
a.set_title("(a) Basis risk", loc="left", fontsize=10, color=INK)
a.set_ylim(0, 850)
a.legend(loc="upper left")

a = ax[1]
# 需求不确定时的门槛：step24c 多抽样、多种子的均值和范围；κ = 0 时需求固定，用 step24 的结果
mk = pd.read_excel(os.path.join(DATA, "临界持有成本_多抽样.xlsx"), "比较静态")
mk = mk[mk["维度"] == "需求不确定 κ"].sort_values("取值")
k0 = ka[ka["取值"] == 0.0].iloc[0]
xs = [0.0] + mk["取值"].tolist()
ys = [k0["数值h星"]] + mk["h星_均值"].tolist()
lo = [0] + (mk["h星_均值"] - mk["h星_最小"]).tolist()
hi = [0] + (mk["h星_最大"] - mk["h星_均值"]).tolist()
a.plot(ka["取值"], ka["理论h_crit"], color=C[0], label="Proposition 1 (known demand)")
a.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=C[1], ms=7, capsize=3,
           markeredgecolor="white", markeredgewidth=1.5, label="Full model (mean, range)")
a.axhline(100, color=INK2, lw=1, ls="--")
a.text(0.0, 108, "base holding cost", ha="left", va="bottom", color=INK2, fontsize=8.5)
a.set_xlabel("Demand dispersion $\\kappa$")
a.set_title("(b) Demand uncertainty", loc="left", fontsize=10, color=INK)
a.set_ylim(0, 850)
a.legend(loc="upper right")
fig.tight_layout()
save(fig, "Figure2_threshold_v03.png")

# ---------- Figure 3：冬储量随持有成本的变化 ----------
# 数据来自 step24c（冬储路径.csv，5 次需求模拟的均值）
sp = pd.read_csv(os.path.join(DATA, "冬储路径.csv"), encoding="utf-8-sig")
labels = {"共同预算 θ=0.59": "Common budget, $\\theta$ = 0.59", "共同预算 θ=0.88": "Common budget, $\\theta$ = 0.88",
          "共同预算 θ=1.18": "Common budget, $\\theta$ = 1.18", "分账户": "Separate accounts"}
h = sorted(sp["持有成本"].unique())
paths = {labels[k]: sp[sp["设定"] == k].sort_values("持有成本")["最优冬储_吨"].tolist() for k in labels}
fig, a = plt.subplots(figsize=(6.2, 3.6))
for i, (k, v) in enumerate(paths.items()):
    a.plot(h, v, "o-", color=C[i], ms=5, label=k)
a.set_xlabel("Holding cost $h$ (CNY/t)")
a.set_ylabel("Optimal storage (t)")
a.set_ylim(-200, 6500)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
fig.tight_layout()
save(fig, "Figure3_storage_paths_v03.png")

# ---------- Figure 4：样本外目标值随预算变化 ----------
r = pd.read_excel(os.path.join(DATA, "回测重构_结果.xlsx"), "结果_2017起")
r = r[r["设定"].str.startswith("共同预算")].copy()
r["theta"] = r["设定"].str.extract(r"θ=([0-9.]+)").astype(float)
show = [("模型", "Model"), ("全覆盖规则（枚举）", "Full-coverage rule"),
        ("先存满规则", "Store-first MV rule"), ("1:1 期货", "1:1 futures"),
        ("只冬储", "Storage only")]
fig, a = plt.subplots(figsize=(6.2, 3.8))
for i, (cn, en) in enumerate(show):
    d = r[r["策略"] == cn].sort_values("theta")
    a.plot(d["theta"], d["目标值_均值加CVaR"], "o-", color=C[i], ms=5, label=en)
a.set_xlabel("Cash budget $\\theta = K/(\\bar P_0 \\bar D)$")
a.set_ylabel("Out-of-sample $J$ (CNY/t)")
a.set_xticks([0.29, 0.59, 0.88, 1.18])
a.legend(loc="upper right", fontsize=8.5)
fig.tight_layout()
save(fig, "Figure4_oos_by_budget_v03.png")

# ---------- Figure 5：基差风险直接检验 ----------
b = pd.read_excel(os.path.join(DATA, "基差风险_直接检验.xlsx"), "逐期_新序列")
b["date"] = pd.to_datetime(b["决策日"].astype(str))
fig, a = plt.subplots(figsize=(8, 3.4))
a.plot(b["date"], b["预测95分位"], color=C[0], label="Predicted 95% quantile")
a.plot(b["date"], b["实际误差"], color=INK2, lw=1, label="Realised hedging error")
ex = b[b["超出"] == 1]
a.plot(ex["date"], ex["实际误差"], "o", color=C[7], ms=7,
       markeredgecolor="white", markeredgewidth=1.5, label="Exceedance")
a.axhline(0, color=INK2, lw=0.8)
a.set_ylabel("Hedging error $P-P_0-\\beta\\Delta G$ (CNY/t)")
a.set_xlabel("Decision date")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, ncol=3)
fig.tight_layout()
save(fig, "Figure5_basis_test_v03.png")
