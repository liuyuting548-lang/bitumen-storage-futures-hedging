# -*- coding: utf-8 -*-
"""
第五步：样本外检验（滚动窗口回测）

思路：站在过去每一年的 12 月初，只用“当时能看到的历史数据”求解模型，
      然后用随后 120 个交易日（到次年 6 月左右）真实发生的价格，计算各策略的实际成本。
      这样检验的是：模型在“没见过的未来”里是否依然有效。

主检验：2015—2025 年共 11 个冬季决策
主结果使用“冬储 + 期货 ≤ 预期用量”的覆盖上限；不加上限的版本作为对照一并报告
稳健性检验：每个月初都做一次决策（不限于冬季），检验结论是否依赖季节

运行方法：IDLE 打开本文件 → Run → Run Module（需要和 model_core.py 放在同一个文件夹）
运行时间：约 1–2 分钟（每个决策点要解两次模型）
输出（“数据”文件夹）：样本外检验结果.xlsx、step5_winter_backtest_preliminary.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import model_core as m

p = dict(m.BASE)
df = m.load_data()
spot = df["spot_price"].to_numpy(float)
G = df["G"].to_numpy(float)
H = p["H"]
N_DEMAND = 2000   # 每个决策点模拟 2000 种用量情况，取平均


def backtest(t0):
    """在第 t0 天决策，在第 t0+H 天结算，返回各策略的实际结果"""
    t1 = t0 + H
    sc = m.make_scenarios(df, t0, p)                 # 只用 t0 之前的数据
    q_opt, n_opt = m.solve(sc, p)
    q_free, n_free = m.solve(sc, dict(p, COVER_CAP=False))   # 对照：不加覆盖上限
    P_real = spot[t1]                                # 真实旺季现货价
    dG_real = G[t1] - G[t0]                          # 真实期货盈亏（元/吨，含移仓）
    n_rolls = int(df["roll"].to_numpy()[t0 + 1: t1 + 1].sum())
    rng = np.random.default_rng(p["SEED"] + t0)
    D_real = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(N_DEMAND)))
    budget = sc["P0"] * p["D_BAR"]                   # 决策时的预算：按当天现货价买够预期用量
    out = []
    for name, (q, n) in m.benchmark_policies(sc, p, q_opt, n_opt, q_free, n_free).items():
        cost = m.cost_vector(q, n, sc, p, P=P_real, dG=dG_real, D=D_real, n_rolls=n_rolls).mean()
        out.append(dict(决策日=df["date"][t0], 结算日=df["date"][t1], 策略=name,
                        冬储量_吨=round(q), 期货手数=n, 实际成本_万元=cost / 1e4,
                        超支_元每吨=(cost - budget) / p["D_BAR"],
                        决策日现货价=sc["P0"], 结算日现货价=P_real))
    return out


def summarize(res):
    g = res.groupby("策略", sort=False)["超支_元每吨"]
    worst_k = max(1, int(round(0.2 * res["决策日"].nunique())))   # 最坏 20% 的决策点
    s = pd.DataFrame({
        "平均超支_元每吨": g.mean(),
        "超支标准差_元每吨": g.std(),
        "最坏一次超支_元每吨": g.max(),
        f"最坏{worst_k}次平均超支_元每吨": g.apply(lambda x: x.nlargest(worst_k).mean()),
    }).round(1)
    return s


# ============ 主检验：11 个冬季 ============
print("主检验：每年 12 月初决策，次年约 6 月结算")
dec_starts = []
for y in range(2015, 2026):
    idx = df.index[df["d"] >= f"{y}-12-01"]
    if len(idx) and idx[0] + H < len(df):
        dec_starts.append(idx[0])
rows = []
for t0 in dec_starts:
    r = backtest(t0)
    rows += r
    mdl = [x for x in r if x["策略"] == "本模型"][0]
    print(f"  {mdl['决策日']} → {mdl['结算日']}：现货 {mdl['决策日现货价']:.0f} → {mdl['结算日现货价']:.0f}，"
          f"模型选择 冬储 {mdl['冬储量_吨']} 吨 + 期货 {mdl['期货手数']} 手")
winter = pd.DataFrame(rows)
winter_sum = summarize(winter)
print("\n主检验汇总（超支 = 实际成本 − 决策时按现货价算的预算，元/吨；越小越好）")
print(winter_sum.to_string())

# ============ 稳健性检验：每月初决策 ============
print("\n稳健性检验：每个月初都决策一次（约 120 个决策点，请稍候）……")
month_starts = df.groupby(df["d"].dt.to_period("M")).head(1).index
month_starts = [t for t in month_starts if t >= dec_starts[0] and t + H < len(df)]
rows = []
for t0 in month_starts:
    rows += backtest(t0)
monthly = pd.DataFrame(rows)
monthly_sum = summarize(monthly)
print(f"共 {len(month_starts)} 个决策点")
print(monthly_sum.to_string())

with pd.ExcelWriter(os.path.join(m.DATA, "样本外检验结果.xlsx")) as w:
    winter_sum.to_excel(w, sheet_name="主检验汇总")
    winter.to_excel(w, sheet_name="主检验逐年", index=False)
    monthly_sum.to_excel(w, sheet_name="稳健性汇总")
    monthly.to_excel(w, sheet_name="稳健性逐月", index=False)

# ============ 图7：逐年超支 ============
names_en = {"不套保（旺季再买）": "No hedge", "只冬储（存满仓库）": "Storage only",
            "1:1 期货套保": "Naive futures hedge", "本模型": "Proposed model"}
colors = {"不套保（旺季再买）": "#9c9c9c", "只冬储（存满仓库）": "#00b894",
          "1:1 期货套保": "#f47230", "本模型": "#257de0"}
years = sorted(winter["决策日"].unique())
x = np.arange(len(years))
w_ = 0.2
fig, ax = plt.subplots(figsize=(10, 4.2))
for k, name in enumerate(names_en):
    v = winter[winter["策略"] == name].set_index("决策日").loc[years, "超支_元每吨"]
    ax.bar(x + (k - 1.5) * w_, v, width=w_ - 0.02, color=colors[name], label=names_en[name])
ax.axhline(0, color="#666666", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels([f"Dec {str(d)[:4]}" for d in years], fontsize=9)
ax.set_ylabel("Cost overrun vs. budget (CNY/ton)")
ax.set_title("Out-of-sample cost overrun by winter (lower is better)", loc="left", fontsize=11, pad=28)
ax.legend(frameon=False, ncol=4, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.02))
ax.set_axisbelow(True)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(m.DATA, "step5_winter_backtest_preliminary.png"), dpi=300)
plt.close(fig)
print("\n全部完成！结果已保存：数据/样本外检验结果.xlsx、数据/step5_winter_backtest_preliminary.png")
