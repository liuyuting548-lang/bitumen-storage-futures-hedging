# -*- coding: utf-8 -*-
"""
第九步：需求与价格相关时，结论是否改变（回应审稿人：“需求和价格独立”这个假设是否太强？）

正文假设施工季用量 D 与价格独立。现实中两者可能相关：
  ρ < 0：沥青涨价 → 项目推迟或改用其他材料 → 用量减少（需求对价格的“天然对冲”）
  ρ > 0：基建大年 → 用量大、价格也被需求推高
做法：让用量的随机部分与现货涨跌幅相关，相关系数为 ρ：
  D = D̄ × (1 + CV × (ρ·z + √(1−ρ²)·ε))，z = 标准化后的现货涨跌幅，ε 为独立标准正态
情景（模型决策用）和真实结算（回测用）都按同一个 ρ 生成，即假设企业知道 ρ。
对每个 ρ 跑完整的月度样本外回测，比较各策略，并检验模型 − 规则。

运行方法：IDLE 打开本文件 → Run → Run Module（与 model_core.py、step6、step8 放在同一文件夹）
运行时间：约 3–5 分钟
输出（“数据”文件夹）：需求价格相关_检验结果.xlsx
"""
import os
import time
import numpy as np
import pandas as pd
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step8_rule_failure_oos as s8

BASE = dict(m.BASE)
SUB = 20170101
RHOS = [-0.5, -0.25, 0.0, 0.25, 0.5]


def corr_demand(z, rho, p, rng):
    eps = rng.standard_normal(len(z))
    return np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * (rho * z + np.sqrt(1 - rho ** 2) * eps)))


def backtest_rho(t0, p, rho):
    H = p["H"]
    t1 = t0 + H
    sc = s6.make_scen(t0, p, method="hist")
    Rs = sc["P"] / sc["P0"] - 1
    mu, sd = Rs.mean(), Rs.std()
    rng = np.random.default_rng(p["SEED"] + 7)
    sc["D"] = corr_demand((Rs - mu) / sd, rho, p, rng)          # 情景用量与情景价格相关
    pol, h = s6.policies(sc, p)
    # 真实结算：用量的随机部分与“真实现货涨跌幅”相关
    zr = (s6.SPOT[t1] / sc["P0"] - 1 - mu) / sd
    rng2 = np.random.default_rng(p["SEED"] + t0)
    D_real = corr_demand(np.full(s6.N_DEMAND, zr), rho, p, rng2)
    dG_real = s6.G[t1] - s6.G[t0]
    n_rolls = int(s6.ROLL[t0 + 1: t1 + 1].sum())
    budget = sc["P0"] * p["D_BAR"]
    out = []
    for k, (q, n) in pol.items():
        cost = m.cost_vector(q, n, sc, p, P=s6.SPOT[t1], dG=dG_real, D=D_real, n_rolls=n_rolls).mean()
        out.append(dict(决策日=s6.df["date"][t0], 策略=k, 冬储量_吨=round(q), 期货手数=n,
                        最小方差比率=round(h, 3), 超支_元每吨=(cost - budget) / p["D_BAR"]))
    return out


if __name__ == "__main__":
    t_start = time.time()
    rows, detail = [], []
    for rho in RHOS:
        t = time.time()
        long = []
        for t0 in s6.decision_dates(BASE["H"], monthly=True):
            long += backtest_rho(t0, BASE, rho)
        long = pd.DataFrame(long)
        wide = long.pivot(index="决策日", columns="策略", values="超支_元每吨")
        name = f"ρ = {rho:+.2f}"
        long.insert(0, "设定", name)
        detail.append(long)
        r = s8.evaluate(name, wide[wide.index >= SUB], long, "2017 年起")
        rows += [r, s8.evaluate(name, wide, long, "全样本")]
        print(f"{name} 完成（{time.time() - t:.0f} 秒） 2017 年起：模型 平均 {r['本模型_平均']:.1f} / 最坏20% {r['本模型_最坏20%']:.1f}；"
              f"规则 {r['冬储 + 最小方差套保_平均']:.1f} / {r['冬储 + 最小方差套保_最坏20%']:.1f}；"
              f"只期货最坏20% {r['最小方差套保（OLS）_最坏20%']:.1f}；不套保最坏20% {r['不套保_最坏20%']:.1f}；"
              f"模型平均冬储 {r['模型_平均冬储量_吨']} 吨、{r['模型_平均期货手数']} 手")

    res = pd.DataFrame(rows)
    short = res[res["样本"] == "2017 年起"][[
        "设定", "模型_平均冬储量_吨", "模型_平均期货手数",
        "本模型_平均", "冬储 + 最小方差套保_平均", "本模型_最坏20%", "冬储 + 最小方差套保_最坏20%",
        "最小方差套保（OLS）_最坏20%", "只冬储_最坏20%", "不套保_最坏20%",
        "模型−规则_综合", "模型−规则_综合_CI95", "模型−规则_综合_p"]]
    print("\n【简表：2017 年起】")
    print(short.to_string(index=False))
    out = os.path.join(m.DATA, "需求价格相关_检验结果.xlsx")
    with pd.ExcelWriter(out) as w:
        short.to_excel(w, sheet_name="简表_2017起", index=False)
        res.to_excel(w, sheet_name="完整结果", index=False)
        pd.concat(detail).to_excel(w, sheet_name="逐期明细", index=False)
    print(f"\n全部完成！用时 {(time.time() - t_start) / 60:.1f} 分钟。结果已保存：{out}")
