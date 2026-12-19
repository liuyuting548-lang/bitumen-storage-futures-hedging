# -*- coding: utf-8 -*-
"""
第十五步：按买方真实敞口计算最小方差套保（回应 Ewald 修改意见第 3 页，任务 A4）

买方春季敞口：A_q = (D-q)^+ - v (q-D)^+，支出 X_q = P * A_q
最小方差期货吨数：x_MV(q) = Cov(X_q, G) / Var(G)
原文规则：x_old(q) = (D_bar - q) * beta，beta = Cov(P - P0, G) / Var(G)
需求独立时：x_MV(q) = [D_bar - q + (1-v) E(q-D)^+] * beta

做法：对每个价格情景模拟 M 个需求，先求条件期望 E[A_q | 情景]，
再算 Cov(P * E[A_q|情景], G)。需求噪声与 G 独立，这样结果与直接算相同，但抽样误差小得多。
输出（“数据”文件夹）：买方敞口套保_对比.xlsx
"""
import os
import numpy as np
import pandas as pd
import model_core as m
import step6_benchmarks_tests_robustness as s6

P = dict(m.BASE)
RHOS = [-0.5, -0.25, 0.0, 0.25, 0.5]
QS = [0, 3000, 6000]
M = 400                       # 每个价格情景的需求抽样数


def demand_draws(z, rho, p, rng):
    """与 step9 相同的相关需求：D = D_bar(1 + CV(rho z + sqrt(1-rho^2) eps))，下限 0.3 D_bar"""
    eps = rng.standard_normal((len(z), M))
    x = rho * z[:, None] + np.sqrt(1 - rho ** 2) * eps
    return np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * x))


def targets(sc, p, rho, q):
    Pr, G = sc["P"], sc["dG"]
    beta = np.cov(Pr - sc["P0"], G)[0, 1] / np.var(G, ddof=1)
    Rs = Pr / sc["P0"] - 1
    z = (Rs - Rs.mean()) / Rs.std()
    D = demand_draws(z, rho, p, np.random.default_rng(p["SEED"] + 11))
    A = np.maximum(D - q, 0) - p["V_SALVAGE"] * np.maximum(q - D, 0)
    EA = A.mean(axis=1)                                  # E[A_q | 情景]
    x_mv = np.cov(Pr * EA, G)[0, 1] / np.var(G, ddof=1)  # 吨
    x_old = (p["D_BAR"] - q) * beta
    x_ind = (p["D_BAR"] - q + (1 - p["V_SALVAGE"]) * np.maximum(q - D, 0).mean()) * beta
    return beta, x_old, x_ind, x_mv


def n_cap(sc, p, q):
    """可行手数上限：保证金 + 覆盖上限 q + L n <= D_bar"""
    cash = p["B_MARGIN"] / (p["M_RATE"] * sc["F0"] * p["LOT"])
    return int(min(cash, (p["D_BAR"] - q) / p["LOT"]))


def lots(x, sc, p, q):
    return int(min(max(round(x / p["LOT"]), 0), n_cap(sc, p, q)))


if __name__ == "__main__":
    # ---- 1. 基准决策日（正文表 2 所用的最后一个交易日） ----
    t_end = len(s6.df) - 1
    sc = m.make_scenarios(s6.df, t_end, P)
    rows = []
    for rho in RHOS:
        for q in QS:
            beta, xo, xi, xm = targets(sc, P, rho, q)
            rows.append(dict(rho=rho, q=q, beta=round(beta, 3),
                             原规则_手=round(xo / 10, 1), 独立公式_手=round(xi / 10, 1),
                             买方敞口MV_手=round(xm / 10, 1), 差_手=round((xm - xo) / 10, 1),
                             差_百分比=round(100 * (xm - xo) / xo, 1) if xo else np.nan,
                             可行上限_手=n_cap(sc, P, q)))
    base = pd.DataFrame(rows)
    print("【基准决策日】情景数", len(sc["P"]))
    print(base.to_string(index=False))

    # ---- 2. 127 个月度决策日：q = 6000（规则的冬储量）----
    rows = []
    for t0 in s6.decision_dates(P["H"], monthly=True):
        sct = s6.make_scen(t0, P)
        for rho in RHOS:
            beta, xo, xi, xm = targets(sct, P, rho, P["Q_MAX"])
            rows.append(dict(决策日=s6.df["date"][t0], rho=rho, beta=beta,
                             原规则_手=xo / 10, 买方敞口MV_手=xm / 10,
                             原规则_执行=lots(xo, sct, P, P["Q_MAX"]),
                             新_执行=lots(xm, sct, P, P["Q_MAX"]),
                             上限=n_cap(sct, P, P["Q_MAX"])))
    bt = pd.DataFrame(rows)
    summ = bt.groupby("rho").apply(lambda g: pd.Series(dict(
        决策数=len(g),
        原规则目标_平均手=g["原规则_手"].mean(),
        新目标_平均手=g["买方敞口MV_手"].mean(),
        平均差_手=(g["买方敞口MV_手"] - g["原规则_手"]).mean(),
        执行手数不同的次数=int((g["新_执行"] != g["原规则_执行"]).sum()),
        原规则撞上限次数=int((g["原规则_手"] >= g["上限"] - 0.5).sum()),
        新目标撞上限次数=int((g["买方敞口MV_手"] >= g["上限"] - 0.5).sum()),
    ))).round(1).reset_index()
    print("\n【127 个月度决策，q = 6000 吨】")
    print(summ.to_string(index=False))

    out = os.path.join(m.DATA, "买方敞口套保_对比.xlsx")
    with pd.ExcelWriter(out) as w:
        base.to_excel(w, sheet_name="基准决策日", index=False)
        summ.to_excel(w, sheet_name="月度汇总_q6000", index=False)
        bt.to_excel(w, sheet_name="月度明细", index=False)
    print("已保存：", out)
