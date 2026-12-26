# -*- coding: utf-8 -*-
"""
第二十四步（任务 D1）：临界持有成本命题——理论值、逐步加回现实因素、比较静态

命题（Ewald 修改意见第 7 页）：需求固定为 D、(P, ΔG) 联合正态（相关系数 ρ）、不计手续费和整数手、
情景去均值时，超支 L = C − P0·D 的“均值 + λ·CVaR_α”目标对冬储量 q 是线性的：
    J(q) = (1+λ)·h·q + λ·k_α·σ_P·√(1−ρ²)·(D − q)，   k_α = φ(Φ⁻¹(α)) / (1−α)
所以 h < h_crit 时存满仓库，h > h_crit 时完全不存：
    h_crit = λ/(1+λ) · k_α · σ_P · √(1−ρ²)
σ_P·√(1−ρ²) 是每吨期货套不掉的价格风险（基差风险）。

本程序在正文的基准决策日（2026-12-11）：
1. 用情景估计 σ_P、ρ，算出理论 h_crit；
2. 用模型数值求出“开始少存货”的持有成本 h*（二分法），设定逐步接近正文模型：
   A 正态情景 + 需求固定 + 无资金限制 + 连续手数（命题的全部假设，h* 应等于 h_crit）
   B 改用真实的历史情景（非正态）
   C 再加入需求不确定（κ = 0.20）
   D 再加入保证金限制（分账户，300 万元）
   E 再加入整数手（= 正文模型，分账户）
   F 共同预算 θ = 0.88 代替保证金限制（第三阶段的基准设定）
3. 比较静态：基差风险（缩放情景中期货与现货的相关性）、需求不确定性 κ、资金 θ 对 h* 的影响。
   h* 定义为模型冬储量开始低于“h = 0 时的冬储量”的持有成本；资金偏紧时，h = 0 的冬储量由资金决定，
   并与“全覆盖规则”的冬储量 (K − b·D̄)/(P0 − b) 对照（b 为每吨期货占用的资金）。
期货用 step19 的合约级重建序列，情景乘法去均值，与 step22 一致。
输出：数据/临界持有成本.xlsx。运行时间：约 2–4 分钟。
"""
import os
import numpy as np
import pandas as pd
import highspy
from scipy import stats
import model_core as m
import step22_backtest_redesign as s22

P = dict(m.BASE)
T_END = len(s22.DF) - 1
K_ALPHA = stats.norm.pdf(stats.norm.ppf(P["ALPHA"])) / (1 - P["ALPHA"])


def solve(sc, p, h, budget="none", K=None, integer=False):
    """返回最优冬储量。budget: none（无资金限制）/ margin（保证金 B）/ common（共同预算 K）"""
    Pp, dG, D = sc["P"], sc["dG"], sc["D"]
    S = len(Pp)
    hs = highspy.Highs()
    hs.setOptionValue("output_flag", False)
    hs.setOptionValue("threads", 1)
    q = hs.addVariable(lb=0, ub=p["Q_MAX"])
    n = hs.addIntegral(lb=0) if integer else hs.addVariable(lb=0)
    eta = hs.addVariable(lb=-highspy.kHighsInf)
    y = [hs.addVariable(lb=0) for _ in range(S)]
    z = [hs.addVariable(lb=0) for _ in range(S)]
    u = [hs.addVariable(lb=0) for _ in range(S)]
    if budget == "margin":
        hs.addConstr(p["M_RATE"] * sc["F0"] * p["LOT"] * n <= p["B_MARGIN"])
    elif budget == "common":
        hs.addConstr(sc["P0"] * q + (p["M_RATE"] + s22.R_RES) * sc["F0"] * p["LOT"] * n <= K)
    hs.addConstr(q + p["LOT"] * n <= p["D_BAR"])
    expected = 0
    fee = p["C_FEE"] if integer else 0.0
    for s in range(S):
        loss = ((sc["P0"] + h) * q + Pp[s] * y[s] - p["V_SALVAGE"] * Pp[s] * z[s]
                - p["LOT"] * dG[s] * n + fee * n - sc["P0"] * float(D[s]))
        hs.addConstr(q + y[s] - z[s] == float(D[s]))
        hs.addConstr(u[s] - loss + eta >= 0)
        expected = expected + loss * (1.0 / S)
    hs.minimize(expected + p["LAMBDA"] * (eta + (1.0 / ((1 - p["ALPHA"]) * S)) * sum(u)))
    return hs.val(q)


def threshold(sc, p, **kw):
    """二分法：模型冬储量开始低于“h = 0 时的冬储量”的持有成本 h*（元/吨）。
    没有资金限制时，h = 0 的冬储量就是仓容；共同预算偏紧时，它是资金允许的最大冬储量。"""
    q0 = solve(sc, p, 0.0, **kw)
    lo, hi = 0.0, 3000.0
    if q0 < 1:
        return 0.0, q0
    if solve(sc, p, hi, **kw) >= q0 - 1:
        return np.inf, q0
    for _ in range(14):
        mid = (lo + hi) / 2
        if solve(sc, p, mid, **kw) >= q0 - 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, q0


def params(sc):
    dP, dG = sc["P"] - sc["P0"], sc["dG"]
    sP, rho = dP.std(ddof=1), np.corrcoef(dP, dG)[0, 1]
    return sP, rho


def h_crit(sP, rho, p=P):
    return p["LAMBDA"] / (1 + p["LAMBDA"]) * K_ALPHA * sP * np.sqrt(1 - rho ** 2)


def normal_scen(sc, n=4000, seed=1):
    """与真实情景同均值、同协方差的二元正态情景"""
    X = np.column_stack([sc["P"] - sc["P0"], sc["dG"]])
    rng = np.random.default_rng(seed)
    Z = rng.multivariate_normal(X.mean(axis=0) * 0, np.cov(X.T), size=n)
    return dict(P0=sc["P0"], F0=sc["F0"], P=sc["P0"] + Z[:, 0], dG=Z[:, 1], D=np.full(n, float(P["D_BAR"])))


def scale_basis(sc, k):
    """缩放基差风险：保持期货收益不变，把现货中与期货无关的部分乘以 k"""
    dP, dG = sc["P"] - sc["P0"], sc["dG"]
    beta = np.cov(dP, dG)[0, 1] / np.var(dG, ddof=1)
    fit = dP.mean() + beta * (dG - dG.mean())
    return dict(sc, P=sc["P0"] + fit + k * (dP - fit))


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    base = s22.scenarios(T_END, P)
    sP, rho = params(base)
    hc = h_crit(sP, rho)
    print(f"基准决策日 {s22.DF['date'][T_END]}：P0 = {base['P0']:.0f}，σ_P = {sP:.0f} 元/吨，ρ = {rho:.3f}，"
          f"每吨基差风险 σ_P√(1−ρ²) = {sP * np.sqrt(1 - rho ** 2):.0f} 元/吨，k_0.95 = {K_ALPHA:.3f}")
    print(f"理论临界持有成本 h_crit = {hc:.0f} 元/吨\n")

    fixed = dict(base, D=np.full(len(base["P"]), float(P["D_BAR"])))
    K88 = 0.88 * s22.P0_BAR * P["D_BAR"]
    steps = [("A 正态情景、需求固定、无资金限制、连续手数（命题假设）", normal_scen(base), {}),
             ("B 改用真实历史情景", fixed, {}),
             ("C 再加入需求不确定（κ = 0.20）", base, {}),
             ("D 再加入保证金限制（分账户 300 万元）", base, dict(budget="margin")),
             ("E 再加入整数手和手续费（= 正文模型，分账户）", base, dict(budget="margin", integer=True)),
             ("F 共同预算 θ = 0.88（基准设定），整数手", base, dict(budget="common", K=K88, integer=True))]
    rows = []
    for name, sc, kw in steps:
        sP_i, rho_i = params(sc)
        h_num, q0 = threshold(sc, P, **kw)
        rows.append(dict(设定=name, 理论h_crit=round(h_crit(sP_i, rho_i)), 数值h星=round(h_num), h为0时冬储_吨=round(q0)))
        print(f"{name}：理论 {h_crit(sP_i, rho_i):.0f}，数值 {h_num:.0f}（h = 0 时冬储 {q0:.0f} 吨）")
    steps_df = pd.DataFrame(rows)

    # ---- 比较静态 ----
    cs = []
    for k in [0.5, 0.75, 1.0, 1.25, 1.5]:                       # 基差风险
        sc = scale_basis(fixed, k)
        sP_i, rho_i = params(sc)
        cs.append(dict(维度="基差风险（缩放倍数）", 取值=k, 每吨基差风险=round(sP_i * np.sqrt(1 - rho_i ** 2)),
                       理论h_crit=round(h_crit(sP_i, rho_i)), 数值h星=round(threshold(sc, P)[0])))
    for kappa in [0.0, 0.1, 0.2, 0.3, 0.4]:                    # 需求不确定性
        p = dict(P, D_CV=kappa)
        sc = s22.scenarios(T_END, p)
        cs.append(dict(维度="需求不确定 κ", 取值=kappa, 每吨基差风险=np.nan, 理论h_crit=round(hc),
                       数值h星=round(threshold(sc, p)[0])))
    b = (P["M_RATE"] + s22.R_RES) * base["F0"]
    for theta in [0.59, 0.70, 0.80, 0.88, 1.00, 1.18]:         # 融资约束
        K = theta * s22.P0_BAR * P["D_BAR"]
        h_num, q0 = threshold(base, P, budget="common", K=K)
        q_full = float(np.clip((K - b * P["D_BAR"]) / (base["P0"] - b), 0, P["Q_MAX"]))   # 全覆盖规则的冬储量
        cs.append(dict(维度="共同预算 θ", 取值=theta, 每吨基差风险=np.nan, 理论h_crit=round(hc), 数值h星=round(h_num),
                       h为0时冬储_吨=round(q0), 全覆盖规则冬储_吨=round(q_full)))
    cs = pd.DataFrame(cs)
    print("\n【比较静态】")
    print(cs.to_string(index=False))

    out = os.path.join(m.DATA, "临界持有成本.xlsx")
    with pd.ExcelWriter(out) as w:
        pd.DataFrame([dict(P0=base["P0"], sigma_P=sP, rho=rho, 每吨基差风险=sP * np.sqrt(1 - rho ** 2),
                           k_alpha=K_ALPHA, lambda_=P["LAMBDA"], h_crit=hc)]).to_excel(w, sheet_name="参数与理论值", index=False)
        steps_df.to_excel(w, sheet_name="逐步加回现实因素", index=False)
        cs.to_excel(w, sheet_name="比较静态", index=False)
    print("\n已保存：", out)
