# -*- coding: utf-8 -*-
"""
第二十五步（第四阶段）：新口径下的稳健性检验

与 step22 相同的框架（损失 L = C − P0·D；在“决策日 × 需求”上计算 CVaR95；合约级期货序列；乘法去均值），
在两种资金设定（共同预算 θ = 0.88、分账户）下，逐一改变一个参数：
  α = 0.90 / 0.99；λ = 0.5 / 2；持有期 H = 60 / 180 天；需求波动 κ = 0.10 / 0.30；
  持有成本 h = 200 / 300 / 400（模型开始偏离规则的区域）；只用最近 5 年数据生成情景。
报告 2017 年起的目标值（均值 + λ·CVaR）和 CVaR95，并对“模型 − 全覆盖规则”做块长 6 个月的 bootstrap 检验。
注意：所有策略都用同一组 α、λ 评价；改变 α、λ 时，评价指标也随之改变。
输出：数据/稳健性_新口径.xlsx。运行时间：约 8–15 分钟。
"""
import os
import numpy as np
import pandas as pd
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step22_backtest_redesign as s22

BASE = dict(m.BASE)
VARIANTS = [("正文设定", {}), ("α = 0.90", dict(ALPHA=0.90)), ("α = 0.99", dict(ALPHA=0.99)),
            ("λ = 0.5", dict(LAMBDA=0.5)), ("λ = 2", dict(LAMBDA=2.0)),
            ("H = 60 天", dict(H=60)), ("H = 180 天", dict(H=180)),
            ("需求波动 0.10", dict(D_CV=0.10)), ("需求波动 0.30", dict(D_CV=0.30)),
            ("持有成本 200", dict(H_COST=200)), ("持有成本 300", dict(H_COST=300)), ("持有成本 400", dict(H_COST=400)),
            ("只用近 5 年数据", dict(WINDOW=1250))]
KEEP = ["model", "rule2", "rule", "mv", "storage"]


def scenarios(t0, p):
    """与 step22 相同，但持有期和数据窗口可变"""
    H = p["H"]
    lo = 0 if p.get("WINDOW") is None else max(0, t0 + 1 - p["WINDOW"])
    s, g, f = s22.SPOT[lo: t0 + 1], s22.G[lo: t0 + 1], s22.F[lo: t0 + 1]
    Rs = s[H:] / s[:-H] - 1
    Rg = (g[H:] - g[:-H]) / f[:-H]
    Rs, Rg = (1 + Rs) / (1 + Rs).mean() - 1, (1 + Rg) / (1 + Rg).mean() - 1
    P0, F0 = s22.SPOT[t0], s22.F[t0]
    rng = np.random.default_rng(p["SEED"])
    D = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(len(Rs))))
    return dict(P0=P0, F0=F0, P=P0 * (1 + Rs), dG=F0 * Rg, D=D)


def run(p, setting):
    H = p["H"]
    dates = s6.decision_dates(H, monthly=True)
    loss = {k: np.empty((len(dates), s22.M_DEMAND)) for k in KEEP}
    for i, t0 in enumerate(dates):
        t1 = t0 + H
        sc = scenarios(t0, p)
        pol = s22.policies(sc, p, setting)
        rng = np.random.default_rng(p["SEED"] + t0)
        D_real = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(s22.M_DEMAND)))
        n_rolls = int(s22.ROLL[t0:t1].sum())
        for k in KEEP:
            q, n = pol[k]
            c = m.cost_vector(q, n, sc, p, P=s22.SPOT[t1], dG=s22.G[t1] - s22.G[t0], D=D_real, n_rolls=n_rolls)
            loss[k][i] = (c - sc["P0"] * D_real) / p["D_BAR"]
    sel = np.array([int(s22.DF["date"][t]) >= s22.SUB for t in dates])
    return {k: v[sel] for k, v in loss.items()}


def score(Lm, p):
    flat = Lm.ravel()
    k = int(np.ceil(len(flat) * (1 - p["ALPHA"])))
    cv = np.partition(flat, len(flat) - k)[len(flat) - k:].mean()
    return flat.mean() + p["LAMBDA"] * cv, cv


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rows = []
    rng = np.random.default_rng(2026)
    for setting, lab in [("K3", "共同预算 θ=0.88"), ("SEP", "分账户")]:
        for name, chg in VARIANTS:
            p = dict(BASE, **chg)
            s22.ALPHA, s22.LAM = p["ALPHA"], p["LAMBDA"]          # 评价指标与模型使用同一组 α、λ
            loss = run(p, setting)
            sc = {k: score(loss[k], p) for k in KEEP}
            # bootstrap：模型 − 全覆盖规则（目标值）
            T = loss["model"].shape[0]
            nb = int(np.ceil(T / 6))
            d = np.empty(s22.NBOOT)
            for b in range(s22.NBOOT):
                idx = (rng.integers(0, T - 5, nb)[:, None] + np.arange(6)).ravel()[:T]
                d[b] = score(loss["model"][idx], p)[0] - score(loss["rule2"][idx], p)[0]
            o = sc["model"][0] - sc["rule2"][0]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(设定=lab, 变化=name, **{f"{s22.NAMES[k]}_目标值": round(sc[k][0], 1) for k in KEEP},
                             **{f"{s22.NAMES[k]}_CVaR": round(sc[k][1], 1) for k in ["model", "rule2", "mv"]},
                             模型减全覆盖=round(o, 1), CI95=f"[{lo:.1f}, {hi:.1f}]",
                             单侧p_模型更好=round(np.mean(d - d.mean() <= o), 4)))
            print(f"{lab}｜{name}：模型 {sc['model'][0]:.1f}，全覆盖 {sc['rule2'][0]:.1f}，"
                  f"先存满 {sc['rule'][0]:.1f}，最小方差期货 {sc['mv'][0]:.1f}")
    s22.ALPHA, s22.LAM = BASE["ALPHA"], BASE["LAMBDA"]
    res = pd.DataFrame(rows)
    out = os.path.join(m.DATA, "稳健性_新口径.xlsx")
    res.to_excel(out, index=False)
    print("\n" + res[["设定", "变化", "模型_目标值", "全覆盖规则（枚举）_目标值", "先存满规则_目标值",
                       "最小方差期货_目标值", "模型减全覆盖", "CI95", "单侧p_模型更好"]].to_string(index=False))
    print("\n已保存：", out)
