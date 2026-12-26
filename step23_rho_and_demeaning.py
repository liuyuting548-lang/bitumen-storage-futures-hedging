# -*- coding: utf-8 -*-
"""
第二十三步（第三阶段补充）：新损失口径下的需求—价格相关性；两种去均值方法对情景分布的影响

A. 需求与价格相关（ρ = −0.5, −0.25, 0, 0.25, 0.5）：与 step22 相同的回测框架
   （损失 L = C − P0·D，在“决策日 × 需求”上计算 CVaR95，合约级期货序列，乘法去均值），
   情景需求和实际需求都与标准化的现货收益相关（与 step9 相同的设定），最小方差套保对 X_q − P0·D 计算。
   设定：分账户（与原第 5.7 节可比）和共同预算 θ = 0.88。
B. 去均值方法：每个月度决策日，比较“加法去均值”和“乘法去均值”得到的现货与期货 120 天收益情景
   的均值、标准差、偏度、5% 和 95% 分位数、最小值，以及最低情景价格占决策日价格的比例。
输出：数据/相关性与去均值.xlsx。运行时间：约 3–5 分钟。
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import model_core as m
import step15_exposure_hedge as s15
import step22_backtest_redesign as s22

P = dict(m.BASE)
RHOS = [-0.5, -0.25, 0.0, 0.25, 0.5]
H = P["H"]


def corr_demand(z, rho, p, rng, n=None):
    eps = rng.standard_normal(len(z) if n is None else n)
    return np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * (rho * z + np.sqrt(1 - rho ** 2) * eps)))


def run_rho(setting, rho, p=P):
    loss = {k: np.empty((len(s22.DATES), s22.M_DEMAND)) for k in s22.STRATS}
    lots = {k: np.empty(len(s22.DATES)) for k in s22.STRATS}
    orig_xmv = s22.x_mv
    s22.x_mv = lambda sc, pp, q, rho_=0.0: orig_xmv(sc, pp, q, rho)          # 套保目标使用同一个 ρ
    try:
        for i, t0 in enumerate(s22.DATES):
            t1 = t0 + H
            sc = s22.scenarios(t0, p)
            Rs = sc["P"] / sc["P0"] - 1
            mu, sd = Rs.mean(), Rs.std()
            sc["D"] = corr_demand((Rs - mu) / sd, rho, p, np.random.default_rng(p["SEED"] + 7))
            pol = s22.policies(sc, p, setting)
            zr = (s22.SPOT[t1] / sc["P0"] - 1 - mu) / sd
            D_real = corr_demand(np.full(s22.M_DEMAND, zr), rho, p, np.random.default_rng(p["SEED"] + t0))
            n_rolls = int(s22.ROLL[t0:t1].sum())
            for k, (q, n) in pol.items():
                c = m.cost_vector(q, n, sc, p, P=s22.SPOT[t1], dG=s22.G[t1] - s22.G[t0], D=D_real, n_rolls=n_rolls)
                loss[k][i] = (c - sc["P0"] * D_real) / p["D_BAR"]
                lots[k][i] = n
    finally:
        s22.x_mv = orig_xmv
    return loss, lots


def demeaning_compare():
    rows = []
    for t0 in s22.DATES:
        s, g, f = s22.SPOT[: t0 + 1], s22.G[: t0 + 1], s22.F[: t0 + 1]
        for name, R in [("现货", s[H:] / s[:-H] - 1), ("期货", (g[H:] - g[:-H]) / f[:-H])]:
            for meth, X in [("加法", R - R.mean()), ("乘法", (1 + R) / (1 + R).mean() - 1)]:
                rows.append(dict(决策日=int(s22.DF["date"][t0]), 序列=name, 方法=meth, 均值=X.mean(),
                                 标准差=X.std(ddof=1), 偏度=stats.skew(X), 分位5=np.quantile(X, 0.05),
                                 分位95=np.quantile(X, 0.95), 最小值=X.min()))
    d = pd.DataFrame(rows)
    summ = d.groupby(["序列", "方法"])[["均值", "标准差", "偏度", "分位5", "分位95", "最小值"]].mean().round(4)
    wide = d.pivot_table(index=["决策日", "序列"], columns="方法", values="标准差")
    rel = ((wide["乘法"] / wide["加法"]) - 1).groupby(level="序列").agg(["mean", "min", "max"]).round(4)
    return summ, rel


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rows, tests = [], []
    rng = np.random.default_rng(2026)
    for setting in ["SEP", "K3"]:
        lab = "分账户" if setting == "SEP" else "共同预算 θ=0.88"
        for rho in RHOS:
            loss, lots = run_rho(setting, rho)
            sel = s22.DF["date"].to_numpy()[s22.DATES] >= s22.SUB
            loss = {k: v[sel] for k, v in loss.items()}
            for k in ["model", "rule", "rule2", "mv", "storage"]:
                mt = s22.metrics(loss[k])
                rows.append(dict(设定=lab, rho=rho, 策略=s22.NAMES[k], 平均手数=round(lots[k][sel].mean(), 1),
                                 平均超支=round(mt["平均超支"], 1), CVaR95=round(mt["CVaR95"], 1),
                                 目标值=round(mt["目标值_均值加CVaR"], 1)))
            bs = s22.bootstrap(loss, 6, rng)
            for k in ["rule", "rule2", "mv"]:
                o = s22.metrics(loss["model"])["目标值_均值加CVaR"] - s22.metrics(loss[k])["目标值_均值加CVaR"]
                d = bs["model"][:, 2] - bs[k][:, 2]
                lo, hi = np.percentile(d, [2.5, 97.5])
                tests.append(dict(设定=lab, rho=rho, 对比=f"模型 − {s22.NAMES[k]}", 目标值之差=round(o, 1),
                                  CI95=f"[{lo:.1f}, {hi:.1f}]", 单侧p_模型更好=round(np.mean(d - d.mean() <= o), 4)))
            print(f"{lab}，ρ = {rho:+.2f} 完成")
    res, tst = pd.DataFrame(rows), pd.DataFrame(tests)
    print("\n【A1. 需求与价格相关：2017 年起，元/吨】")
    print(res.to_string(index=False))
    print("\n【A2. 模型 − 基准（目标值 = 均值 + CVaR95，块长 6 个月）】")
    print(tst.to_string(index=False))
    summ, rel = demeaning_compare()
    print("\n【B. 两种去均值方法：127 个决策日的平均值（120 天收益情景）】")
    print(summ.to_string())
    print("\n乘法去均值的标准差相对加法去均值的变化（比例）：")
    print(rel.to_string())
    out = os.path.join(m.DATA, "相关性与去均值.xlsx")
    with pd.ExcelWriter(out) as w:
        res.to_excel(w, sheet_name="相关性_结果", index=False)
        tst.to_excel(w, sheet_name="相关性_检验", index=False)
        summ.to_excel(w, sheet_name="去均值_分布比较")
        rel.to_excel(w, sheet_name="去均值_标准差变化")
    print("\n已保存：", out)
