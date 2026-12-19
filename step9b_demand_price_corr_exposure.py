# -*- coding: utf-8 -*-
"""
第九步（修订版，任务 A4）：需求与价格相关时，用“买方敞口”最小方差套保作基准

与 step9 相同的回测，只改两个基准策略的期货手数：
  最小方差套保（OLS）：      q = 0，      手数 = x_MV(0) / L
  冬储 + 最小方差套保（规则）：q = Q_max，  手数 = x_MV(Q_max) / L
x_MV(q) = Cov(P·A_q, ΔG) / Var(ΔG)（见 step15），截断到 [0, 可行上限] 后取整。
模型本身不变（它在情景里已经用了相关需求）。
同时保留原版本（原规则 (D̄−q)β）的结果，方便对比。
运行时间：约 5–8 分钟。输出：数据/需求价格相关_买方敞口基准.xlsx
"""
import os
import time
import pandas as pd
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step8_rule_failure_oos as s8
import step9_demand_price_corr as s9
import step15_exposure_hedge as s15

BASE = dict(m.BASE)
SUB = 20170101


def backtest_rho_both(t0, p, rho):
    """一次求解模型，分别用原基准和新基准结算；返回两份结果"""
    H = p["H"]
    t1 = t0 + H
    sc = s6.make_scen(t0, p, method="hist")
    Rs = sc["P"] / sc["P0"] - 1
    mu, sd = Rs.mean(), Rs.std()
    rng = s9.np.random.default_rng(p["SEED"] + 7)
    sc["D"] = s9.corr_demand((Rs - mu) / sd, rho, p, rng)
    pol_old, h = s6.policies(sc, p)
    pol_new = dict(pol_old)
    targ = {}
    for k, q in [("mv", 0), ("storage_mv", p["Q_MAX"])]:
        x = s15.targets(sc, p, rho, q)[3]
        targ[k] = x / p["LOT"]
        pol_new[k] = (q, s15.lots(x, sc, p, q))
    zr = (s6.SPOT[t1] / sc["P0"] - 1 - mu) / sd
    rng2 = s9.np.random.default_rng(p["SEED"] + t0)
    D_real = s9.corr_demand(s9.np.full(s6.N_DEMAND, zr), rho, p, rng2)
    dG_real = s6.G[t1] - s6.G[t0]
    n_rolls = int(s6.ROLL[t0 + 1: t1 + 1].sum())
    budget = sc["P0"] * p["D_BAR"]
    out = {"old": [], "new": []}
    for tag, pol in [("old", pol_old), ("new", pol_new)]:
        for k, (q, n) in pol.items():
            cost = m.cost_vector(q, n, sc, p, P=s6.SPOT[t1], dG=dG_real, D=D_real, n_rolls=n_rolls).mean()
            out[tag].append(dict(决策日=s6.df["date"][t0], 策略=k, 冬储量_吨=round(q), 期货手数=n,
                                 目标手数=round(targ.get(k, float("nan")), 1) if tag == "new" else None,
                                 最小方差比率=round(h, 3), 超支_元每吨=(cost - budget) / p["D_BAR"]))
    return out


if __name__ == "__main__":
    t_start = time.time()
    rows, detail = [], []
    for rho in s9.RHOS:
        t = time.time()
        long = {"old": [], "new": []}
        for t0 in s6.decision_dates(BASE["H"], monthly=True):
            o = backtest_rho_both(t0, BASE, rho)
            long["old"] += o["old"]
            long["new"] += o["new"]
        for tag, lab in [("old", "原基准 (D̄−q)β"), ("new", "买方敞口基准 x_MV")]:
            lg = pd.DataFrame(long[tag])
            wide = lg.pivot(index="决策日", columns="策略", values="超支_元每吨")
            name = f"ρ = {rho:+.2f}"
            lg.insert(0, "设定", name)
            lg.insert(1, "基准版本", lab)
            detail.append(lg)
            for smp, w in [("2017 年起", wide[wide.index >= SUB]), ("全样本", wide)]:
                r = s8.evaluate(name, w, lg, smp)
                r["基准版本"] = lab
                rule = lg[(lg["策略"] == "storage_mv") & lg["决策日"].isin(w.index)]
                r["规则_平均执行手数"] = round(rule["期货手数"].mean(), 1)
                rows.append(r)
        print(f"ρ = {rho:+.2f} 完成（{time.time() - t:.0f} 秒）")

    res = pd.DataFrame(rows)
    cols = ["设定", "基准版本", "样本", "规则_平均执行手数",
            "本模型_平均", "本模型_最坏20%",
            "冬储 + 最小方差套保_平均", "冬储 + 最小方差套保_最坏20%",
            "最小方差套保（OLS）_平均", "最小方差套保（OLS）_最坏20%",
            "模型−规则_综合", "模型−规则_综合_CI95", "模型−规则_综合_p"]
    short = res[res["样本"] == "2017 年起"][cols]
    pd.set_option("display.width", 250)
    print("\n【简表：2017 年起】")
    print(short.to_string(index=False))
    out = os.path.join(m.DATA, "需求价格相关_买方敞口基准.xlsx")
    with pd.ExcelWriter(out) as w:
        short.to_excel(w, sheet_name="简表_2017起", index=False)
        res.to_excel(w, sheet_name="完整结果", index=False)
        pd.concat(detail).to_excel(w, sheet_name="逐期明细", index=False)
    print(f"\n全部完成！用时 {(time.time() - t_start) / 60:.1f} 分钟。结果已保存：{out}")
