# -*- coding: utf-8 -*-
"""
第十六步（任务 A5、A6）：目标手数与实际手数；整数手的影响

A5：表 2 的各基准同时报告“目标手数”（不受约束的理论手数）和“实际手数”（截断到可行范围后取整），
    保留原来按价格比率计算的规则 (D̄−q)β 作为单独对照；并统计 127 个月度决策中约束起作用的频率。
A6：把手数 n 放松为连续变量，求解连续松弛，与整数解比较目标值（平均成本 + λ·CVaR）和仓位。
    分别对正文的买方（D̄ = 10,000 吨）和一个小买方（D̄ = 200 吨，仓库 120 吨、保证金 6 万元，按比例缩小）计算。
输出（“数据”文件夹）：手数与整数松弛.xlsx
运行时间：约 3–5 分钟
"""
import os
import numpy as np
import pandas as pd
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step15_exposure_hedge as s15

P = dict(m.BASE)
SMALL = dict(P, D_BAR=200, Q_MAX=120, B_MARGIN=60_000)


def obj(q, n, sc, p):
    c = m.cost_vector(q, n, sc, p)
    return c.mean(), m.cvar(c, p["ALPHA"]), c.mean() + p["LAMBDA"] * m.cvar(c, p["ALPHA"])


def cash_lots(sc, p):
    return p["B_MARGIN"] / (p["M_RATE"] * sc["F0"] * p["LOT"])


def table2(sc, p):
    beta = s6.mv_ratio(sc)
    L, Db, Qm = p["LOT"], p["D_BAR"], p["Q_MAX"]
    x0 = s15.targets(sc, p, 0.0, 0)[3]
    xq = s15.targets(sc, p, 0.0, Qm)[3]
    nmax = m.max_lots(sc, p)
    q_opt, n_opt = m.solve(sc, p)
    q_free, n_free = m.solve(sc, dict(p, COVER_CAP=False))
    q_lp, n_lp = m.solve(sc, p, integer=False)
    rows = [
        ("No hedge", 0, 0, 0),
        ("Storage only", Qm, 0, 0),
        ("1:1 futures hedge", 0, Db / L, nmax),
        ("Minimum-variance hedge (buyer exposure)", 0, x0 / L, s15.lots(x0, sc, p, 0)),
        ("Storage + MV hedge, price ratio (original rule)", Qm, (Db - Qm) * beta / L,
         int(min(max(round((Db - Qm) * beta / L), 0), s15.n_cap(sc, p, Qm)))),
        ("Storage + MV hedge, buyer exposure (rule)", Qm, xq / L, s15.lots(xq, sc, p, Qm)),
        ("Model (with coverage cap)", q_opt, np.nan, n_opt),
        ("Model, continuous lots", q_lp, np.nan, n_lp),
        ("Model (no coverage cap)", q_free, np.nan, n_free),
    ]
    out = []
    for name, q, tgt, n in rows:
        e, cv, ob = obj(q, n, sc, p)
        out.append(dict(Strategy=name, Storage_t=round(q), Target_lots=None if np.isnan(tgt) else round(tgt, 1),
                        Executed_lots=round(n, 1), Expected_cost_m=round(e / 1e6, 2), CVaR_m=round(cv / 1e6, 2),
                        Objective_m=round(ob / 1e6, 3)))
    return pd.DataFrame(out), beta


def binding(p):
    rows = []
    for t0 in s6.decision_dates(p["H"], monthly=True):
        sc = s6.make_scen(t0, p)
        L, Db, Qm = p["LOT"], p["D_BAR"], p["Q_MAX"]
        cl = cash_lots(sc, p)
        x0 = s15.targets(sc, p, 0.0, 0)[3] / L
        xq = s15.targets(sc, p, 0.0, Qm)[3] / L
        rows.append(dict(决策日=s6.df["date"][t0], 保证金可买手数=cl,
                         一比一目标=Db / L, MV目标=x0, 规则目标=xq,
                         一比一受保证金限制=Db / L > cl, MV受保证金限制=x0 > cl,
                         规则受保证金限制=xq > cl, 规则受覆盖上限限制=xq > (Db - Qm) / L))
    return pd.DataFrame(rows)


def relax(p, label, dates):
    rows = []
    for t0 in dates:
        sc = s6.make_scen(t0, p)
        qi, ni = m.solve(sc, p)
        qc, nc = m.solve(sc, p, integer=False)
        oi, oc = obj(qi, ni, sc, p)[2], obj(qc, nc, sc, p)[2]
        rows.append(dict(买方=label, 决策日=s6.df["date"][t0], 整数_冬储=qi, 整数_手数=ni,
                         连续_冬储=qc, 连续_手数=nc, 目标值差_元每吨=(oi - oc) / p["D_BAR"],
                         目标值差_百分比=100 * (oi - oc) / oc))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t_end = len(s6.df) - 1
    sc = m.make_scenarios(s6.df, t_end, P)
    t2, beta = table2(sc, P)
    pd.set_option("display.width", 250)
    print(f"【表 2，基准决策日】beta = {beta:.3f}，保证金可买 {cash_lots(sc, P):.1f} 手")
    print(t2.to_string(index=False))
    t2s, _ = table2(m.make_scenarios(s6.df, t_end, SMALL), SMALL)
    print("\n【小买方，基准决策日】")
    print(t2s.to_string(index=False))

    b = binding(P)
    freq = b[[c for c in b.columns if "限制" in c]].sum()
    print(f"\n【127 个月度决策：约束起作用的次数】\n{freq.to_string()}")

    dates = s6.decision_dates(P["H"], monthly=True)
    r = pd.concat([relax(P, "正文买方 10,000 吨", dates), relax(SMALL, "小买方 200 吨", dates)])
    summ = r.groupby("买方").agg(决策数=("决策日", "size"),
                                平均目标值差_元每吨=("目标值差_元每吨", "mean"),
                                最大目标值差_元每吨=("目标值差_元每吨", "max"),
                                平均目标值差_百分比=("目标值差_百分比", "mean"),
                                冬储不同的次数=("整数_冬储", lambda s: 0)).round(4)
    for k, g in r.groupby("买方"):
        summ.loc[k, "冬储不同的次数"] = int((abs(g["整数_冬储"] - g["连续_冬储"]) > 1).sum())
        summ.loc[k, "平均手数差"] = round((g["连续_手数"] - g["整数_手数"]).abs().mean(), 2)
    print(f"\n【连续松弛 vs 整数】\n{summ.to_string()}")

    out = os.path.join(m.DATA, "手数与整数松弛.xlsx")
    with pd.ExcelWriter(out) as w:
        t2.to_excel(w, sheet_name="表2_基准", index=False)
        t2s.to_excel(w, sheet_name="表2_小买方", index=False)
        b.to_excel(w, sheet_name="约束起作用_逐期", index=False)
        summ.to_excel(w, sheet_name="整数松弛_汇总")
        r.to_excel(w, sheet_name="整数松弛_逐期", index=False)
    print("已保存：", out)
