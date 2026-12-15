# -*- coding: utf-8 -*-
"""
第十二步：总资金约束下的冬储与套保（企业视角：同样一笔钱，怎么分配效果最好？）

正文模型里，保证金预算只约束期货，冬储买货不占这笔钱，所以“存满仓库”总能做到。
现实中企业冬季的资金是一个总盘子：
  冬储：要一次性付清货款，每吨占用资金 = 决策日现货价 P0
  期货：只交保证金，但持有期间可能追加保证金，需要预留储备
        每吨占用资金 = (保证金比例 m + 追加保证金储备比例 r) × 期货价 F0
        r = 0.30 来自 step10：规则策略追加需求的 95% 分位约为合约价值的 30%
总资金约束：P0 × q + (m + r) × F0 × 10 × n ≤ K
资金紧的时候，“先存满仓库再套保”会把钱几乎全花在冬储上，剩下的需求没钱对冲；
优化模型则在同一约束下权衡“冬储（无基差风险，但占钱多）”和“期货（占钱少，但有基差风险）”。

企业设定：年用量 5 万吨，仓库容量 3 万吨，冬季可用资金 K = 0.5 / 1 / 1.5 / 2 亿元。
比较的策略（都满足同一资金约束）：
  nohedge      不套保：资金不动，旺季再买
  storage      只冬储：在仓容和资金允许的范围内尽量多存
  mv           只做期货：按最小方差比率对冲全部用量，资金不够就按资金上限
  rule         传统规则：先存满（仓容或资金先到为止），剩余资金按最小方差比率买期货
  rule2        全覆盖规则：先保证全部用量都被对冲（期货占钱少），再用剩余资金把尽量多的期货换成冬储
               即在 P0·q + c·hr·(D̄−q) ≤ K 下让 q 尽量大（c = 每吨期货占用资金，hr = 最小方差比率）
  model        本模型：均值-CVaR，约束换成总资金约束
回测与 step6 相同：2015 年 12 月起每月一次决策、半年后真实价格结算；主口径为 2017 年起。
金额按 5 万吨换算：每吨 1 元 = 5 万元。

运行方法：在“终端”里进入“代码”文件夹，运行 python3 step12_capital_budget.py
（需要与 model_core.py、step6、step8 放在同一文件夹）
运行时间：约 5–8 分钟
输出（“数据”文件夹）：总资金约束_对比结果.xlsx
"""
import os
import time
import numpy as np
import pandas as pd
import highspy
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step8_rule_failure_oos as s8

SUB = 20170101
RESERVE = 0.30
FIRM = dict(m.BASE, D_BAR=50_000, Q_MAX=30_000)
BUDGETS = [50_000_000, 100_000_000, 150_000_000, 200_000_000]
SCALE = FIRM["D_BAR"] / 1e4          # 每吨 1 元 = 5 万元
NAMES = {"nohedge": "不套保", "storage": "只冬储", "mv": "只做期货（最小方差）",
         "rule": "传统规则（先存满再套保）", "rule2": "全覆盖规则（先对冲全部再换冬储）", "model": "本模型（总资金约束）"}


def fut_cap_per_lot(sc, p):
    return (p["M_RATE"] + RESERVE) * sc["F0"] * p["LOT"]


def solve_capital(sc, p, K):
    """均值-CVaR MILP，总资金约束：P0·q + (m+r)·F0·L·n ≤ K"""
    P, dG, D = sc["P"], sc["dG"], sc["D"]
    S = len(P)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", 120.0)
    q = h.addVariable(lb=0, ub=p["Q_MAX"])
    n = h.addIntegral(lb=0)
    eta = h.addVariable(lb=-highspy.kHighsInf)
    y = [h.addVariable(lb=0) for _ in range(S)]
    z = [h.addVariable(lb=0) for _ in range(S)]
    u = [h.addVariable(lb=0) for _ in range(S)]
    h.addConstr(sc["P0"] * q + fut_cap_per_lot(sc, p) * n <= K)       # 总资金约束
    h.addConstr(q + p["LOT"] * n <= p["D_BAR"])                          # 覆盖上限
    expected = 0
    for s in range(S):
        c = ((sc["P0"] + p["H_COST"]) * q + P[s] * y[s] - p["V_SALVAGE"] * P[s] * z[s]
             - p["LOT"] * dG[s] * n + p["C_FEE"] * n)
        h.addConstr(q + y[s] - z[s] == D[s])
        h.addConstr(u[s] - c + eta >= 0)
        expected = expected + c * (1.0 / S)
    h.minimize(expected + p["LAMBDA"] * (eta + (1.0 / ((1 - p["ALPHA"]) * S)) * sum(u)))
    return h.val(q), round(h.val(n))


def policies_capital(sc, p, K):
    hr = s6.mv_ratio(sc)
    cap_lot = fut_cap_per_lot(sc, p)
    lots_by_cash = lambda cash: int(max(cash, 0) // cap_lot)
    q_st = min(p["Q_MAX"], K / sc["P0"])
    n_mv = min(int(round(hr * p["D_BAR"] / p["LOT"])), lots_by_cash(K))
    n_rule = min(int(round(hr * (p["D_BAR"] - q_st) / p["LOT"])), lots_by_cash(K - sc["P0"] * q_st))
    c = cap_lot / p["LOT"] * hr                      # 每吨用量用期货对冲时占用的资金
    q2 = (K - c * p["D_BAR"]) / (sc["P0"] - c) if sc["P0"] > c else p["Q_MAX"]
    q2 = float(np.clip(q2, 0, min(p["Q_MAX"], K / sc["P0"])))
    n2 = min(int(round(hr * (p["D_BAR"] - q2) / p["LOT"])), lots_by_cash(K - sc["P0"] * q2))
    return {
        "rule2": (q2, max(n2, 0)),
        "nohedge": (0, 0),
        "storage": (q_st, 0),
        "mv": (0, max(n_mv, 0)),
        "rule": (q_st, max(n_rule, 0)),
        "model": solve_capital(sc, p, K),
    }, hr


def run_budget(K):
    p = FIRM
    rows = []
    for t0 in s6.decision_dates(p["H"], monthly=True):
        t1 = t0 + p["H"]
        sc = s6.make_scen(t0, p, method="hist")
        pol, hr = policies_capital(sc, p, K)
        dG_real = s6.G[t1] - s6.G[t0]
        n_rolls = int(s6.ROLL[t0 + 1: t1 + 1].sum())
        rng = np.random.default_rng(p["SEED"] + t0)
        D_real = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(s6.N_DEMAND)))
        budget = sc["P0"] * p["D_BAR"]
        for k, (q, n) in pol.items():
            cost = m.cost_vector(q, n, sc, p, P=s6.SPOT[t1], dG=dG_real, D=D_real, n_rolls=n_rolls).mean()
            used = sc["P0"] * q + fut_cap_per_lot(sc, p) * n
            rows.append(dict(决策日=s6.df["date"][t0], 策略=k, 冬储量_吨=round(q), 期货手数=n,
                             锁定吨数=round(q + p["LOT"] * n), 占用资金_万元=used / 1e4,
                             超支_元每吨=(cost - budget) / p["D_BAR"]))
    long = pd.DataFrame(rows)
    return long.pivot(index="决策日", columns="策略", values="超支_元每吨"), long


def tail(x):
    return s6.tail(np.asarray(x))


if __name__ == "__main__":
    t_start = time.time()
    summ, tests, detail = [], [], []
    rng = np.random.default_rng(2026)
    for K in BUDGETS:
        t = time.time()
        wide, long = run_budget(K)
        lab = f"{K / 1e8:g} 亿元"
        long.insert(0, "冬季资金", lab)
        detail.append(long)
        ws = wide[wide.index >= SUB]
        ls = long[long["决策日"] >= SUB]
        for k in NAMES:
            x = ws[k].to_numpy()
            g = ls[ls["策略"] == k]
            summ.append({"冬季资金": lab, "策略": NAMES[k],
                         "平均冬储_吨": round(g["冬储量_吨"].mean()), "平均期货_手": round(g["期货手数"].mean()),
                         "平均锁定_吨": round(g["锁定吨数"].mean()), "平均占用资金_万元": round(g["占用资金_万元"].mean()),
                         "平均超支_万元": round(x.mean() * SCALE), "最坏20%超支_万元": round(tail(x) * SCALE),
                         "综合_万元": round((x.mean() + tail(x)) * SCALE)})
        # 显著性：模型 vs 传统规则、模型 vs 只做期货
        for b in ["rule", "rule2", "mv"]:
            obs, lo, hi, pv = s8.boot_model_vs_rule(ws["model"].to_numpy(), ws[b].to_numpy(), rng)
            tests.append({"冬季资金": lab, "对比": f"本模型 − {NAMES[b]}",
                          "平均差_万元": round(obs[0] * SCALE), "最坏20%差_万元": round(obs[1] * SCALE),
                          "综合差_万元": round(obs[2] * SCALE),
                          "综合差_CI95_万元": f"[{lo[2] * SCALE:.0f}, {hi[2] * SCALE:.0f}]", "单侧p值": round(pv[2], 4)})
        s = pd.DataFrame(summ)
        print(f"\n冬季资金 {lab}（{time.time() - t:.0f} 秒），2017 年起，金额按 5 万吨：", flush=True)
        print(s[s["冬季资金"] == lab].drop(columns="冬季资金").to_string(index=False), flush=True)
        print(pd.DataFrame(tests)[lambda d: d["冬季资金"] == lab].drop(columns="冬季资金").to_string(index=False), flush=True)

    summ, tests = pd.DataFrame(summ), pd.DataFrame(tests)
    out = os.path.join(m.DATA, "总资金约束_对比结果.xlsx")
    with pd.ExcelWriter(out) as w:
        summ.to_excel(w, sheet_name="汇总_2017起", index=False)
        tests.to_excel(w, sheet_name="显著性检验", index=False)
        pd.concat(detail).to_excel(w, sheet_name="逐期明细", index=False)
    print(f"\n全部完成！用时 {(time.time() - t_start) / 60:.1f} 分钟。结果已保存：{out}")
