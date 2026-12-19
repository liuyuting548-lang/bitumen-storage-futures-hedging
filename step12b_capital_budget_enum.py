# -*- coding: utf-8 -*-
"""
第十二步（修订版，任务 A7）：总资金约束下的基准策略修正

回应 Ewald 修改意见第 4 页。三处修改：
1. “全覆盖规则”改用精确的整数枚举规则：对 n = 0, …, floor(min(D̄/L, K/(bL)))，
   取 q_n = min(Q, D̄ − Ln, (K − bLn)/P0)，选 (q_n + Ln, q_n) 按字典序最大的组合
   （覆盖吨数最多；相同时优先冬储）。b = (m + r)·F0 为每吨期货占用的资金（含追加保证金储备）。
2. “先存满”规则和“只做期货”规则改用买方敞口最小方差手数 x_MV(q)（step15），
   并截断到 [0, 资金可买手数] 和覆盖上限 (D̄ − q)/L 之内，向下取整（不会超出资金）。
3. 每个决策点检查所有策略都满足资金、仓容和覆盖上限；另做六种边界测试。
原代码的做法（诊断见 original_rule2_diagnostics）：
   q2 = clip((K − c·D̄)/(P0 − c), 0, min(Q, K/P0))，c = b·β；n2 = min(round(β(D̄ − q2)/L), 剩余资金可买手数)。
   即公式算出负数时截断为 0，再按剩余资金封顶手数；手数用四舍五入。
运行：本文件只做边界测试和原代码诊断（约 1 分钟）；完整的表 8 和图 8 由 step13b 生成。
"""
import numpy as np
import pandas as pd
import highspy
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step15_exposure_hedge as s15

SUB = 20170101
RESERVE = 0.30
FIRM = dict(m.BASE, D_BAR=50_000, Q_MAX=30_000)
BUDGETS = [50_000_000, 100_000_000, 150_000_000, 200_000_000]
NAMES = {"nohedge": "不套保", "storage": "只冬储", "mv": "只做期货（买方敞口最小方差）",
         "rule": "先存满规则", "rule2": "全覆盖规则（枚举）", "model": "本模型（总资金约束）"}
EPS = 1e-6


def fut_cap_per_lot(sc, p):
    return (p["M_RATE"] + RESERVE) * sc["F0"] * p["LOT"]


def solve_capital(sc, p, K):
    """均值-CVaR MILP，总资金约束：P0·q + (m+r)·F0·L·n ≤ K（与 step12 相同）"""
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
    h.addConstr(sc["P0"] * q + fut_cap_per_lot(sc, p) * n <= K)
    h.addConstr(q + p["LOT"] * n <= p["D_BAR"])
    expected = 0
    for s in range(S):
        c = ((sc["P0"] + p["H_COST"]) * q + P[s] * y[s] - p["V_SALVAGE"] * P[s] * z[s]
             - p["LOT"] * dG[s] * n + p["C_FEE"] * n)
        h.addConstr(q + y[s] - z[s] == D[s])
        h.addConstr(u[s] - c + eta >= 0)
        expected = expected + c * (1.0 / S)
    h.minimize(expected + p["LAMBDA"] * (eta + (1.0 / ((1 - p["ALPHA"]) * S)) * sum(u)))
    return h.val(q), round(h.val(n))


# ---------------- 规则 ----------------
def enum_rule(P0, b, K, Q, Dbar, L):
    """Ewald 的精确整数规则：覆盖吨数 q + Ln 最大，相同时冬储优先。b = 每吨期货占用资金"""
    Q = min(Q, Dbar)
    if K <= 0:
        return 0.0, 0
    n_max = int(np.floor(min(Dbar / L, K / (b * L)) + EPS))
    n = np.arange(n_max + 1)
    q = np.minimum.reduce([np.full(n.shape, float(Q)), Dbar - L * n, (K - b * L * n) / P0])
    q = np.maximum(q, 0.0)
    cov = q + L * n
    best = np.lexsort((q, np.round(cov, 6)))[-1]          # 先比覆盖，再比冬储
    return float(q[best]), int(n[best])


def capped_lots(x_tonnes, q, cash_left, b, Dbar, L):
    """目标吨数 → 手数：截断到 [0, 资金可买, 覆盖上限]，向下取整"""
    cap = min(max(cash_left, 0) / (b * L), (Dbar - q) / L)
    return int(np.floor(max(0.0, min(x_tonnes / L, cap)) + EPS))


def policies_capital(sc, p, K):
    b = fut_cap_per_lot(sc, p) / p["LOT"]
    L, Db, Q, P0 = p["LOT"], p["D_BAR"], p["Q_MAX"], sc["P0"]
    q_st = min(Q, K / P0)
    x0 = s15.targets(sc, p, 0.0, 0)[3]
    xq = s15.targets(sc, p, 0.0, q_st)[3]
    pol = {
        "rule2": enum_rule(P0, b, K, Q, Db, L),
        "nohedge": (0.0, 0),
        "storage": (q_st, 0),
        "mv": (0.0, capped_lots(x0, 0.0, K, b, Db, L)),
        "rule": (q_st, capped_lots(xq, q_st, K - P0 * q_st, b, Db, L)),
        "model": solve_capital(sc, p, K),
    }
    for k, (q, n) in pol.items():                             # 可行性检查
        assert P0 * q + b * L * n <= K * (1 + 1e-9) + 1e-3, (k, q, n)
        assert q <= Q + 1e-6 and q + L * n <= Db + 1e-6 and n >= 0 and q >= -1e-9, (k, q, n)
    return pol, s6.mv_ratio(sc)


def original_rule2(sc, p, K):
    """原 step12 的全覆盖规则（用于诊断）"""
    hr = s6.mv_ratio(sc)
    cap_lot = fut_cap_per_lot(sc, p)
    c = cap_lot / p["LOT"] * hr
    raw = (K - c * p["D_BAR"]) / (sc["P0"] - c) if sc["P0"] > c else p["Q_MAX"]
    q2 = float(np.clip(raw, 0, min(p["Q_MAX"], K / sc["P0"])))
    n_round = int(round(hr * (p["D_BAR"] - q2) / p["LOT"]))
    n2 = min(n_round, int(max(K - sc["P0"] * q2, 0) // cap_lot))
    return dict(raw_q=raw, q=q2, n=max(n2, 0), hr=hr,
                cover_violation=q2 + p["LOT"] * max(n2, 0) > p["D_BAR"] + 1e-6)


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


def edge_tests():
    D, Q, L = 50_000, 30_000, 10
    cases = [
        ("零资金", 3500, 1500, 0),
        ("资金不够一手", 3500, 1500, 1500 * L - 1),
        ("资金刚好够全部用期货覆盖", 3500, 1500, 1500 * D),
        ("资金充足，仓库存满", 3500, 1500, 3500 * Q + 1500 * (D - Q)),
        ("现货比期货占钱少（P0 < b）", 1000, 1500, 30_000_000),
        ("Ewald 的例子：P0=3500，K=5000 万", 3500, 1500, 50_000_000),
    ]
    rows = []
    for name, P0, b, K in cases:
        q, n = enum_rule(P0, b, K, Q, D, L)
        rows.append(dict(情形=name, P0=P0, 每吨期货占用=b, 资金K=K, 冬储_吨=round(q, 1), 手数=n,
                         覆盖_吨=round(q + L * n, 1), 占用资金=round(P0 * q + b * L * n),
                         可行=P0 * q + b * L * n <= K + 1e-6 and q + L * n <= D + 1e-6 and q <= Q + 1e-6))
    # 比率大于 1：先存满规则不得超出覆盖上限
    q = Q
    n = capped_lots(1.2 * (D - Q), q, 1e12, 1500, D, L)
    rows.append(dict(情形="套保比率 1.2 > 1（先存满规则）", P0=3500, 每吨期货占用=1500, 资金K=1e12,
                     冬储_吨=q, 手数=n, 覆盖_吨=q + L * n, 占用资金=None, 可行=q + L * n <= D))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print("【边界测试：全覆盖枚举规则】")
    print(edge_tests().to_string(index=False))
    rows = []
    for K in BUDGETS:
        for t0 in s6.decision_dates(FIRM["H"], monthly=True):
            sc = s6.make_scen(t0, FIRM)
            o = original_rule2(sc, FIRM, K)
            q, n = enum_rule(sc["P0"], fut_cap_per_lot(sc, FIRM) / FIRM["LOT"], K, FIRM["Q_MAX"], FIRM["D_BAR"], FIRM["LOT"])
            rows.append(dict(K亿=K / 1e8, 决策日=s6.df["date"][t0], 原公式q=o["raw_q"], 原q=o["q"], 原n=o["n"],
                             原覆盖=o["q"] + 10 * o["n"], 原违反覆盖上限=o["cover_violation"], 新q=q, 新n=n, 新覆盖=q + 10 * n))
    d = pd.DataFrame(rows)
    g = d.groupby("K亿").agg(决策数=("决策日", "size"), 原公式为负次数=("原公式q", lambda x: int((x < 0).sum())),
                            原违反覆盖上限次数=("原违反覆盖上限", "sum"), 原平均冬储=("原q", "mean"), 新平均冬储=("新q", "mean"),
                            原平均覆盖=("原覆盖", "mean"), 新平均覆盖=("新覆盖", "mean")).round(0)
    print("\n【原代码全覆盖规则诊断（r = 0.30）】")
    print(g.to_string())
    d.to_csv(m.DATA + "/全覆盖规则_原代码诊断.csv", index=False, encoding="utf-8-sig")
