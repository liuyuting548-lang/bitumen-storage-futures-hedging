# -*- coding: utf-8 -*-
"""
第二十二步（第三阶段：回测重构，任务 B1、B2、B3 和统一去均值）

按 Ewald 2026 年 12 月回信的决定重做样本外回测：
1. 主要损失改为相对预算的超支 L = C − P0·D（D 为实际需求），总成本 C 作为辅助指标。
   模型在情景中最小化 E[L] + λ·CVaR95(L)；最小方差套保对 X_q − P0·D 计算
   （需求与价格无关时，P0·D 项与期货收益不相关，公式与 step15 相同）。
2. 共同现金预算为基准设定：P0·q + (m + r)·F0·L·n ≤ K，r = 0.30 为追加保证金储备。
   预算用 θ = K /（2017 年起决策日现货均价 × D̄）表示，θ = 0.29、0.59、0.88、1.18。
   原来的分账户设定（冬储不占预算，保证金 300 万元）作为稳健性检验。
3. 尾部风险的口径与模型一致：每个决策日保留 2,000 个共同的需求抽样，在全部“决策日 × 需求”结果上
   计算 95% CVaR（不再先对需求取平均，避免 Jensen 不等式造成的低估）。
   原来的“按决策日平均后最坏 20%”作为辅助指标。
4. 显著性：按决策日成对的移动块 bootstrap，每次重算整个统计量；块长 6 个月和 12 个月。
5. 情景统一用乘法去均值（(1+R)/mean(1+R) − 1），保证所有情景价格为正；期货用 step19 的合约级重建序列。

策略（都满足同一约束）：不套保、只冬储、1:1 期货、最小方差期货、先存满规则、全覆盖规则（枚举）、模型。

运行：python3 step22_backtest_redesign.py          依次运行全部 5 种设定并汇总（约 15–25 分钟）
      python3 step22_backtest_redesign.py run K2    只运行一种设定（K1–K4 为共同预算，SEP 为分账户）
      python3 step22_backtest_redesign.py summary   只汇总已保存的结果
输出（“数据”文件夹）：回测重构_结果.xlsx；中间结果 回测重构_<设定>.npz
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import highspy
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step12b_capital_budget_enum as s12
import step15_exposure_hedge as s15

P = dict(m.BASE)
H, LAM, ALPHA, R_RES = P["H"], P["LAMBDA"], P["ALPHA"], 0.30
M_DEMAND, NBOOT, SUB = 2000, 1000, 20170101
STRATS = ["nohedge", "storage", "naive", "mv", "rule", "rule2", "model"]
NAMES = {"nohedge": "不套保", "storage": "只冬储", "naive": "1:1 期货", "mv": "最小方差期货",
         "rule": "先存满规则", "rule2": "全覆盖规则（枚举）", "model": "模型"}
THETAS = {"K1": 0.29, "K2": 0.59, "K3": 0.88, "K4": 1.18}

# ---------- 数据：现货 + 合约级重建的期货序列（step19） ----------
DF = m.load_data()
_r = pd.read_csv(os.path.join(m.DATA, "滚动期货_合约级重建.csv"), dtype={"date": str})
assert (_r["date"].to_numpy() == DF["date"].astype(str).to_numpy()).all()
SPOT = DF["spot_price"].to_numpy(float)
G, F = _r["G_new"].to_numpy(float), _r["F_new"].to_numpy(float)
ROLL = _r["roll_after_close"].to_numpy(int)
DATES = s6.decision_dates(H, monthly=True)
P0_BAR = SPOT[[t for t in DATES if int(DF["date"][t]) >= SUB]].mean()


def scenarios(t0, p):
    """历史模拟 + 乘法去均值（价格恒为正）"""
    s, g, f = SPOT[: t0 + 1], G[: t0 + 1], F[: t0 + 1]
    Rs = s[H:] / s[:-H] - 1
    Rg = (g[H:] - g[:-H]) / f[:-H]
    Rs, Rg = (1 + Rs) / (1 + Rs).mean() - 1, (1 + Rg) / (1 + Rg).mean() - 1
    P0, F0 = SPOT[t0], F[t0]
    rng = np.random.default_rng(p["SEED"])
    D = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(len(Rs))))
    return dict(P0=P0, F0=F0, P=P0 * (1 + Rs), dG=F0 * Rg, D=D)


def solve(sc, p, mode, K=None):
    """均值-CVaR MILP，损失 L = C − P0·D。mode = "common"（共同预算 K）或 "separate"（保证金 B）"""
    Pp, dG, D = sc["P"], sc["dG"], sc["D"]
    S = len(Pp)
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
    if mode == "common":
        h.addConstr(sc["P0"] * q + (p["M_RATE"] + R_RES) * sc["F0"] * p["LOT"] * n <= K)
    else:
        h.addConstr(p["M_RATE"] * sc["F0"] * p["LOT"] * n <= p["B_MARGIN"])
    h.addConstr(p["LOT"] * n <= p["D_BAR"])
    h.addConstr(q + p["LOT"] * n <= p["D_BAR"])
    expected = 0
    for s in range(S):
        loss = ((sc["P0"] + p["H_COST"]) * q + Pp[s] * y[s] - p["V_SALVAGE"] * Pp[s] * z[s]
                - p["LOT"] * dG[s] * n + p["C_FEE"] * n - sc["P0"] * D[s])
        h.addConstr(q + y[s] - z[s] == D[s])
        h.addConstr(u[s] - loss + eta >= 0)
        expected = expected + loss * (1.0 / S)
    h.minimize(expected + p["LAMBDA"] * (eta + (1.0 / ((1 - p["ALPHA"]) * S)) * sum(u)))
    return h.val(q), round(h.val(n))


def x_mv(sc, p, q, rho=0.0):
    """最小方差期货吨数，对象为 X_q − P0·D（买方敞口减预算）"""
    Rs = sc["P"] / sc["P0"] - 1
    z = (Rs - Rs.mean()) / Rs.std()
    Dd = s15.demand_draws(z, rho, p, np.random.default_rng(p["SEED"] + 11))
    A = np.maximum(Dd - q, 0) - p["V_SALVAGE"] * np.maximum(q - Dd, 0)
    X = sc["P"] * A.mean(axis=1) - sc["P0"] * Dd.mean(axis=1)
    return np.cov(X, sc["dG"])[0, 1] / np.var(sc["dG"], ddof=1)


def policies(sc, p, setting):
    L, Db, Q, P0 = p["LOT"], p["D_BAR"], p["Q_MAX"], sc["P0"]
    if setting == "SEP":                                     # 分账户：冬储不占预算，保证金 B
        cap = lambda q: int(min(p["B_MARGIN"] / (p["M_RATE"] * sc["F0"] * L), (Db - q) / L))
        lots = lambda x, q: int(min(max(np.floor(x / L + 1e-9), 0), cap(q)))
        return {"nohedge": (0.0, 0), "storage": (Q, 0), "naive": (0.0, cap(0)),
                "mv": (0.0, lots(x_mv(sc, p, 0), 0)), "rule": (Q, lots(x_mv(sc, p, Q), Q)),
                "rule2": (Q, cap(Q)), "model": solve(sc, p, "separate")}
    K = THETAS[setting] * P0_BAR * Db
    b = (p["M_RATE"] + R_RES) * sc["F0"]
    q_st = min(Q, K / P0)
    return {"nohedge": (0.0, 0), "storage": (q_st, 0),
            "naive": (0.0, s12.capped_lots(Db, 0.0, K, b, Db, L)),
            "mv": (0.0, s12.capped_lots(x_mv(sc, p, 0), 0.0, K, b, Db, L)),
            "rule": (q_st, s12.capped_lots(x_mv(sc, p, q_st), q_st, K - P0 * q_st, b, Db, L)),
            "rule2": s12.enum_rule(P0, b, K, Q, Db, L),
            "model": solve(sc, p, "common", K)}


def run_setting(setting, p=P):
    """对一种设定跑全部月度决策；保存每个决策日 × 2,000 个需求抽样的超支（元/吨）"""
    t_start = time.time()
    loss = {k: np.empty((len(DATES), M_DEMAND)) for k in STRATS}
    cost = {k: np.empty(len(DATES)) for k in STRATS}
    pos = {k: np.empty((len(DATES), 2)) for k in STRATS}
    for i, t0 in enumerate(DATES):
        t1 = t0 + H
        sc = scenarios(t0, p)
        pol = policies(sc, p, setting)
        rng = np.random.default_rng(p["SEED"] + t0)
        D_real = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(M_DEMAND)))
        n_rolls = int(ROLL[t0:t1].sum())
        for k, (q, n) in pol.items():
            c = m.cost_vector(q, n, sc, p, P=SPOT[t1], dG=G[t1] - G[t0], D=D_real, n_rolls=n_rolls)
            loss[k][i] = (c - sc["P0"] * D_real) / p["D_BAR"]
            cost[k][i] = c.mean() / p["D_BAR"]
            pos[k][i] = (q, n)
        if (i + 1) % 20 == 0:
            print(f"  {setting}：{i + 1}/{len(DATES)} 个决策日（{time.time() - t_start:.0f} 秒）")
    np.savez_compressed(os.path.join(m.DATA, f"回测重构_{setting}.npz"),
                        dates=np.array([int(DF['date'][t]) for t in DATES]),
                        **{f"loss_{k}": v for k, v in loss.items()},
                        **{f"cost_{k}": v for k, v in cost.items()},
                        **{f"pos_{k}": v for k, v in pos.items()})
    print(f"{setting} 完成（{(time.time() - t_start) / 60:.1f} 分钟）")


# ---------- 指标与 bootstrap ----------
def cvar(x, a=ALPHA):
    k = int(np.ceil(len(x) * (1 - a)))
    return np.partition(x, len(x) - k)[len(x) - k:].mean()


def metrics(Lmat):
    flat = Lmat.ravel()
    by_date = Lmat.mean(axis=1)
    worst20 = np.sort(by_date)[-int(np.ceil(0.2 * len(by_date))):].mean()
    cv = cvar(flat)
    return dict(平均超支=flat.mean(), 标准差=flat.std(ddof=1), CVaR95=cv, 目标值_均值加CVaR=flat.mean() + LAM * cv,
                辅助_决策日平均后最坏20=worst20)


def bootstrap(loss, block, rng):
    """按决策日成对的移动块 bootstrap：每次对所有策略用同一组日期，重算均值、CVaR95、目标值"""
    T = next(iter(loss.values())).shape[0]
    nb = int(np.ceil(T / block))
    out = {k: np.empty((NBOOT, 3)) for k in loss}
    for i in range(NBOOT):
        idx = (rng.integers(0, T - block + 1, nb)[:, None] + np.arange(block)).ravel()[:T]
        for k, Lm in loss.items():
            flat = Lm[idx].ravel()
            cv = cvar(flat)
            out[k][i] = [flat.mean(), cv, flat.mean() + LAM * cv]
    return out


def summarise():
    pd.set_option("display.width", 250)
    rows, tests, posr = [], [], []
    settings = [s for s in ["K1", "K2", "K3", "K4", "SEP"] if os.path.exists(os.path.join(m.DATA, f"回测重构_{s}.npz"))]
    for setting in settings:
        z = np.load(os.path.join(m.DATA, f"回测重构_{setting}.npz"))
        dates = z["dates"]
        lab = f"共同预算 θ={THETAS[setting]}" if setting in THETAS else "分账户（稳健性）"
        for sample, sel in [("2017 年起", dates >= SUB), ("全样本", np.ones(len(dates), bool))]:
            loss = {k: z[f"loss_{k}"][sel] for k in STRATS}
            for k in STRATS:
                r = dict(设定=lab, 样本=sample, 策略=NAMES[k], **{a: round(v, 1) for a, v in metrics(loss[k]).items()},
                         辅助_平均总成本=round(z[f"cost_{k}"][sel].mean(), 1))
                rows.append(r)
                if sample == "2017 年起":
                    pq = z[f"pos_{k}"][sel]
                    posr.append(dict(设定=lab, 策略=NAMES[k], 平均冬储_吨=round(pq[:, 0].mean()),
                                     平均手数=round(pq[:, 1].mean(), 1),
                                     平均锁定_吨=round((pq[:, 0] + 10 * pq[:, 1]).mean())))
            if sample != "2017 年起":
                continue
            obs = {k: metrics(loss[k]) for k in STRATS}
            for block in [6, 12]:
                bs = bootstrap(loss, block, np.random.default_rng(2026))
                for k in STRATS:
                    if k == "model":
                        continue
                    d = bs["model"] - bs[k]
                    for j, stat in enumerate(["平均超支", "CVaR95", "目标值_均值加CVaR"]):
                        o = obs["model"][stat] - obs[k][stat]
                        lo, hi = np.percentile(d[:, j], [2.5, 97.5])
                        p_val = np.mean(d[:, j] - d[:, j].mean() <= o)   # H0：模型不比基准好
                        tests.append(dict(设定=lab, 块长_月=block, 对比基准=NAMES[k], 统计量=stat,
                                          模型减基准=round(o, 1), CI95=f"[{lo:.1f}, {hi:.1f}]", 单侧p=round(p_val, 4)))
    res, tst, ps = pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(posr)
    show = res[res["样本"] == "2017 年起"].drop(columns="样本")
    print("\n【1. 样本外结果（2017 年起，元/吨；CVaR95 在“决策日 × 需求”上计算）】")
    print(show.to_string(index=False))
    print("\n【2. 平均仓位（2017 年起）】")
    print(ps.to_string(index=False))
    key = tst[(tst["块长_月"] == 6) & (tst["统计量"] == "目标值_均值加CVaR")]
    print("\n【3. 模型 − 基准：目标值（均值 + CVaR95），块长 6 个月】")
    print(key.drop(columns=["块长_月", "统计量"]).to_string(index=False))
    out = os.path.join(m.DATA, "回测重构_结果.xlsx")
    with pd.ExcelWriter(out) as w:
        show.to_excel(w, sheet_name="结果_2017起", index=False)
        res.to_excel(w, sheet_name="结果_全部", index=False)
        ps.to_excel(w, sheet_name="平均仓位", index=False)
        tst.to_excel(w, sheet_name="bootstrap检验", index=False)
    print("\n已保存：", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "run":
        for s in args[1:]:
            run_setting(s)
    elif args and args[0] == "summary":
        summarise()
    else:
        for s in ["K1", "K2", "K3", "K4", "SEP"]:
            run_setting(s)
        summarise()
