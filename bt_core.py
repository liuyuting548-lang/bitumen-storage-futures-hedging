# -*- coding: utf-8 -*-
"""
bt_core.py —— 第四轮修订（Draft v0.4）共用的回测引擎

与 step22 的回测逻辑相同（同样的情景、需求抽样、成本函数和策略），但把以下设定做成可调参数，
供 step29–step33 的稳健性检验调用。默认参数下，结果与 step22 完全一致（运行 bt_core.py 自检）。

可调参数（放在参数字典 p 里）：
  H          持有期（交易日）
  H_COST     持有成本（元/吨）。RF > 0 时，H_COST 只表示实物成本（仓储、加热、损耗）
  RF         年化资金成本。> 0 时，冬储按 RF·P0·H/250、期货按 RF·(m + r)·F0·H/250 计资金成本
  R_RES      保证金储备比例 r（可以是数，也可以是 {决策日序号: r} 的字典，用于事前储备）
  FEE_ROLLS  优化时计入的预期换月次数（手续费按 c·(1 + FEE_ROLLS)）
  SLIP       样本外每次换月的滑点（元/吨，按期货吨数计）
  DIST       需求分布：normal / lognormal / leftskew / suspend / nofloor
  RHO        需求与现货收益的相关系数
  SCEN_M     每个价格情景配几个需求抽样
  SCEN_SEED  情景需求的随机种子；EVAL_SEED  样本外需求的随机种子（再加决策日序号）
  WINDOW     只用最近 WINDOW 个持有期窗口生成情景（None = 全部历史）
  COV_MIN    模型的覆盖率下限（占计划需求的比例；资金不足时自动降到资金允许的最大覆盖）
  LIQ        none（默认：总能补足追加保证金）/ full（独立划拨的储备 r·F0·L·n 用完时当天按结算价全部平仓）
             / flex（共同预算中所有未使用的资金 K − P0·q − m·F0·L·n 都可用于追加保证金，用完才平仓）
  DRIFT_KEEP 情景中保留的历史平均收益比例：0 = 零漂移（默认），1 = 历史漂移，0.5 = 向零缩减一半
  V_SALVAGE、Q_MAX 等其余参数同 model_core.BASE
"""
import os
import numpy as np
import pandas as pd
import model_core as m
import step22_backtest_redesign as s22
import step24c_threshold_multidraw as s24c
import step12b_capital_budget_enum as s12

BASEP = dict(s22.P, R_RES=0.30, RF=0.0, FEE_ROLLS=0.0, SLIP=0.0, DIST="normal", RHO=0.0, SCEN_M=1,
             SCEN_SEED=None, EVAL_SEED=None, WINDOW=None, COV_MIN=None, LIQ="none",
             DRIFT_KEEP=0.0)
STRATS = ["nohedge", "storage", "naive", "mv", "rule", "rule2", "model", "cvarfut"]
NAMES = dict(s22.NAMES, cvarfut="CVaR 最优纯期货")
DATE_INT = s22.DF["date"].astype(int).to_numpy()


class Series:
    """现货与滚动期货序列（默认 = step19 的合约级重建）"""
    def __init__(self, G=None, F=None, ROLL=None, FM=None):
        self.SPOT = s22.SPOT
        self.G = s22.G if G is None else G
        self.F = s22.F if F is None else F
        self.ROLL = s22.ROLL if ROLL is None else ROLL
        self._FM = FM

    @property
    def FM(self):
        """每天收盘后所持合约的结算价（换月日用新合约），用于逐日盯市"""
        if self._FM is None:
            r = pd.read_csv(os.path.join(m.DATA, "滚动期货_合约级重建.csv"), dtype={"date": str})
            c = pd.read_csv(os.path.join(m.DATA, "上期所沥青合约日行情.csv"), dtype={"date": str})
            c["symbol"] = c["symbol"].str.upper()
            st = c.set_index(["date", "symbol"])["settle"]
            after = np.where(r["roll_after_close"].to_numpy() == 1, r["new_contract"], r["held"])
            self._FM = np.array([st[(d, h)] for d, h in zip(r["date"], after)], float)
        return self._FM


DEFAULT = Series()


def decision_dates(H):
    return s22.s6.decision_dates(H, monthly=True)


def r_res(p, i):
    r = p["R_RES"]
    return r[i] if isinstance(r, dict) else r


def demand(rng, n, p, z=None):
    eps = rng.standard_normal(n)
    x = eps if (z is None or p["RHO"] == 0) else p["RHO"] * z + np.sqrt(1 - p["RHO"] ** 2) * eps
    Db, k = p["D_BAR"], p["D_CV"]
    d = p["DIST"]
    if d in ("normal", "nofloor"):
        D = Db * (1 + k * x)
        return np.maximum(0.0 if d == "nofloor" else 0.3 * Db, D)
    sig = np.sqrt(np.log(1 + k ** 2))
    if d == "lognormal":                       # 右偏，均值 D̄、变异系数 κ
        return np.maximum(0.3 * Db, Db * np.exp(sig * x - sig ** 2 / 2))
    if d == "leftskew":                        # 左偏（对数正态的镜像），均值 D̄、变异系数 κ
        return np.maximum(0.3 * Db, Db * (2 - np.exp(-sig * x - sig ** 2 / 2)))
    if d == "suspend":                         # 5% 概率项目暂停，需求为 0–30% D̄
        D = np.maximum(0.3 * Db, Db * (1 + k * x))
        stop = rng.random(n) < 0.05
        D[stop] = rng.uniform(0, 0.3 * Db, stop.sum())
        return D
    raise ValueError(d)


def scenarios(t0, p, S=DEFAULT):
    H = p["H"]
    lo = 0 if p["WINDOW"] is None else max(0, t0 + 1 - p["WINDOW"] - H)
    s, g, f = S.SPOT[lo: t0 + 1], S.G[lo: t0 + 1], S.F[lo: t0 + 1]
    Rs = s[H:] / s[:-H] - 1
    Rg = (g[H:] - g[:-H]) / f[:-H]
    k = p.get("DRIFT_KEEP", 0.0)                 # 0 = 去均值（零漂移，正文）；1 = 保留历史漂移；0.5 = 漂移缩减一半
    Rs = (1 + Rs) / (1 + Rs).mean() ** (1 - k) - 1
    Rg = (1 + Rg) / (1 + Rg).mean() ** (1 - k) - 1
    P0, F0 = S.SPOT[t0], S.F[t0]
    Mx = p["SCEN_M"]
    z = np.tile((Rs - Rs.mean()) / Rs.std(), Mx)
    seed = p["SEED"] if p["SCEN_SEED"] is None else p["SCEN_SEED"]
    D = demand(np.random.default_rng(seed), len(z), p, z)
    return dict(P0=P0, F0=F0, P=np.tile(P0 * (1 + Rs), Mx), dG=np.tile(F0 * Rg, Mx), D=D, Rs_mean=Rs.mean(),
                Rs_sd=Rs.std())


def fin_per_t(p, price, frac=1.0):
    return p["RF"] * frac * price * p["H"] / 250.0


def opt_params(sc, p, i):
    """优化时用的持有成本 h 和每手费用（含预期换月手续费、期货资金成本）"""
    r = r_res(p, i)
    h = p["H_COST"] + fin_per_t(p, sc["P0"])
    fee = p["C_FEE"] * (1 + p["FEE_ROLLS"]) + fin_per_t(p, sc["F0"], p["M_RATE"] + r) * p["LOT"]
    return h, fee, r


def solve(sc, p, setting, i, q_max=None, cov_min=None):
    h, fee, r = opt_params(sc, p, i)
    pp = dict(p, C_FEE=fee, R_RES=r, COV_MIN=cov_min)
    if q_max is not None:
        pp["Q_MAX"] = q_max
    if setting == "SEP":
        q, n = s24c.solve_full(sc, pp, h, budget="margin", integer=True)
    else:
        K = s22.THETAS[setting] * s22.P0_BAR * p["D_BAR"] if setting in s22.THETAS else setting_K(setting, p)
        q, n = s24c.solve_full(sc, pp, h, budget="common", K=K, integer=True)
    return float(q), int(round(n))


def setting_K(setting, p):
    """额外的资金设定：'Kx.xxx' 表示 θ = x.xxx"""
    return float(setting[1:]) * s22.P0_BAR * p["D_BAR"]


def budget_K(setting, p):
    if setting in s22.THETAS:
        return s22.THETAS[setting] * s22.P0_BAR * p["D_BAR"]
    return setting_K(setting, p)


def policies(sc, p, setting, i, strategies):
    L, Db, Q, P0 = p["LOT"], p["D_BAR"], p["Q_MAX"], sc["P0"]
    out = {}
    r = r_res(p, i)
    if setting == "SEP":
        cap = lambda q: int(min(p["B_MARGIN"] / (p["M_RATE"] * sc["F0"] * L), (Db - q) / L))
        lots = lambda x, q: int(min(max(np.floor(x / L + 1e-9), 0), cap(q)))
        base = {"nohedge": lambda: (0.0, 0), "storage": lambda: (Q, 0), "naive": lambda: (0.0, cap(0)),
                "mv": lambda: (0.0, lots(s22.x_mv(sc, p, 0, p["RHO"]), 0)),
                "rule": lambda: (Q, lots(s22.x_mv(sc, p, Q, p["RHO"]), Q)),
                "rule2": lambda: (Q, cap(Q))}
    else:
        K = budget_K(setting, p)
        b = (p["M_RATE"] + r) * sc["F0"]
        q_st = min(Q, K / P0)
        base = {"nohedge": lambda: (0.0, 0), "storage": lambda: (q_st, 0),
                "naive": lambda: (0.0, s12.capped_lots(Db, 0.0, K, b, Db, L)),
                "mv": lambda: (0.0, s12.capped_lots(s22.x_mv(sc, p, 0, p["RHO"]), 0.0, K, b, Db, L)),
                "rule": lambda: (q_st, s12.capped_lots(s22.x_mv(sc, p, q_st, p["RHO"]), q_st, K - P0 * q_st, b, Db, L)),
                "rule2": lambda: s12.enum_rule(P0, b, K, Q, Db, L)}
    for k in strategies:
        if k in base:
            out[k] = base[k]()
        elif k == "model":
            cm = None
            if p["COV_MIN"] is not None:
                if setting == "SEP":
                    feas = Q + L * min(p["B_MARGIN"] / (p["M_RATE"] * sc["F0"] * L), (Db - Q) / L)
                else:
                    qq, nn = base["rule2"]()
                    feas = qq + L * nn
                cm = min(p["COV_MIN"] * Db, feas - 1e-6) / Db
            out[k] = solve(sc, p, setting, i, cov_min=cm)
        elif k == "cvarfut":
            out[k] = solve(sc, p, setting, i, q_max=0.0)
    return out


def liquidation_day(t0, t1, n, sc, p, S, setting, i, q=0.0):
    """储备用完的第一天（逐日盯市）；没有用完返回 None"""
    if n <= 0:
        return None
    L = p["LOT"]
    im0 = p["M_RATE"] * S.F[t0] * L * n
    if setting == "SEP":
        buf = p["B_MARGIN"] - im0                      # 分账户：保证金账户扣除初始保证金后的余额
    elif p["LIQ"] == "flex":
        buf = budget_K(setting, p) - sc["P0"] * q - im0  # 灵活调配：预算中所有未使用的资金
    else:
        buf = r_res(p, i) * S.F[t0] * L * n             # 独立划拨：只有预留的储备
    u = np.arange(t0 + 1, t1 + 1)
    need = p["M_RATE"] * S.FM[u] * L * n - (im0 + L * n * (S.G[u] - S.G[t0]))
    hit = np.nonzero(need > buf)[0]
    return None if len(hit) == 0 else int(u[hit[0]])


def run(p, setting, strategies=STRATS, dates=None, S=DEFAULT):
    """一种设定的完整回测。返回 dict：dates, loss[k] (T×M), budget[k], pos[k] (T×2)"""
    p = dict(BASEP, **p)
    dates = decision_dates(p["H"]) if dates is None else dates
    T = len(dates)
    loss = {k: np.empty((T, s22.M_DEMAND)) for k in strategies}
    bud = {k: np.empty((T, s22.M_DEMAND)) for k in strategies}
    pos = {k: np.empty((T, 2)) for k in strategies}
    for i, t0 in enumerate(dates):
        sc = scenarios(t0, p, S)
        pol = policies(sc, p, setting, i, strategies)
        for k in strategies:
            q, n = pol[k]
            tau = (liquidation_day(t0, t0 + p["H"], n, sc, p, S, setting, i, q)
                   if p["LIQ"] in ("full", "flex") else None)
            loss[k][i], bud[k][i] = evaluate_core(t0, i, k, q, n, sc, p, S, tau)
            pos[k][i] = (q, n)
    return dict(dates=np.array([DATE_INT[t] for t in dates]), idx=np.array(dates), loss=loss, budget=bud, pos=pos)


def evaluate_core(t0, i, k, q, n, sc, p, S, tau):
    H = p["H"]
    t1 = t0 + H
    Db = p["D_BAR"]
    zr = None
    if p["RHO"] != 0:
        rr = S.SPOT[t1] / sc["P0"] - 1
        zr = np.full(s22.M_DEMAND, (rr - sc["Rs_mean"]) / sc["Rs_sd"])
    seed = p["SEED"] if p["EVAL_SEED"] is None else p["EVAL_SEED"]
    D = demand(np.random.default_rng(seed + t0), s22.M_DEMAND, p, zr)
    te = t1 if tau is None else tau
    dG = S.G[te] - S.G[t0]
    rolls = int(S.ROLL[t0:te].sum())
    r = r_res(p, i)
    P1 = S.SPOT[t1]
    y, z = np.maximum(D - q, 0), np.maximum(q - D, 0)
    lot_cost = p["C_FEE"] * (1 + rolls) + p["SLIP"] * p["LOT"] * rolls \
        + fin_per_t(p, S.F[t0], p["M_RATE"] + r) * p["LOT"] * (te - t0) / H
    c = (sc["P0"] + p["H_COST"] + fin_per_t(p, sc["P0"])) * q + P1 * y - p["V_SALVAGE"] * P1 * z \
        - p["LOT"] * n * dG + lot_cost * n
    return (c - sc["P0"] * D) / Db, (c - sc["P0"] * Db) / Db


# ---------- 指标与检验 ----------
def metrics(L):
    return s22.metrics(L)


def compare(La, Lb, block, B=1000, seed=2026, delta=None):
    """La − Lb（a 相对 b，负 = a 更好）：观测差、基本 bootstrap 95% 区间、单侧 p（a 更好 / b 更好）、TOST。
    p 值按 Hall 和 Wilson（1991）以观测值为中心计算，p = (k + 1)/(B + 1)，与基本区间的结论一致。"""
    T = La.shape[0]
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    oa, ob = s22.metrics(La), s22.metrics(Lb)
    keys = ["平均超支", "CVaR95", "目标值_均值加CVaR"]
    obs = np.array([oa[k] - ob[k] for k in keys])
    d = np.empty((B, 3))
    for b in range(B):
        idx = (rng.integers(0, T - block + 1, nb)[:, None] + np.arange(block)).ravel()[:T]
        fa, fb = La[idx].ravel(), Lb[idx].ravel()
        ca, cb = s22.cvar(fa), s22.cvar(fb)
        d[b] = [fa.mean() - fb.mean(), ca - cb, fa.mean() + s22.LAM * ca - fb.mean() - s22.LAM * cb]
    res = {}
    for j, k in enumerate(keys):
        c = d[:, j] - obs[j]                       # Hall–Wilson（1991）：以观测值为中心，与基本区间一致
        lo_p, hi_p = np.percentile(d[:, j], [2.5, 97.5])
        lo5, hi95 = np.percentile(d[:, j], [5, 95])
        k_better = int(np.sum(c <= obs[j]))
        k_worse = int(np.sum(c >= obs[j]))
        r = dict(差值=obs[j], CI_基本=(2 * obs[j] - hi_p, 2 * obs[j] - lo_p),
                 CI90_基本=(2 * obs[j] - hi95, 2 * obs[j] - lo5),
                 p_a更好=(k_better + 1) / (B + 1), p_b更好=(k_worse + 1) / (B + 1),
                 a更好_零次=k_better == 0, b更好_零次=k_worse == 0)
        if delta is not None:
            lo90, hi90 = r["CI90_基本"]
            r["TOST_等效"] = bool(lo90 > -delta and hi90 < delta)
        res[k] = r
    return res


def fmt_p(p, zero, B=1000):
    return "≤ 0.001" if zero else f"{p:.3f}"


if __name__ == "__main__":
    # 自检：默认参数下 θ = 0.88 的结果应与 step22 一致（模型 575.3、全覆盖 557.9、1:1 763.6）
    out = run({}, "K3", ["model", "rule2", "naive"])
    sel = out["dates"] >= s22.SUB
    for k in ["model", "rule2", "naive"]:
        print(k, round(s22.metrics(out["loss"][k][sel])["目标值_均值加CVaR"], 1))
