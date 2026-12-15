# -*- coding: utf-8 -*-
"""
公共模块：数据读取、期货滚动换月、情景生成、模型求解、策略评估
step3、step4、step5 都会调用这里的函数，保证全文口径一致。本文件不需要单独运行。
"""
import os
import numpy as np
import pandas as pd
import highspy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "数据")

# ============ 基准参数（已校准） ============
BASE = dict(
    H=120,            # 决策期长度：120 个交易日，约为冬季到次年施工旺季的半年
    D_BAR=10000,      # 预期用量（吨）
    D_CV=0.20,        # 用量波动：标准差 = 预期用量的 20%
    H_COST=100,       # 冬储成本（元/吨）：仓储 + 资金占用 + 损耗；参考企业案例“期货替代冬储每吨节约近100元”
    V_SALVAGE=0.90,   # 剩余沥青按现货价的 90% 处理
    C_FEE=10,         # 期货交易费用（元/手，开仓+平仓）；按成交金额约万分之一估算，待核对上期所手续费表
    M_RATE=0.15,      # 保证金比例：上期所 2026-11-03 起沥青合约套保持仓保证金比例 15%
    B_MARGIN=3_000_000,  # 可用于保证金的资金（元）
    Q_MAX=6000,       # 仓库容量（吨）
    ALPHA=0.95,       # CVaR 置信水平
    LAMBDA=1.0,       # 风险厌恶程度
    LOT=10,           # 每手 10 吨
    SEED=42,          # 随机数种子
    COVER_CAP=True,   # 覆盖上限：冬储量 + 期货吨数 ≤ 预期用量（符合套期保值、避免投机）；False = 不加此约束（对照版本）
)


# ============ 1. 读取数据 + 构造“滚动换月”期货盈亏序列 ============
def load_data():
    df = pd.read_csv(os.path.join(DATA, "沥青现货与基差_生意社_全部.csv"))
    df = df.sort_values("date").reset_index(drop=True)
    df["d"] = pd.to_datetime(df["date"].astype(str))

    # 企业持有主力合约；主力合约切换时，按同一天的价格平旧仓、开新仓（移仓）。
    # G[t] = 从第一天起，持有 1 吨期货多头、按上述规则滚动的累计盈亏（元/吨）。
    # 这样换月时新旧合约之间的价差不会被误算成价格涨跌。
    near_c, near_p = df["near_contract"].to_numpy(), df["near_contract_price"].to_numpy(float)
    dom_c, dom_p = df["dominant_contract"].to_numpy(), df["dominant_contract_price"].to_numpy(float)
    G = np.zeros(len(df))
    rolls = np.zeros(len(df), dtype=int)   # 当天是否发生移仓
    held, last_px = dom_c[0], dom_p[0]
    for t in range(1, len(df)):
        if held == dom_c[t]:
            px = dom_p[t]
        elif held == near_c[t]:
            px = near_p[t]
        else:
            px = None                        # 当天看不到持有合约的价格
        G[t] = G[t - 1] + ((px - last_px) if px is not None else 0.0)
        if held != dom_c[t]:                 # 主力已切换 → 移仓到新主力
            held, last_px = dom_c[t], dom_p[t]
            rolls[t] = 1
        else:
            last_px = px
    df["G"] = G
    df["roll"] = rolls
    return df


# ============ 2. 情景生成（历史模拟法，只用 t_end 之前的数据） ============
def make_scenarios(df, t_end, p):
    """站在第 t_end 天，用此前全部历史中每一段 H 天的变化生成情景（去均值）"""
    H = p["H"]
    spot = df["spot_price"].to_numpy(float)[: t_end + 1]
    dom = df["dominant_contract_price"].to_numpy(float)[: t_end + 1]
    G = df["G"].to_numpy(float)[: t_end + 1]
    Rs = spot[H:] / spot[:-H] - 1                 # 现货涨跌幅
    Rg = (G[H:] - G[:-H]) / dom[:-H]              # 滚动期货盈亏 / 当时期货价格 = 期货收益率
    Rs, Rg = Rs - Rs.mean(), Rg - Rg.mean()       # 去均值：不押注价格方向
    P0, F0 = spot[-1], dom[-1]
    rng = np.random.default_rng(p["SEED"])
    D = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(len(Rs))))
    return dict(P0=P0, F0=F0, P=P0 * (1 + Rs), dG=F0 * Rg, D=D)
    # P：情景下旺季现货价；dG：情景下每吨期货多头的盈亏；D：情景下用量


# ============ 3. 成本函数与模型求解 ============
def cost_vector(q, n, sc, p, P=None, dG=None, D=None, n_rolls=0):
    """给定策略 (q, n)，计算每个情景（或真实结果）下的采购总成本"""
    P = sc["P"] if P is None else P
    dG = sc["dG"] if dG is None else dG
    D = sc["D"] if D is None else D
    y, z = np.maximum(D - q, 0), np.maximum(q - D, 0)
    fee = p["C_FEE"] * n * (1 + n_rolls)
    return (sc["P0"] + p["H_COST"]) * q + P * y - p["V_SALVAGE"] * P * z - p["LOT"] * n * dG + fee


def cvar(cost, alpha):
    var = np.quantile(cost, alpha)
    return cost[cost >= var].mean()


def max_lots(sc, p):
    return int(min(p["D_BAR"] / p["LOT"], p["B_MARGIN"] / (p["M_RATE"] * sc["F0"] * p["LOT"])))


def solve(sc, p, integer=True):
    """求解均值-CVaR 混合整数线性规划，返回最优 (冬储量, 手数)"""
    P, dG, D = sc["P"], sc["dG"], sc["D"]
    S = len(P)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)          # 单线程求解：避免在 IDLE 等环境里多线程卡死，小模型速度不受影响
    h.setOptionValue("time_limit", 120.0)   # 保险：单次求解最多 2 分钟
    q = h.addVariable(lb=0, ub=p["Q_MAX"])
    n = h.addIntegral(lb=0) if integer else h.addVariable(lb=0)
    eta = h.addVariable(lb=-highspy.kHighsInf)
    y = [h.addVariable(lb=0) for _ in range(S)]
    z = [h.addVariable(lb=0) for _ in range(S)]
    u = [h.addVariable(lb=0) for _ in range(S)]
    h.addConstr(p["M_RATE"] * sc["F0"] * p["LOT"] * n <= p["B_MARGIN"])   # 保证金约束
    h.addConstr(p["LOT"] * n <= p["D_BAR"])                               # 不过度套保
    if p.get("COVER_CAP", True):
        h.addConstr(q + p["LOT"] * n <= p["D_BAR"])                       # 覆盖上限：冬储 + 期货 ≤ 预期用量
    expected = 0
    for s in range(S):
        c = ((sc["P0"] + p["H_COST"]) * q + P[s] * y[s] - p["V_SALVAGE"] * P[s] * z[s]
             - p["LOT"] * dG[s] * n + p["C_FEE"] * n)
        h.addConstr(q + y[s] - z[s] == D[s])      # 满足用量
        h.addConstr(u[s] - c + eta >= 0)          # CVaR 辅助约束
        expected = expected + c * (1.0 / S)
    h.minimize(expected + p["LAMBDA"] * (eta + (1.0 / ((1 - p["ALPHA"]) * S)) * sum(u)))
    return h.val(q), (round(h.val(n)) if integer else h.val(n))


def benchmark_policies(sc, p, q_opt, n_opt, q_free=None, n_free=None):
    """四种主要策略；若给出无覆盖上限版本的解，则作为第五种（对照）一并返回"""
    nc = max_lots(sc, p)
    pol = {
        "不套保（旺季再买）": (0, 0),
        "只冬储（存满仓库）": (p["Q_MAX"], 0),
        "1:1 期货套保": (0, nc),
        "本模型": (q_opt, n_opt),
    }
    if q_free is not None:
        pol["本模型（无覆盖上限，对照）"] = (q_free, n_free)
    return pol
