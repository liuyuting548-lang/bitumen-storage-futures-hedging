# -*- coding: utf-8 -*-
"""
step34：命题 2 的独立数值核对 + 基准日全覆盖规则（4,380 吨）的核对

A  随机抽取 10,000 组参数（β、ρ、σ、b、K、Q̄、h），用两种方法求最优解并比较：
   ① 命题 2 的闭式解（分区 + 公式，h ≥ 0，含 h ≥ h_crit 的情形）；② 在可行集上直接数值最小化 J（不用任何公式）。
   报告冬储和期货吨数的最大差异，以及各分区出现的次数。
B  用论文回测实际调用的函数 enum_rule，重算基准日（2026-12-11）θ=0.88 的全覆盖规则。

运行：python3 step34_prop2_check.py（约 1–2 分钟）
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

K_ALPHA, LAM = 2.0627, 1.0


def closed_form(P0, b, beta, se, sG, D, Q, K, h):
    c = P0 / b - beta
    Ks = P0 * Q + b * beta * (D - Q)
    h_crit = LAM / (1 + LAM) * K_ALPHA * se
    if h >= h_crit:                                # 冬储不值得：不存，期货做到最小方差或资金上限
        return 0.0, min(beta * D, K / b), "d 持有成本过高"
    if K >= Ks:
        return Q, beta * (D - Q), "a 不受约束"
    eta = (1 + LAM) * h / (LAM * K_ALPHA)
    f = lambda r: (se ** 2 - c * r * sG ** 2) / np.sqrt(se ** 2 + r ** 2 * sG ** 2) - eta
    r = se ** 2 / (c * sG ** 2) if h == 0 else brentq(f, 0.0, se ** 2 / (c * sG ** 2))
    if beta <= r:                                  # 期货不划算：先存满再买期货
        q = min(Q, K / P0)
        x = max(0.0, min((K - P0 * Q) / b, beta * (D - Q)))
        return q, x, ("c 存满后买期货" if x > 0.5 else "c 放弃期货")
    w = (P0 * D - K) / (b * (c + r))
    if w >= D:
        return 0.0, K / b, "b 不存"
    if w <= D - Q:
        return Q, (K - P0 * Q) / b, "b 存满"
    return D - w, (beta - r) * w, "b 内部解"


def brute(P0, b, beta, se, sG, D, Q, K, h):
    """不用公式：对每个 q 在可行范围内求最优 x（J 对 x 凸），再对 q 做精细搜索"""
    def J(q, x):
        w = D - q
        s = np.sqrt(w ** 2 * se ** 2 + (beta * w - x) ** 2 * sG ** 2)
        return (1 + LAM) * h * q + LAM * K_ALPHA * s

    def best_x(q):
        hi = min((K - P0 * q) / b, D - q)
        return np.clip(beta * (D - q), 0.0, hi)     # s 对 x 是凸二次的平方根，截断即最优
    qmax = min(Q, K / P0)
    grid = np.linspace(0, qmax, 4001)
    vals = np.array([J(q, best_x(q)) for q in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(lambda q: J(q, best_x(q)), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-6})
    q = res.x if res.fun <= vals[i] else grid[i]
    return q, best_x(q)


def part_a(n=10000, seed=7):
    rng = np.random.default_rng(seed)
    worst = 0.0
    counts = {}
    fails = 0
    for _ in range(n):
        P0 = rng.uniform(2500, 5000)
        F0 = P0 * rng.uniform(0.85, 1.05)
        b = rng.uniform(0.25, 0.6) * F0
        rho = rng.uniform(0.3, 0.97)
        sP = rng.uniform(300, 1200)
        sG = rng.uniform(300, 1200)
        beta = rho * sP / sG
        if not (0 < beta <= 1 and b * beta < P0):
            continue
        se = sP * np.sqrt(1 - rho ** 2)
        D, Q = 10000.0, rng.uniform(2000, 10000)
        K = rng.uniform(0.05, 1.3) * P0 * D
        if K >= P0 * D:
            continue
        h = 0.0 if rng.random() < 0.5 else rng.uniform(0, 400)
        q1, x1, reg = closed_form(P0, b, beta, se, sG, D, Q, K, h)
        q2, x2 = brute(P0, b, beta, se, sG, D, Q, K, h)
        err = max(abs(q1 - q2), abs(x1 - x2))
        worst = max(worst, err)
        fails += err > 5
        key = reg + ("（h>0）" if h > 0 else "（h=0）")
        counts[key] = counts.get(key, 0) + 1
    return worst, fails, counts


def part_b():
    import bt_core as bt
    import step22_backtest_redesign as s22
    import step12b_capital_budget_enum as s12
    p = dict(bt.BASEP)
    idx = len(s22.DF) - 1
    sc = bt.scenarios(idx, p, bt.DEFAULT)
    P0, F0 = sc["P0"], sc["F0"]
    b = (p["M_RATE"] + 0.30) * F0
    K = 0.88 * s22.P0_BAR * p["D_BAR"]
    q, n = s12.enum_rule(P0, b, K, p["Q_MAX"], p["D_BAR"], p["LOT"])
    print(f"日期 {s22.DF['date'].iloc[-1]}：P0 = {P0:.0f}，F0 = {F0:.0f}，b = {b:.2f}，K = {K:,.0f}")
    print(f"公式 (K − bD̄)/(P0 − b) = {(K - b * p['D_BAR']) / (P0 - b):.1f} 吨")
    print(f"enum_rule（回测实际使用）：冬储 {q:.0f} 吨，{n} 手（{n * p['LOT']} 吨），覆盖 {q + n * p['LOT']:.0f} 吨，"
          f"占用资金 {P0 * q + b * n * p['LOT']:,.0f} ≤ K")


if __name__ == "__main__":
    worst, fails, counts = part_a()
    print("【A 命题 2：闭式解 vs 直接数值最小化】")
    for k, v in sorted(counts.items()):
        print(f"  {k}：{v} 组")
    print(f"  最大差异 {worst:.2f} 吨；差异超过 5 吨的组数：{fails}")
    print("\n【B 基准日全覆盖规则】")
    part_b()


# ---------------- C 边界情形的专门测试 ----------------
def part_c():
    """随机抽样很难恰好落在边界上，这里逐个构造边界情形检验。"""
    P0, b, D, Q = 4420.0, 1885.05, 10000.0, 6000.0
    sP, sG = 860.0, 733.0
    out = []

    def J(q, x, beta, se, h):
        w = D - q
        return (1 + LAM) * h * q + LAM * K_ALPHA * np.sqrt(w ** 2 * se ** 2 + (beta * w - x) ** 2 * sG ** 2)

    def check(name, beta, se, K, h, expect=None):
        q1, x1, reg = closed_form(P0, b, beta, se, sG, D, Q, K, h)
        q2, x2 = brute(P0, b, beta, se, sG, D, Q, K, h)
        j1, j2 = J(q1, x1, beta, se, h), J(q2, x2, beta, se, h)
        ok = abs(j1 - j2) <= 1e-6 * max(1.0, j2)
        out.append(f"  {'通过' if ok else '未通过'}｜{name}：公式 q={q1:.1f}, x={x1:.1f}（{reg}）；"
                   f"数值 q={q2:.1f}, x={x2:.1f}；J 差 {j1 - j2:+.4f}" + (f"｜{expect}" if expect else ""))
        return q1, x1

    rho = 0.811
    beta0, se0 = rho * sP / sG, sP * np.sqrt(1 - rho ** 2)
    c = P0 / b - beta0
    gam = se0 ** 2 / (c * sG ** 2)
    K0 = b * D * (beta0 - gam)
    KF = P0 * Q + b * (beta0 - gam) * (D - Q)
    Ks = P0 * Q + b * beta0 * (D - Q)
    # 1 临界资金恰好等于 K0、KF、K*：两侧的解应连续
    for lab, K in [("K = K0", K0), ("K = KF", KF), ("K = K*", Ks)]:
        for eps, side in [(-1.0, "略低"), (0.0, "恰好"), (1.0, "略高")]:
            check(f"{lab}（{side}）", beta0, se0, K + eps, 0.0)
    # 2 β ≤ γ：期货不划算，资金达到 P0·Q̄ 时存满
    rho_low = 0.30
    beta_l, se_l = rho_low * sP / sG, sP * np.sqrt(1 - rho_low ** 2)
    gam_l = se_l ** 2 / ((P0 / b - beta_l) * sG ** 2)
    out.append(f"  （ρ = 0.30：β = {beta_l:.3f}，γ = {gam_l:.3f}，β ≤ γ）")
    for K in [0.5 * P0 * Q, P0 * Q - 1, P0 * Q, P0 * Q + 1, P0 * Q + 0.5 * b * beta_l * (D - Q)]:
        check(f"β≤γ，K/(P0·Q̄) = {K / (P0 * Q):.4f}", beta_l, se_l, K, 0.0, "存满阈值为 P0·Q̄")
    # 3 β = 0（ρ = 0）：期货无用，不持有期货，套保缺口 g = βw − x = 0
    for K in [0.3 * P0 * D, P0 * Q, 0.9 * P0 * D]:
        q1, x1 = check(f"β = 0，K/(P0·D̄) = {K / (P0 * D):.2f}", 0.0, sP, K, 0.0, "期货为 0，g = 0")
    # 4 h 恰好等于 h_crit：资金宽松时最优解不唯一（不存与存满的 J 相同），资金紧时 q = 0 唯一
    hc = LAM / (1 + LAM) * K_ALPHA * se0
    for lab, K in [("资金宽松 K ≥ K*", 1.2 * Ks), ("资金紧 K < bβD̄", 0.5 * b * beta0 * D)]:
        check(f"h = h_crit，{lab}", beta0, se0, K, hc)
        if K >= Ks:
            j_zero = J(0.0, beta0 * D, beta0, se0, hc)
            j_full = J(Q, beta0 * (D - Q), beta0, se0, hc)
            out.append(f"      不存的 J = {j_zero:.4f}，存满的 J = {j_full:.4f}：相等，最优解不唯一")
        else:
            j0 = J(0.0, K / b, beta0, se0, hc)
            q_t = 100.0
            j1 = J(q_t, (K - P0 * q_t) / b, beta0, se0, hc)
            out.append(f"      q = 0 的 J = {j0:.4f}，q = 100 的 J = {j1:.4f}：q = 0 严格更优")
    return out


if __name__ == "__main__":
    print("\n【C 边界情形】")
    for line in part_c():
        print(line)
