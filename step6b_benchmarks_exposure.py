# -*- coding: utf-8 -*-
"""
第六步（修订版，任务 A4）：最小方差基准改为买方敞口公式并受覆盖上限约束；其余与 step6 相同。
原说明：补充三项检验（回应审稿人最可能提出的问题）

1. 标准基准：加入金融学常用的“最小方差套保比率（OLS）”，以及“存满仓库 + 剩余部分按最小方差比率套保”的组合经验规则
2. 显著性检验：对 127 个月度决策做“移动块 bootstrap”，检验模型的平均超支、波动、尾部超支是否显著低于各基准
   （相邻月份的 120 天持有期互相重叠，结果有自相关，所以按块重抽样，而不是逐个重抽样）
   冬季 11 个决策点再补一个 Wilcoxon 符号秩检验
3. 稳健性检验：换情景生成方法和参数（α、λ、H、需求波动、是否去均值、只用近 5 年数据、块 bootstrap 情景），
   看模型的优势是否还在

运行方法：IDLE 打开本文件 → Run → Run Module（需要和 model_core.py 放在同一个文件夹）
运行时间：约 5–10 分钟（稳健性检验要把整套月度回测重跑 12 遍），屏幕会逐项显示进度
输出（“数据”文件夹）：基准_显著性_稳健性结果.xlsx
"""
import os
import time
import numpy as np
import pandas as pd
import model_core as m

BASE = dict(m.BASE)
df = m.load_data()
SPOT = df["spot_price"].to_numpy(float)
DOM = df["dominant_contract_price"].to_numpy(float)
G = df["G"].to_numpy(float)
ROLL = df["roll"].to_numpy()
N_DEMAND = 2000       # 每个决策点模拟的用量情况数
B_BOOT = 5000         # bootstrap 重抽样次数
BLOCK = 6             # 块长度（月）：持有期约 6 个月，所以相邻 6 个月的结果相关

NAMES = {
    "nohedge": "不套保",
    "storage": "只冬储",
    "naive": "1:1 期货套保",
    "mv": "最小方差套保（OLS）",
    "storage_mv": "冬储 + 最小方差套保",
    "model": "本模型",
    "model_free": "本模型（无覆盖上限）",
}


# ============ 1. 情景生成（比 model_core 多几个可选方式，用于稳健性检验） ============
def make_scen(t0, p, method="hist", demean=True, window=None):
    """
    method="hist"：历史模拟（与正文一致），用过去每一段 H 天的变化
    method="block"：块 bootstrap，把过去的日收益按 20 天一块随机拼接成 H 天路径，生成 2000 个情景
    demean：是否去均值；window：只用最近多少个交易日（None = 全部历史）
    """
    H = p["H"]
    lo = 0 if window is None else max(0, t0 + 1 - window)
    spot, dom, g = SPOT[lo: t0 + 1], DOM[lo: t0 + 1], G[lo: t0 + 1]
    rng = np.random.default_rng(p["SEED"])
    if method == "hist":
        Rs = spot[H:] / spot[:-H] - 1
        Rg = (g[H:] - g[:-H]) / dom[:-H]
        if demean:
            Rs, Rg = Rs - Rs.mean(), Rg - Rg.mean()
    else:
        rs = spot[1:] / spot[:-1] - 1                 # 现货日收益
        rg = (g[1:] - g[:-1]) / dom[:-1]              # 滚动期货日收益
        if demean:
            rs, rg = rs - rs.mean(), rg - rg.mean()
        S, L = 2000, 20
        nb = int(np.ceil(H / L))
        starts = rng.integers(0, len(rs) - L, size=(S, nb))
        idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(S, -1)[:, :H]
        Rs = np.prod(1 + rs[idx], axis=1) - 1
        Rg = np.prod(1 + rg[idx], axis=1) - 1
    P0, F0 = SPOT[t0], DOM[t0]
    D = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(len(Rs))))
    return dict(P0=P0, F0=F0, P=P0 * (1 + Rs), dG=F0 * Rg, D=D)


# ============ 2. 各策略 ============
def mv_ratio(sc):
    """最小方差套保比率：现货价格变化对期货盈亏回归的斜率 = Cov(ΔS, ΔG) / Var(ΔG)"""
    dS, dG = sc["P"] - sc["P0"], sc["dG"]
    return np.cov(dS, dG)[0, 1] / np.var(dG, ddof=1)


def policies(sc, p, with_free=False):
    """修订版（任务 A4）：两个最小方差基准按买方敞口计算，并受与模型相同的约束
    mv：q = 0，手数 = x_MV(0)/L；storage_mv：q = Q_max，手数 = x_MV(Q_max)/L
    x_MV(q) = Cov(P·A_q, ΔG)/Var(ΔG)，截断到 [0, N(q)]，N(q) 同时满足保证金和覆盖上限 q + L n ≤ D̄"""
    import step15_exposure_hedge as s15
    nmax = m.max_lots(sc, p)
    h = mv_ratio(sc)
    q_opt, n_opt = m.solve(sc, p)
    qs = p["Q_MAX"]
    pol = {
        "nohedge": (0, 0),
        "storage": (qs, 0),
        "naive": (0, nmax),
        "mv": (0, s15.lots(s15.targets(sc, p, 0.0, 0)[3], sc, p, 0)),
        "storage_mv": (qs, s15.lots(s15.targets(sc, p, 0.0, qs)[3], sc, p, qs)),
        "model": (q_opt, n_opt),
    }
    if with_free:
        pol["model_free"] = m.solve(sc, dict(p, COVER_CAP=False))
    return pol, h


def backtest(t0, p, scen_kw, with_free=False):
    H = p["H"]
    t1 = t0 + H
    sc = make_scen(t0, p, **scen_kw)
    pol, h = policies(sc, p, with_free)
    dG_real = G[t1] - G[t0]
    n_rolls = int(ROLL[t0 + 1: t1 + 1].sum())
    rng = np.random.default_rng(p["SEED"] + t0)
    D_real = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(N_DEMAND)))
    budget = sc["P0"] * p["D_BAR"]
    out = []
    for k, (q, n) in pol.items():
        cost = m.cost_vector(q, n, sc, p, P=SPOT[t1], dG=dG_real, D=D_real, n_rolls=n_rolls).mean()
        out.append(dict(决策日=df["date"][t0], 策略=k, 冬储量_吨=round(q), 期货手数=n,
                        最小方差比率=round(h, 3), 超支_元每吨=(cost - budget) / p["D_BAR"]))
    return out


def decision_dates(H, monthly):
    first_dec = df.index[df["d"] >= "2015-12-01"][0]
    if monthly:
        ms = df.groupby(df["d"].dt.to_period("M")).head(1).index
        return [t for t in ms if t >= first_dec and t + H < len(df)]
    out = []
    for y in range(2015, 2026):
        idx = df.index[df["d"] >= f"{y}-12-01"]
        if len(idx) and idx[0] + H < len(df):
            out.append(idx[0])
    return out


def run(p, scen_kw, monthly, with_free=False):
    rows = []
    for t0 in decision_dates(p["H"], monthly):
        rows += backtest(t0, p, scen_kw, with_free)
    res = pd.DataFrame(rows)
    return res.pivot(index="决策日", columns="策略", values="超支_元每吨"), res


def tail(x, share=0.2):
    k = max(1, int(round(share * len(x))))
    return np.sort(x)[-k:].mean()


def summary(wide):
    s = pd.DataFrame({
        "平均超支": wide.mean(),
        "超支标准差": wide.std(),
        "最坏20%平均超支": wide.apply(tail),
    }).round(1)
    s.index = [NAMES[k] for k in s.index]
    return s


# ============ 3. 显著性检验：移动块 bootstrap ============
def block_bootstrap(a, b, rng):
    """a = 本模型，b = 基准（逐期配对）。返回 三个统计量（模型 − 基准）的 bootstrap 分布"""
    n = len(a)
    nb = int(np.ceil(n / BLOCK))
    out = np.empty((B_BOOT, 3))
    for i in range(B_BOOT):
        st = rng.integers(0, n - BLOCK + 1, nb)
        idx = (st[:, None] + np.arange(BLOCK)).ravel()[:n]
        x, y = a[idx], b[idx]
        out[i] = [x.mean() - y.mean(), x.std(ddof=1) - y.std(ddof=1), tail(x) - tail(y)]
    return out


def significance(wide):
    rng = np.random.default_rng(2026)
    a = wide["model"].to_numpy()
    obs = lambda b: [a.mean() - b.mean(), a.std(ddof=1) - b.std(ddof=1), tail(a) - tail(b)]
    rows = []
    for k in ["nohedge", "storage", "naive", "mv", "storage_mv"]:
        b = wide[k].to_numpy()
        bs = block_bootstrap(a, b, rng)
        o = obs(b)
        for j, stat in enumerate(["平均超支之差", "标准差之差", "最坏20%平均超支之差"]):
            lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
            # 单侧 p 值：H0 模型不比基准好（差 ≥ 0）；用“以 0 为中心平移”的 bootstrap 分布计算
            p_val = np.mean(bs[:, j] - bs[:, j].mean() <= o[j])
            rows.append(dict(对比基准=NAMES[k], 统计量=stat, 模型减基准=round(o[j], 1),
                             CI95_下限=round(lo, 1), CI95_上限=round(hi, 1), 单侧p值=round(p_val, 4)))
    return pd.DataFrame(rows)


def wilcoxon_winter(wide):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return pd.DataFrame([dict(说明="未安装 scipy，跳过 Wilcoxon 检验（pip install scipy 后可运行）")])
    rows = []
    for k in ["nohedge", "storage", "naive", "mv", "storage_mv"]:
        d = wide["model"] - wide[k]
        r = wilcoxon(d, alternative="less")
        rows.append(dict(对比基准=NAMES[k], 模型更好的年数=f"{int((d < 0).sum())}/{len(d)}",
                         平均差_元每吨=round(d.mean(), 1), 单侧p值=round(r.pvalue, 4)))
    return pd.DataFrame(rows)


# ============ 主程序 ============
if __name__ == "__main__":
    t_start = time.time()
    hist = dict(method="hist")

    print("【1】基准对比（正文设定）")
    print("  冬季 11 个决策点……")
    w_wide, w_long = run(BASE, hist, monthly=False, with_free=True)
    print(summary(w_wide).to_string())
    print("  月度决策点（约 1 分钟）……")
    m_wide, m_long = run(BASE, hist, monthly=True, with_free=True)
    print(f"  共 {len(m_wide)} 个月度决策点")
    print(summary(m_wide).to_string())
    print(f"  最小方差套保比率（各决策点平均）：{m_long['最小方差比率'].mean():.2f}")

    SUB = 20170101   # 子样本：至少有 3 年期货历史数据之后（2017 年 1 月起）
    m_sub = m_wide[m_wide.index >= SUB]
    print(f"\n  子样本（2017 年起，至少 3 年历史数据）：{len(m_sub)} 个决策点")
    print(summary(m_sub).to_string())

    print("\n【2】显著性检验（月度，移动块 bootstrap，块长 6 个月，5000 次）")
    print("  全样本：")
    sig = significance(m_wide)
    print(sig.to_string(index=False))
    print("  子样本（2017 年起）：")
    sig_sub = significance(m_sub)
    print(sig_sub.to_string(index=False))
    print("\n  冬季 Wilcoxon 符号秩检验（单侧：模型超支更低）")
    wil = wilcoxon_winter(w_wide)
    print(wil.to_string(index=False))

    print("\n【3】稳健性检验（月度回测，每项约 30–60 秒）")
    variants = [
        ("正文设定", {}, hist),
        ("α = 0.90", dict(ALPHA=0.90), hist),
        ("α = 0.99", dict(ALPHA=0.99), hist),
        ("λ = 0.5", dict(LAMBDA=0.5), hist),
        ("λ = 2", dict(LAMBDA=2.0), hist),
        ("H = 60 天", dict(H=60), hist),
        ("H = 180 天", dict(H=180), hist),
        ("需求波动 0.10", dict(D_CV=0.10), hist),
        ("需求波动 0.30", dict(D_CV=0.30), hist),
        ("情景不去均值", {}, dict(method="hist", demean=False)),
        ("只用近 5 年数据", {}, dict(method="hist", window=1250)),
        ("块 bootstrap 情景", {}, dict(method="block")),
    ]
    rob = []
    for name, chg, kw in variants:
        t = time.time()
        wide = m_wide if name == "正文设定" else run(dict(BASE, **chg), kw, monthly=True)[0]
        wide = wide[[c for c in wide.columns if c != "model_free"]]
        tails = wide.apply(tail)
        best_bench = tails.drop("model").idxmin()
        rob.append({"设定": name, "决策点数": len(wide),
                    "模型_平均超支": round(wide["model"].mean(), 1),
                    "模型_标准差": round(wide["model"].std(), 1),
                    "模型_最坏20%": round(tails["model"], 1),
                    "最好基准(按尾部)": NAMES[best_bench],
                    "最好基准_最坏20%": round(tails[best_bench], 1),
                    "尾部降低_%": round(100 * (1 - tails["model"] / tails[best_bench]), 1),
                    "模型尾部排名": int(tails.rank().loc["model"]),
                    "最坏20%_冬储+最小方差": round(tails["storage_mv"], 1),
                    "最坏20%_最小方差套保": round(tails["mv"], 1),
                    "最坏20%_只冬储": round(tails["storage"], 1),
                    "模型_最坏20%_2017起": round(wide[wide.index >= SUB].apply(tail)["model"], 1),
                    "冬储+最小方差_最坏20%_2017起": round(wide[wide.index >= SUB].apply(tail)["storage_mv"], 1)})
        print(f"  {name:<14} 完成（{time.time() - t:.0f} 秒）：模型最坏20% {tails['model']:.1f}，"
              f"最好基准 {NAMES[best_bench]} {tails[best_bench]:.1f}")
    rob = pd.DataFrame(rob)
    print(rob.to_string(index=False))

    out = os.path.join(m.DATA, "基准_显著性_稳健性结果_修订版.xlsx")
    with pd.ExcelWriter(out) as w:
        summary(w_wide).to_excel(w, sheet_name="冬季_基准对比")
        summary(m_wide).to_excel(w, sheet_name="月度_基准对比")
        summary(m_sub).to_excel(w, sheet_name="月度_基准对比_2017起")
        sig.to_excel(w, sheet_name="月度_bootstrap显著性", index=False)
        sig_sub.to_excel(w, sheet_name="月度_bootstrap_2017起", index=False)
        wil.to_excel(w, sheet_name="冬季_Wilcoxon", index=False)
        rob.to_excel(w, sheet_name="稳健性检验", index=False)
        m_long.to_excel(w, sheet_name="月度逐期明细", index=False)
        w_long.to_excel(w, sheet_name="冬季逐年明细", index=False)
    print(f"\n全部完成！用时 {(time.time() - t_start) / 60:.1f} 分钟。结果已保存：{out}")
