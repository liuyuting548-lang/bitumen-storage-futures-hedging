# -*- coding: utf-8 -*-
"""
第二十步（任务 C4）：直接检验“历史情景低估了基差风险”

问题：模型在样本外不如简单规则，是不是因为它所依据的历史情景低估了基差风险？
做法（风险模型回测）：
  每个月度决策日 t0，按正文的历史模拟法生成情景（去均值），计算每个情景的套保误差
      e_s = 现货价格变化 − β × 期货盈亏      （元/吨，β 为情景内的 OLS 套保比率）
  对买方，e 越大越糟（现货涨得比期货多）。由情景得到“预测”：95% 分位数 q、超过 q 时的平均值（CVaR）、标准差。
  半年后用真实价格算出实际误差 e_t，检验：
  1. 次数：e_t > q 的比例是否为 5%（Kupiec 似然比检验；重叠窗口用移动块 bootstrap；
     另用互不重叠的决策日做精确二项检验）；
  2. 幅度：超出时实际误差与预测 CVaR 之比；标准化误差 e_t/σ 的标准差是否为 1；
  3. 时间：超出集中在哪些时期，与“模型 − 规则”的样本外损失差是否相关。
期货序列：主结果用 step19 的合约级重建序列，同时报告原序列作对照。
输入：数据/滚动期货_合约级重建.csv（step19）、数据/基准_显著性_稳健性结果_修订版.xlsx（step6b）
输出：数据/基差风险_直接检验.xlsx
运行时间：约 10 秒。
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import model_core as m
import step6_benchmarks_tests_robustness as s6

P = dict(m.BASE)
H, ALPHA, BLOCK, NBOOT = P["H"], 0.95, 6, 5000
SUB = 20170101


def series(kind):
    df = s6.df
    if kind == "新序列（合约级重建）":
        r = pd.read_csv(os.path.join(m.DATA, "滚动期货_合约级重建.csv"), dtype={"date": str})
        assert (r["date"].to_numpy() == df["date"].astype(str).to_numpy()).all()
        return df["spot_price"].to_numpy(float), r["G_new"].to_numpy(float), r["F_new"].to_numpy(float)
    return df["spot_price"].to_numpy(float), df["G"].to_numpy(float), df["dominant_contract_price"].to_numpy(float)


def forecast(S, G, F, t0):
    """站在 t0：情景内的套保误差分布（与正文情景生成相同：过去每段 H 天、去均值）"""
    s, g, f = S[: t0 + 1], G[: t0 + 1], F[: t0 + 1]
    Rs = s[H:] / s[:-H] - 1
    Rg = (g[H:] - g[:-H]) / f[:-H]
    Rs, Rg = Rs - Rs.mean(), Rg - Rg.mean()
    dP, dG = s[-1] * Rs, f[-1] * Rg
    beta = np.cov(dP, dG)[0, 1] / np.var(dG, ddof=1)
    e = dP - beta * dG
    q = np.quantile(e, ALPHA)
    return beta, q, e[e >= q].mean(), e.std(ddof=1), e


def kupiec(x, n, p=1 - ALPHA):
    """无条件覆盖率检验：H0 为超出概率等于 p"""
    if x in (0, n):
        ll1 = 0.0
    else:
        ph = x / n
        ll1 = (n - x) * np.log(1 - ph) + x * np.log(ph)
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    return 2 * (ll1 - ll0), stats.chi2.sf(2 * (ll1 - ll0), 1)


def block_boot_rate(hits, rng):
    """移动块 bootstrap：超出率的 95% 区间，及“超出率 ≤ 5%”的单侧 p 值"""
    n = len(hits)
    starts = np.arange(n - BLOCK + 1)
    k = int(np.ceil(n / BLOCK))
    rates = np.empty(NBOOT)
    for b in range(NBOOT):
        idx = np.concatenate([np.arange(s0, s0 + BLOCK) for s0 in rng.choice(starts, k)])[:n]
        rates[b] = hits[idx].mean()
    centred = rates - hits.mean() + (1 - ALPHA)                    # 在 H0 下平移
    return np.percentile(rates, [2.5, 97.5]), np.mean(centred >= hits.mean())


def run(kind):
    S, G, F = series(kind)
    rows = []
    for t0 in s6.decision_dates(H, monthly=True):
        t1 = t0 + H
        beta, q, es, sd, e_sc = forecast(S, G, F, t0)
        e_real = (S[t1] - S[t0]) - beta * (G[t1] - G[t0])
        rows.append(dict(决策日=int(s6.df["date"][t0]), beta=beta, 预测95分位=q, 预测CVaR=es, 预测标准差=sd,
                         实际误差=e_real, 超出=int(e_real > q), 标准化误差=e_real / sd,
                         PIT=np.mean(e_sc <= e_real), 下尾超出=int(e_real < np.quantile(e_sc, 1 - ALPHA))))
    return pd.DataFrame(rows)


def summarise(d, kind, sample, rng):
    n, x = len(d), int(d["超出"].sum())
    lr, p_k = kupiec(x, n)
    ci, p_boot = block_boot_rate(d["超出"].to_numpy(float), rng)
    hit = d[d["超出"] == 1]
    return dict(序列=kind, 样本=sample, 决策数=n, 预期超出次数=round(n * (1 - ALPHA), 1), 实际超出次数=x,
                超出率=round(x / n, 3), 超出率_bootstrap区间=f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                Kupiec_p_假设独立=round(p_k, 4), bootstrap_p_单侧=round(p_boot, 4),
                下尾超出次数=int(d["下尾超出"].sum()),
                超出时_实际除以预测CVaR=round((hit["实际误差"] / hit["预测CVaR"]).mean(), 2) if x else np.nan,
                标准化误差_标准差=round(d["标准化误差"].std(ddof=1), 2),
                实际误差_均值=round(d["实际误差"].mean(), 1), 预测标准差_均值=round(d["预测标准差"].mean(), 1),
                实际误差_标准差=round(d["实际误差"].std(ddof=1), 1))


def nonoverlap(d, kind, sample):
    """互不重叠的决策日：每年 12 月（冬季决策），以及每隔 6 个月"""
    out = []
    for name, sel in [("每年12月", d["决策日"] % 10000 // 100 == 12),
                      ("每隔6个月", np.arange(len(d)) % 6 == 0)]:
        s = d[sel]
        n, x = len(s), int(s["超出"].sum())
        p = stats.binomtest(x, n, 1 - ALPHA, alternative="greater").pvalue
        out.append(dict(序列=kind, 样本=sample, 子样本=name, 决策数=n, 预期超出次数=round(n * (1 - ALPHA), 2),
                        实际超出次数=x, 精确二项检验_p_单侧=round(p, 4)))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rng = np.random.default_rng(P["SEED"])
    loss = pd.read_excel(os.path.join(m.DATA, "基准_显著性_稳健性结果_修订版.xlsx"), sheet_name="月度逐期明细")
    w = loss.pivot(index="决策日", columns="策略", values="超支_元每吨")
    gap = (w["model"] - w["storage_mv"]).rename("模型减规则_超支")
    summ, non, detail = [], [], {}
    for kind in ["新序列（合约级重建）", "原序列"]:
        d = run(kind).merge(gap, left_on="决策日", right_index=True, how="left")
        detail[kind] = d
        for sample, dd in [("全样本", d), ("2017 年起", d[d["决策日"] >= SUB])]:
            summ.append(summarise(dd.reset_index(drop=True), kind, sample, rng))
            non += nonoverlap(dd.reset_index(drop=True), kind, sample)
    summ, non = pd.DataFrame(summ), pd.DataFrame(non)
    print("【1. 超出次数与幅度】")
    print(summ.to_string(index=False))
    print("\n【2. 互不重叠的决策日（精确二项检验，H1：超出概率 > 5%）】")
    print(non.to_string(index=False))

    d = detail["新序列（合约级重建）"]
    print("\n【3. 超出发生在哪些决策日（新序列）】")
    print(d.loc[d["超出"] == 1, ["决策日", "预测95分位", "实际误差", "预测CVaR", "模型减规则_超支"]].round(1).to_string(index=False))
    r_all = stats.spearmanr(d["标准化误差"], d["模型减规则_超支"], nan_policy="omit")
    print(f"\n标准化套保误差与“模型 − 规则”超支的 Spearman 相关：{r_all.statistic:.3f}（p = {r_all.pvalue:.4f}）")
    print(f"超出的决策：模型 − 规则 平均 {d.loc[d['超出'] == 1, '模型减规则_超支'].mean():.1f} 元/吨；"
          f"未超出：{d.loc[d['超出'] == 0, '模型减规则_超支'].mean():.1f} 元/吨")

    out = os.path.join(m.DATA, "基差风险_直接检验.xlsx")
    with pd.ExcelWriter(out) as wr:
        summ.to_excel(wr, sheet_name="超出次数与幅度", index=False)
        non.to_excel(wr, sheet_name="互不重叠子样本", index=False)
        for k, v in detail.items():
            v.to_excel(wr, sheet_name=("逐期_新序列" if "新" in k else "逐期_原序列"), index=False)
    print("\n已保存：", out)
