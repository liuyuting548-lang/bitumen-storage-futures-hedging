# -*- coding: utf-8 -*-
"""
第十一步（修订版）：规则改用 step6b；FHS 改为乘法去均值，保证价格为正。
第十一步：过滤历史模拟（FHS）情景下的稳健性检验

动机：step8 发现，仓储成本高时模型少存货、多用期货，平均成本降低，但在价格暴涨期尾部更差。
一个可能的原因是：正文的历史模拟把过去所有时期一视同仁，没有反映“当前”的波动水平，低估了暴涨期的风险。
过滤历史模拟（FHS）先用波动率模型把历史收益“标准化”，再按决策日的当前波动率放大或缩小，
让情景随市场冷热变化。本程序检验：换成 FHS 情景后，
  (1) 正文结论（联合方案的尾部风险最低、模型与规则基本打平）是否仍成立；
  (2) 高仓储成本下，模型相对规则的表现是否改善。

波动率模型：EWMA（RiskMetrics，λ = 0.94），即 GARCH(1,1) 在 ω=0、α+β=1 时的特例；
只用决策日之前的数据，没有前视偏差。
注意：生意社现货是报价，约 45% 的交易日价格不变，用日收益估计的现货波动率在平稳期极低（年化 1–2%），
缩放比会被放大到 10 倍以上、情景失真。因此用连续交易的期货的 EWMA 波动率作为“市场波动水平”，
同时缩放现货与期货（等价于假设二者的波动随同一个市场状态变化，并保留它们之间的相对关系即基差结构）。
两种 FHS 情景：
  fhs_hw   波动率缩放历史模拟（Hull & White, 1998）：沿用正文“过去每一段 H 天”的变化，
           每段乘以 当前波动率 / 该段起点的波动率
  fhs_boot FHS 块 bootstrap（Barone-Adesi et al., 1999）：日收益除以当日波动率得到标准化残差，
           现货与期货成对抽取（保留二者相关性），按 20 天一块拼成 H 天，乘以当前波动率，生成 2000 个情景
两种情景都去均值（与正文一致，不押注价格方向）。

运行方法：在“终端”里进入“代码”文件夹，运行 python3 step11_fhs_robustness.py
（需要与 model_core.py、step6、step8 放在同一文件夹）
运行时间：约 4–6 分钟（2 种情景 × 4 档仓储成本）
输出（“数据”文件夹）：FHS_稳健性检验结果.xlsx
"""
import os
import time
import numpy as np
import pandas as pd
import model_core as m
import step6b_benchmarks_exposure as s6   # 修订版：规则按买方敞口 x_MV，受覆盖上限约束
import step8_rule_failure_oos as s8

BASE = dict(m.BASE)
SUB = 20170101
LAM = 0.94

# ============ 1. EWMA 波动率（整段序列一次算好；sig[t] 只用到第 t−1 天为止的数据） ============
SPOT, DOM, G = s6.SPOT, s6.DOM, s6.G
r_s = np.r_[0.0, SPOT[1:] / SPOT[:-1] - 1]            # r[t] = 第 t−1 天到第 t 天的收益
r_g = np.r_[0.0, (G[1:] - G[:-1]) / DOM[:-1]]


def ewma_sigma(r):
    sig2 = np.empty(len(r) + 1)
    sig2[:2] = np.var(r[1:21])                          # 用前 20 天初始化
    for t in range(2, len(r) + 1):
        sig2[t] = LAM * sig2[t - 1] + (1 - LAM) * r[t - 1] ** 2
    return np.sqrt(np.maximum(sig2, 1e-10))             # sig[t] = 对第 t 天收益的波动率预测，长度 N+1


SIG_G = ewma_sigma(r_g)          # 期货 EWMA 波动率 = 市场波动水平
SIG_S = SIG_G                    # 现货报价黏性大，不单独估计，与期货用同一个波动水平缩放
_orig_make_scen = s6.make_scen


def make_scen_fhs(t0, p, method="hist", demean=True, window=None):
    if method not in ("fhs_hw", "fhs_boot"):
        return _orig_make_scen(t0, p, method=method, demean=demean, window=window)
    H = p["H"]
    rng = np.random.default_rng(p["SEED"])
    cur_s, cur_g = SIG_S[t0 + 1], SIG_G[t0 + 1]           # 决策日对下一天的波动率预测
    if method == "fhs_hw":
        k = np.arange(0, t0 + 1 - H)                        # 每段 [k, k+H]
        Rs = SPOT[k + H] / SPOT[k] - 1
        Rg = (G[k + H] - G[k]) / DOM[k]
        # 对数收益缩放：避免简单收益乘以较大的缩放比后小于 −100%（出现负价格）
        Rs = np.expm1(np.log1p(Rs) * cur_s / SIG_S[k + 1])
        Rg = np.expm1(np.log1p(np.maximum(Rg, -0.99)) * cur_g / SIG_G[k + 1])
    else:
        idx_hist = np.arange(1, t0 + 1)
        zs = r_s[idx_hist] / SIG_S[idx_hist]
        zg = r_g[idx_hist] / SIG_G[idx_hist]
        zs, zg = zs - zs.mean(), zg - zg.mean()
        S, L = 2000, 20
        nb = int(np.ceil(H / L))
        starts = rng.integers(0, len(zs) - L, size=(S, nb))
        idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(S, -1)[:, :H]
        Rs = np.prod(1 + cur_s * zs[idx], axis=1) - 1
        Rg = np.prod(1 + cur_g * zg[idx], axis=1) - 1
    if demean:
        # 修订（任务 A1）：乘法去均值。缩放后再做加法去均值，会让 0.06% 的情景出现非正价格；
        # 除以 (1+R) 的均值同样使情景平均收益为 0，且价格始终为正。
        Rs, Rg = (1 + Rs) / (1 + Rs).mean() - 1, (1 + Rg) / (1 + Rg).mean() - 1
    P0, F0 = SPOT[t0], DOM[t0]
    D = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(len(Rs))))
    return dict(P0=P0, F0=F0, P=P0 * (1 + Rs), dG=F0 * Rg, D=D)


s6.make_scen = make_scen_fhs                                # 让 step6 的回测函数改用 FHS 情景

METHODS = [("波动率缩放历史模拟", "fhs_hw"), ("FHS 块 bootstrap", "fhs_boot")]
H_COSTS = [100, 200, 300, 400]

if __name__ == "__main__":
    t_start = time.time()
    rows, detail = [], []
    for mname, method in METHODS:
        for hc in H_COSTS:
            t = time.time()
            name = f"{mname}，h={hc}"
            wide, long = s6.run(dict(BASE, H_COST=hc), dict(method=method), monthly=True)
            long.insert(0, "设定", name)
            detail.append(long)
            r = s8.evaluate(name, wide[wide.index >= SUB], long, "2017 年起")
            rows += [r, s8.evaluate(name, wide, long, "全样本")]
            print(f"{name:<22} 完成（{time.time() - t:.0f} 秒） 2017 年起：模型 平均 {r['本模型_平均']:.1f} / 最坏20% {r['本模型_最坏20%']:.1f}；"
                  f"规则 {r['冬储 + 最小方差套保_平均']:.1f} / {r['冬储 + 最小方差套保_最坏20%']:.1f}；"
                  f"只期货最坏20% {r['最小方差套保（OLS）_最坏20%']:.1f}；差（综合）{r['模型−规则_综合']:+.1f}"
                  f"（p={r['模型−规则_综合_p']:.3f}）；模型平均冬储 {r['模型_平均冬储量_吨']} 吨", flush=True)

    res = pd.DataFrame(rows)
    short = res[res["样本"] == "2017 年起"][[
        "设定", "模型_平均冬储量_吨", "模型_平均期货手数",
        "本模型_平均", "冬储 + 最小方差套保_平均", "本模型_最坏20%", "冬储 + 最小方差套保_最坏20%",
        "最小方差套保（OLS）_最坏20%", "只冬储_最坏20%", "不套保_最坏20%",
        "模型−规则_综合", "模型−规则_综合_CI95", "模型−规则_综合_p"]]
    pd.set_option("display.width", 250)
    print("\n【简表：2017 年起】")
    print(short.to_string(index=False))
    out = os.path.join(m.DATA, "FHS_稳健性检验结果_修订版.xlsx")
    with pd.ExcelWriter(out) as w:
        short.to_excel(w, sheet_name="简表_2017起", index=False)
        res.to_excel(w, sheet_name="完整结果", index=False)
        pd.concat(detail).to_excel(w, sheet_name="逐期明细", index=False)
    print(f"\n全部完成！用时 {(time.time() - t_start) / 60:.1f} 分钟。结果已保存：{out}")
