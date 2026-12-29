# -*- coding: utf-8 -*-
"""
step27_bootstrap_full.py —— 样本外检验的完整报告（附录 C）

在 step22 的基础上补充两点：
  1. p 值按有限次数修正：p = (k + 1) / (B + 1)，k 为“中心化后的 bootstrap 差值 ≤ 观测差值”的次数。
     B = 1000 时最小可报告的 p 值是 1/1001 ≈ 0.001，所以 0 次超越写成 p ≤ 0.001，而不是 p = 0。
  2. 同时报告全样本（2015 年 12 月起，127 个决策日，含 2016 年短历史时期）和 2017 年起（114 个决策日）；
     块长 6 和 12 个月；统计量为平均超支、CVaR95、目标值（均值 + CVaR95）。
随机数种子与 step22 相同（2026），所以 2017 年起、块长 6 的差值和置信区间与 step22 一致。

需要先运行 step22（回测重构_<设定>.npz）。输出：数据/回测检验_完整.xlsx。运行时间：约 10–20 分钟。
"""
import os
import numpy as np
import pandas as pd
import model_core as m
import step22_backtest_redesign as s22

SETTINGS = ["K1", "K2", "K3", "K4", "SEP"]
STATS = ["平均超支", "CVaR95", "目标值_均值加CVaR"]

if __name__ == "__main__":
    rows, tests = [], []
    for setting in SETTINGS:
        z = np.load(os.path.join(m.DATA, f"回测重构_{setting}.npz"))
        dates = z["dates"]
        lab = f"共同预算 θ={s22.THETAS[setting]}" if setting in s22.THETAS else "分账户（稳健性）"
        for sample, sel in [("2017 年起", dates >= s22.SUB), ("全样本", np.ones(len(dates), bool))]:
            loss = {k: z[f"loss_{k}"][sel] for k in s22.STRATS}
            obs = {k: s22.metrics(loss[k]) for k in s22.STRATS}
            for k in s22.STRATS:
                rows.append(dict(设定=lab, 样本=sample, 决策日数=int(sel.sum()), 策略=s22.NAMES[k],
                                 **{a: round(obs[k][a], 1) for a in STATS}))
            for block in [6, 12]:
                bs = s22.bootstrap(loss, block, np.random.default_rng(2026))
                B = bs["model"].shape[0]
                for k in s22.STRATS:
                    if k == "model":
                        continue
                    d = bs["model"] - bs[k]
                    for j, stat in enumerate(STATS):
                        o = obs["model"][stat] - obs[k][stat]
                        lo, hi = np.percentile(d[:, j], [2.5, 97.5])
                        cnt = int(np.sum(d[:, j] - d[:, j].mean() <= o))
                        p = (cnt + 1) / (B + 1)
                        tests.append(dict(设定=lab, 样本=sample, 块长_月=block, 对比基准=s22.NAMES[k], 统计量=stat,
                                          模型减基准=round(o, 1), CI95=f"[{lo:.1f}, {hi:.1f}]",
                                          超越次数=cnt, B=B, 单侧p=round(p, 4),
                                          报告=("≤ 0.001" if cnt == 0 else f"{p:.3f}")))
            print(f"{lab}，{sample}：完成", flush=True)
    res, tst = pd.DataFrame(rows), pd.DataFrame(tests)
    out = os.path.join(m.DATA, "回测检验_完整.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        res.to_excel(w, sheet_name="结果", index=False)
        tst.to_excel(w, sheet_name="检验", index=False)
    pd.set_option("display.width", 250)
    key = tst[(tst["块长_月"] == 6) & (tst["统计量"] != "平均超支")]
    print(key.drop(columns=["块长_月", "B", "单侧p"]).to_string(index=False))
    print(f"\n已保存：{out}", flush=True)
    os._exit(0)
