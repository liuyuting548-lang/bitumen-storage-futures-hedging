# -*- coding: utf-8 -*-
"""
step38_base_date_table.py —— 论文表 3（基准决策日 2026-12-11 的各策略仓位与样本内目标值）

只是把表 3 用到的计算单独写成一个脚本，方便复现；不改变任何模型、参数或策略定义。
仓位由 bt_core.policies 给出（与回测相同的策略函数）；目标值 J = E[L] + CVaR95(L)
在决策日的情景上计算（样本内），L 为价格超支 C − P0·D。

运行：python3 step38_base_date_table.py      运行时间：约 10 秒
输出：屏幕打印 + 数据/v04_表3_基准日.xlsx
"""
import os
import numpy as np
import pandas as pd
import bt_core as bt
import step22_backtest_redesign as s22

p = dict(bt.BASEP)
t0 = len(bt.DEFAULT.SPOT) - 1                      # 最后一个交易日 = 基准决策日
sc = bt.scenarios(t0, p)
h, L, v, c = p["H_COST"], p["LOT"], p["V_SALVAGE"], p["C_FEE"]


def loss(q, n):
    P, dG, D = sc["P"], sc["dG"], sc["D"]
    y, z = np.maximum(D - q, 0), np.maximum(q - D, 0)
    C = (sc["P0"] + h) * q + P * y - v * P * z - L * n * dG + c * n
    return C - sc["P0"] * D


cvar = s22.cvar                                    # 与回测相同的 CVaR95 计算


rows = []
for setting, lab in [("SEP", "分账户（保证金 300 万元）"), ("K3", "共同预算 θ = 0.88")]:
    pol = bt.policies(sc, p, setting, len(bt.decision_dates(p["H"])) - 1, bt.STRATS)
    for k, (q, n) in pol.items():
        Lq = loss(q, n) / p["D_BAR"]                # 元 / 每吨计划需求
        rows.append(dict(设定=lab, 策略=bt.NAMES.get(k, k), 冬储_吨=round(q), 手数=int(n),
                         均值=round(Lq.mean(), 1), CVaR95=round(cvar(Lq), 1), J=round(Lq.mean() + cvar(Lq), 1)))
out = pd.DataFrame(rows)
print(f"基准决策日：P0 = {sc['P0']:.0f}，F0 = {sc['F0']:.0f}，情景数 = {len(sc['P'])}")
print(out.to_string(index=False))
os.makedirs("数据", exist_ok=True)
out.to_excel("数据/v04_表3_基准日.xlsx", index=False)
print("已保存：数据/v04_表3_基准日.xlsx")
os._exit(0)
