# -*- coding: utf-8 -*-
"""
第十步（修订版）：读取 step6b 的结果（规则按买方敞口 x_MV 计算并受覆盖上限约束）。
第十步：追加保证金压力测试（回应审稿人：模型只约束了开仓保证金，持仓期间价格下跌要追加保证金，企业资金够不够？）

做法：对每个月度决策点、每种策略的期货持仓（来自 step6 的逐期明细），沿真实的每日价格路径逐日盯市：
  账户权益 E_t = 开仓保证金 + 10 × 手数 × (G_t − G_t0)        （G 为滚动主力合约累计盈亏，已处理换月）
  应有保证金 M_t = 保证金比例 × 当日主力价格 × 10 × 手数
  当 E_t < M_t 时须追加资金；持有期内需要额外准备的资金 = max_t (M_t − E_t)⁺
两种情形：
  A. 保证金比例保持 15%（正文设定）
  B. 压力情形：决策后交易所把保证金比例上调到 20%（2026 年就发生过从 11% 到 15% 的多次上调）
再与企业预留的保证金资金 B = 300 万元比较：开仓用掉一部分，剩下的是“缓冲”；看追加需求是否超出缓冲。
所有金额按预期用量 1 万吨的企业计算。

运行方法：先运行过 step6b（需要“数据/基准_显著性_稳健性结果_修订版.xlsx”），再 IDLE 打开本文件 → Run → Run Module
运行时间：约 10 秒
输出（“数据”文件夹）：追加保证金_压力测试结果.xlsx
"""
import os
import numpy as np
import pandas as pd
import model_core as m

BASE = dict(m.BASE)
SUB = 20170101
STRESS_RATE = 0.20
NAMES = {"model": "本模型", "storage_mv": "冬储 + 最小方差套保（规则）",
         "mv": "最小方差套保（只做期货）", "naive": "1:1 期货套保"}

df = m.load_data()
DATE = df["date"].to_numpy()
DOM = df["dominant_contract_price"].to_numpy(float)
G = df["G"].to_numpy(float)


def peak_call(t0, n, p, rate_after):
    """返回 (开仓保证金, 持有期内最多需要追加的资金, 期间期货最大亏损)，单位：元"""
    if n == 0:
        return 0.0, 0.0, 0.0
    L, H = p["LOT"], p["H"]
    t1 = min(t0 + H, len(df) - 1)
    im0 = p["M_RATE"] * DOM[t0] * L * n
    path = slice(t0, t1 + 1)
    pnl = L * n * (G[path] - G[t0])
    need = rate_after * DOM[path] * L * n - (im0 + pnl)
    need[0] = 0.0                                   # 开仓当天按正文比例交保证金
    return im0, max(need.max(), 0.0), max(-pnl.min(), 0.0)


if __name__ == "__main__":
    src = os.path.join(m.DATA, "基准_显著性_稳健性结果_修订版.xlsx")
    pos = pd.read_excel(src, sheet_name="月度逐期明细")
    pos = pos[pos["策略"].isin(NAMES)]
    idx = {d: i for i, d in enumerate(DATE)}

    rows = []
    for _, r in pos.iterrows():
        t0, n = idx[r["决策日"]], int(r["期货手数"])
        im0, callA, maxloss = peak_call(t0, n, BASE, BASE["M_RATE"])
        _, callB, _ = peak_call(t0, n, BASE, STRESS_RATE)
        buffer = BASE["B_MARGIN"] - im0
        rows.append({"决策日": r["决策日"], "策略": NAMES[r["策略"]], "期货手数": n,
                     "开仓保证金_万元": im0 / 1e4, "期间最大浮亏_万元": maxloss / 1e4,
                     "追加需求_15%_万元": callA / 1e4, "追加需求_20%_万元": callB / 1e4,
                     "缓冲_万元": buffer / 1e4,
                     "超出缓冲_15%": callA > buffer, "超出缓冲_20%": callB > buffer})
    det = pd.DataFrame(rows)

    def summarize(d, label):
        g = d.groupby("策略")
        s = pd.DataFrame({
            "样本": label,
            "决策点数": g.size(),
            "平均手数": g["期货手数"].mean().round(0),
            "平均开仓保证金_万元": g["开仓保证金_万元"].mean().round(0),
            "需要追加的决策点占比_%(15%)": (100 * g["追加需求_15%_万元"].apply(lambda x: (x > 0).mean())).round(1),
            "追加需求_中位数_万元(15%)": g["追加需求_15%_万元"].median().round(0),
            "追加需求_95分位_万元(15%)": g["追加需求_15%_万元"].quantile(0.95).round(0),
            "追加需求_最大_万元(15%)": g["追加需求_15%_万元"].max().round(0),
            "追加需求_95分位_万元(20%)": g["追加需求_20%_万元"].quantile(0.95).round(0),
            "追加需求_最大_万元(20%)": g["追加需求_20%_万元"].max().round(0),
            "超出300万预算缓冲_%(15%)": (100 * g["超出缓冲_15%"].mean()).round(1),
            "超出300万预算缓冲_%(20%)": (100 * g["超出缓冲_20%"].mean()).round(1),
        })
        return s.reindex([v for v in NAMES.values()]).reset_index()

    summ = pd.concat([summarize(det[det["决策日"] >= SUB], "2017 年起"), summarize(det, "全样本")])
    worst = (det[det["策略"] == NAMES["storage_mv"]].sort_values("追加需求_15%_万元", ascending=False)
             .head(10)[["决策日", "期货手数", "期间最大浮亏_万元", "追加需求_15%_万元", "追加需求_20%_万元", "缓冲_万元"]].round(0))
    pd.set_option("display.width", 250)
    print("【汇总】（金额：万元，按年用 1 万吨的企业）")
    print(summ.to_string(index=False))
    print("\n【规则策略追加需求最大的 10 个决策点】")
    print(worst.to_string(index=False))

    out = os.path.join(m.DATA, "追加保证金_压力测试结果_修订版.xlsx")
    with pd.ExcelWriter(out) as w:
        summ.to_excel(w, sheet_name="汇总", index=False)
        worst.to_excel(w, sheet_name="规则_追加最多的10期", index=False)
        det.round(1).to_excel(w, sheet_name="逐期明细", index=False)
    print(f"\n完成！结果已保存：{out}")
