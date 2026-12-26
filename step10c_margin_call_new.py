# -*- coding: utf-8 -*-
"""
step10c_margin_call_new.py —— 追加保证金压力测试（新口径，替代 step10b）

与 step10b 的区别：
  1. 期货改用合约级重建序列（step19）：逐日盈亏 = 所持合约结算价的变化；
     应有保证金按“当日收盘后所持合约”的结算价计算（换月日用新合约的结算价）。
  2. 持仓来自 step22 的回测（回测重构_<设定>.npz），包括共同预算 θ = 0.59 / 0.88 / 1.18 和分账户。
  3. 缓冲：共同预算下 = 预留的追加保证金储备 r × F0 × 10 × 手数（r = 0.30）；
           分账户下 = 300 万元 − 开仓保证金（与 step10b 相同）。
  4. 另外报告“追加需求 ÷ 开仓时合约价值”的分布，用来检验 r = 0.30 是否够用。

逐日盯市（每个月度决策点、每种策略）：
  账户权益 E_t = 开仓保证金 + 10 × 手数 × (G_t − G_t0)
  应有保证金 M_t = 保证金比例 × 当日收盘后所持合约结算价 × 10 × 手数
  持有期内需要额外准备的资金 = max_t (M_t − E_t)⁺
两种情形：A. 保证金比例保持 15%；B. 决策后交易所上调到 20%。

需要先运行：step18（上期所沥青合约日行情.csv）、step19、step22。
输出：数据/追加保证金_新口径.xlsx。运行时间：约 10 秒。
"""
import os
import numpy as np
import pandas as pd
import model_core as m

P = dict(m.BASE)
L, H, RATE, B = P["LOT"], P["H"], P["M_RATE"], P["B_MARGIN"]
R_RES, STRESS, SUB = 0.30, 0.20, 20170101
SETTINGS = {"K2": "共同预算 θ=0.59", "K3": "共同预算 θ=0.88", "K4": "共同预算 θ=1.18", "SEP": "分账户"}
STRATS = {"model": "模型", "rule2": "全覆盖规则（枚举）", "rule": "先存满规则",
          "naive": "1:1 期货", "mv": "最小方差期货"}

# ---------- 数据 ----------
r = pd.read_csv(os.path.join(m.DATA, "滚动期货_合约级重建.csv"), dtype={"date": str})
c = pd.read_csv(os.path.join(m.DATA, "上期所沥青合约日行情.csv"), dtype={"date": str})
c["symbol"] = c["symbol"].str.upper()
settle = c.set_index(["date", "symbol"])["settle"]

DATE = r["date"].to_numpy()
G = r["G_new"].to_numpy(float)
F0_ARR = r["F_new"].to_numpy(float)                      # 当日所持合约结算价（开仓价）
# 收盘后所持合约：换月日为新合约
held_after = np.where(r["roll_after_close"].to_numpy() == 1, r["new_contract"], r["held"])
FM = np.array([settle[(d, h)] for d, h in zip(DATE, held_after)], float)
IDX = {int(d): i for i, d in enumerate(DATE)}


def mark_to_market(t0, n, rate_after):
    """返回 (开仓保证金, 期间需追加的最大资金, 期间最大浮亏)，单位：元"""
    if n <= 0:
        return 0.0, 0.0, 0.0
    t1 = min(t0 + H, len(DATE) - 1)
    im0 = RATE * F0_ARR[t0] * L * n
    path = slice(t0, t1 + 1)
    pnl = L * n * (G[path] - G[t0])
    need = rate_after * FM[path] * L * n - (im0 + pnl)
    need[0] = RATE * FM[t0] * L * n - im0          # 开仓日按正文比例；若当天收盘即换月，按新合约结算价补差
    return im0, max(need.max(), 0.0), max(-pnl.min(), 0.0)


rows = []
for key, sname in SETTINGS.items():
    z = np.load(os.path.join(m.DATA, f"回测重构_{key}.npz"), allow_pickle=True)
    for i, d in enumerate(z["dates"]):
        t0 = IDX[int(d)]
        for k, cname in STRATS.items():
            q, n = z[f"pos_{k}"][i]
            n = int(round(n))
            im0, callA, maxloss = mark_to_market(t0, n, RATE)
            _, callB, _ = mark_to_market(t0, n, STRESS)
            value0 = F0_ARR[t0] * L * n
            buffer = R_RES * value0 if key != "SEP" else B - im0
            rows.append({"设定": sname, "决策日": int(d), "策略": cname, "期货手数": n,
                         "开仓合约价值_万元": value0 / 1e4, "开仓保证金_万元": im0 / 1e4,
                         "期间最大浮亏_万元": maxloss / 1e4,
                         "追加需求_15%_万元": callA / 1e4, "追加需求_20%_万元": callB / 1e4,
                         "追加占合约价值_15%": callA / value0 if n else np.nan,
                         "追加占合约价值_20%": callB / value0 if n else np.nan,
                         "缓冲_万元": buffer / 1e4,
                         "超出缓冲_15%": (callA > buffer) if n else np.nan,
                         "超出缓冲_20%": (callB > buffer) if n else np.nan})
det = pd.DataFrame(rows)
for col in ["超出缓冲_15%", "超出缓冲_20%"]:
    det[col] = det[col].astype(float)


def summarize(d, label):
    d = d[d["期货手数"] > 0]
    g = d.groupby(["设定", "策略"], sort=False)
    s = pd.DataFrame({
        "样本": label,
        "决策点数": g.size(),
        "平均手数": g["期货手数"].mean().round(0),
        "平均开仓保证金_万元": g["开仓保证金_万元"].mean().round(0),
        "需要追加的占比_%": (100 * g["追加需求_15%_万元"].apply(lambda x: (x > 0).mean())).round(1),
        "追加_中位数_万元": g["追加需求_15%_万元"].median().round(0),
        "追加_95分位_万元": g["追加需求_15%_万元"].quantile(0.95).round(0),
        "追加_最大_万元": g["追加需求_15%_万元"].max().round(0),
        "追加占合约价值_95分位": g["追加占合约价值_15%"].quantile(0.95).round(3),
        "追加占合约价值_最大": g["追加占合约价值_15%"].max().round(3),
        "追加占合约价值_95分位(20%)": g["追加占合约价值_20%"].quantile(0.95).round(3),
        "覆盖95%所需总资金_倍开仓保证金": ((g["开仓保证金_万元"].mean() + g["追加需求_15%_万元"].quantile(0.95))
                                / g["开仓保证金_万元"].mean()).round(2),
        "超出缓冲_%(15%)": (100 * g["超出缓冲_15%"].mean()).round(1),
        "超出缓冲_%(20%)": (100 * g["超出缓冲_20%"].mean()).round(1),
    })
    return s.reset_index()


summ = pd.concat([summarize(det[det["决策日"] >= SUB], "2017 年起"), summarize(det, "全样本")])
worst = (det[(det["设定"] == "共同预算 θ=0.88") & (det["策略"] == "模型")]
         .sort_values("追加需求_15%_万元", ascending=False)
         .head(10)[["决策日", "期货手数", "期间最大浮亏_万元", "追加需求_15%_万元", "追加需求_20%_万元",
                    "追加占合约价值_15%", "缓冲_万元"]].round(3))

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("【汇总，2017 年起】（金额：万元，按年用 1 万吨的企业）")
print(summ[summ["样本"] == "2017 年起"].drop(columns="样本").to_string(index=False))
print("\n【共同预算 θ=0.88 下模型追加需求最大的 10 个决策点】")
print(worst.to_string(index=False))

out = os.path.join(m.DATA, "追加保证金_新口径.xlsx")
with pd.ExcelWriter(out) as w:
    summ.to_excel(w, sheet_name="汇总", index=False)
    worst.to_excel(w, sheet_name="模型_追加最多的10期", index=False)
    det.round(4).to_excel(w, sheet_name="逐期明细", index=False)
print(f"\n已保存：{out}")
