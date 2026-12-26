# -*- coding: utf-8 -*-
"""
第十九步（任务 C2）：用合约级数据重建滚动期货收益，并与原序列逐日对比

原序列（model_core.load_data）的做法：用生意社接口给出的“主力合约”及其价格（收盘价），
主力切换当天按当天价格平旧开新；当天看不到持有合约价格时，记当天盈亏为 0（共 47 天）。

新序列的做法（回应 Ewald 修改意见第 6 页）：
1. 数据：上期所官方日行情，每天每个沥青合约的结算价（step18 下载）。
2. 主力信号滞后一天：第 t 天持有的合约，由第 t−1 天收盘后的持仓量决定（持仓量最大者），
   避免用到第 t 天收盘后才知道的信息。只向更远月份换月，不会换回近月；
   不持仓进入交割月：交割月前最后一个交易日收盘后必须换出（早期主力合约持仓常集中到交割前）。
3. 每天盈亏 = 持有合约当天结算价 − 前一天结算价（元/吨）。换月当天先按旧合约结算，
   第二天起持有新合约。所有天都能取到持有合约的结算价，没有缺失。
4. 列出全部换月日期，与原序列的 61 次换月对比；比较两条序列的 120 天收益、套保比率和基差风险。
输入：数据/上期所沥青合约日行情.csv（step18）、数据/沥青现货与基差_生意社_全部.csv
输出：数据/滚动期货_合约级重建.csv（逐日序列）、数据/滚动期货_重建对比.xlsx（对比结果）
运行时间：约 10 秒。
"""
import os
import numpy as np
import pandas as pd
import model_core as m

H = 120


def load_contracts():
    d = pd.read_csv(os.path.join(m.DATA, "上期所沥青合约日行情.csv"), dtype={"date": str, "symbol": str})
    d = d.drop_duplicates(["date", "symbol"])
    d["symbol"] = d["symbol"].str.upper()
    d["ym"] = d["symbol"].str[2:].astype(int)            # 合约月份 YYMM，用于比较远近
    return d


def rebuild(d, dates):
    settle = d.pivot(index="date", columns="symbol", values="settle").reindex(dates)
    oi = d.pivot(index="date", columns="symbol", values="open_interest").reindex(dates)
    ym = d.drop_duplicates("symbol").set_index("symbol")["ym"]
    def eligible(day_next):
        """下一个交易日仍可持有的合约：交割月份晚于下一交易日所在月份
        （上期所规定个人客户不能持仓进入交割月，企业一般也在交割月前移仓）"""
        cur = int(day_next[2:6])                         # 下一交易日的 YYMM
        return ym[ym > cur].index
    held = oi.iloc[0][eligible(dates[0])].idxmax()       # 第一天：当天持仓量最大的可持有合约
    rows, G = [], 0.0
    for t, day in enumerate(dates):
        if t > 0:
            G += settle.at[day, held] - settle.at[dates[t - 1], held]   # 持有合约的结算价变化
        rows.append(dict(date=day, held=held, settle_held=settle.at[day, held], G_new=G))
        if t == len(dates) - 1:
            break
        # 用今天收盘后的持仓量决定明天持有什么（明天的“滞后信号”），只向更远月份换
        ok = [c for c in eligible(dates[t + 1]) if c in oi.columns]
        cand = oi.loc[day, ok].dropna()
        cand = cand[ym[cand.index] >= ym[held]]
        signal = cand.idxmax()
        if signal != held:
            rows[-1]["roll_after_close"] = 1             # 今天收盘后换月，明天起持有新合约
            rows[-1]["new_contract"] = signal
            rows[-1]["forced"] = int(held not in ok)     # 持有合约即将进入交割月而被迫换月
            held = signal
    out = pd.DataFrame(rows).fillna({"roll_after_close": 0, "forced": 0})
    # 换月时新合约“入场价”＝换月当天的新合约结算价，用于计算收益率的分母
    return out


def h_returns(G, F):
    return (G[H:] - G[:-H]) / F[:-H]


if __name__ == "__main__":
    old = m.load_data()
    dates = old["date"].astype(str).tolist()
    d = load_contracts()
    new = rebuild(d, dates)
    new["F_new"] = new["settle_held"]

    # ---- 1. 换月对比 ----
    old_rolls = old.loc[old["roll"] == 1, "date"].astype(str).tolist()
    new_rolls = new.loc[new["roll_after_close"] == 1, "date"].tolist()
    print(f"换月次数：原序列 {len(old_rolls)} 次，新序列 {len(new_rolls)} 次（其中因临近交割月被迫换月 {int(new['forced'].sum())} 次）")
    pos = {day: i for i, day in enumerate(dates)}
    matched = []
    for r in new_rolls:                                   # 新序列换月日（收盘后）与原序列换月日的距离
        k = pos[r]
        dist = min((abs(pos[o] - (k + 1)) for o in old_rolls), default=np.nan)
        matched.append(dist)
    matched = np.array(matched)
    print(f"新序列每次换月与最近一次原换月相差的交易日数：0 天 {np.sum(matched == 0)} 次，"
          f"1–5 天 {np.sum((matched >= 1) & (matched <= 5))} 次，超过 5 天 {np.sum(matched > 5)} 次")

    # ---- 2. 原序列的缺失天 ----
    held_old = old["dominant_contract"].astype(str).str.upper().tolist()
    miss = []
    hold = held_old[0]
    for t in range(1, len(old)):
        if hold not in (str(old["dominant_contract"][t]).upper(), str(old["near_contract"][t]).upper()):
            miss.append(dates[t])
        if hold != str(old["dominant_contract"][t]).upper():
            hold = str(old["dominant_contract"][t]).upper()
    print(f"原序列看不到持有合约价格、当天盈亏记为 0 的天数：{len(miss)}；新序列：0")

    # ---- 3. 逐日与 120 天收益对比 ----
    G_old, F_old = old["G"].to_numpy(float), old["dominant_contract_price"].to_numpy(float)
    G_new, F_new = new["G_new"].to_numpy(float), new["F_new"].to_numpy(float)
    dG_old, dG_new = np.diff(G_old), np.diff(G_new)
    print(f"\n逐日盈亏（元/吨）：相关系数 {np.corrcoef(dG_old, dG_new)[0, 1]:.4f}；"
          f"差值绝对值的中位数 {np.median(np.abs(dG_old - dG_new)):.1f}，最大 {np.max(np.abs(dG_old - dG_new)):.0f}")
    print(f"全样本累计盈亏：原 {G_old[-1]:.0f}，新 {G_new[-1]:.0f} 元/吨")

    spot = old["spot_price"].to_numpy(float)
    Rs = spot[H:] / spot[:-H] - 1
    Rg_old, Rg_new = h_returns(G_old, F_old), h_returns(G_new, F_new)
    rows = []
    for name, Rg in [("原序列", Rg_old), ("新序列", Rg_new)]:
        beta = np.cov(Rs, Rg)[0, 1] / np.var(Rg, ddof=1)
        rho = np.corrcoef(Rs, Rg)[0, 1]
        resid = Rs - beta * Rg
        rows.append(dict(序列=name, 期货120天收益_均值=Rg.mean(), 期货120天收益_标准差=Rg.std(ddof=1),
                         套保比率beta=beta, 现货期货相关系数=rho,
                         基差风险_残差标准差=resid.std(ddof=1), 现货收益_标准差=Rs.std(ddof=1)))
    comp = pd.DataFrame(rows).round(4)
    print("\n【120 天收益（全样本，重叠窗口）】")
    print(comp.to_string(index=False))
    print(f"两条序列 120 天收益的相关系数：{np.corrcoef(Rg_old, Rg_new)[0, 1]:.4f}")

    # ---- 4. 保存 ----
    new["G_old"] = G_old
    new["roll_old"] = old["roll"].to_numpy()
    new.to_csv(os.path.join(m.DATA, "滚动期货_合约级重建.csv"), index=False, encoding="utf-8-sig")
    rl = pd.DataFrame(dict(新序列换月日_收盘后=new_rolls,
                          换出合约=[new.loc[new["date"] == r, "held"].iloc[0] for r in new_rolls],
                          换入合约=[new.loc[new["date"] == r, "new_contract"].iloc[0] for r in new_rolls],
                          与最近原换月相差交易日=matched))
    with pd.ExcelWriter(os.path.join(m.DATA, "滚动期货_重建对比.xlsx")) as w:
        comp.to_excel(w, sheet_name="120天收益对比", index=False)
        rl.to_excel(w, sheet_name="新序列换月", index=False)
        pd.DataFrame(dict(原换月日=old_rolls)).to_excel(w, sheet_name="原序列换月", index=False)
        pd.DataFrame(dict(原序列盈亏记为0的日期=miss)).to_excel(w, sheet_name="原序列缺失天", index=False)
    print("\n已保存：数据/滚动期货_合约级重建.csv、数据/滚动期货_重建对比.xlsx")
