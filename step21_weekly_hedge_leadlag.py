# -*- coding: utf-8 -*-
"""
第二十一步（任务 C1）：现货报价不常更新时，套保比率是否被低估？现货和期货谁领先？

背景：生意社沥青基准价（山东 70#、市场价）约 45% 的交易日与前一天相同。
不常更新的价格会让短周期的现货收益“滞后”于期货，使日度回归低估现货与期货的同步性。
本程序：
1. 统计现货价格不变的比例（全样本、分年份）；
2. 在日、周、月和正文使用的 120 个交易日（约半年）四种期限上，估计套保比率 β 和相关系数 ρ；
3. 周度数据的领先滞后：现货周收益与期货 −4 至 +4 周收益的相关系数，以及包含滞后项的回归
   （Dimson 调整）：把期货当周和前几周的系数相加，得到修正后的 β。
期货使用 step19 的合约级重建序列，同时报告原序列作对照。
输出：数据/周度套保与领先滞后.xlsx。运行时间：约 5 秒。
"""
import os
import numpy as np
import pandas as pd
import model_core as m

H = m.BASE["H"]


def load():
    df = m.load_data()
    r = pd.read_csv(os.path.join(m.DATA, "滚动期货_合约级重建.csv"), dtype={"date": str})
    df["G_new"], df["F_new"] = r["G_new"].to_numpy(), r["F_new"].to_numpy()
    return df


def returns(df, G, F, idx):
    """在选定的日期 idx 上计算现货收益和滚动期货收益（以期初期货价格为分母）"""
    s, g, f = df["spot_price"].to_numpy(float)[idx], df[G].to_numpy(float)[idx], df[F].to_numpy(float)[idx]
    return s[1:] / s[:-1] - 1, (g[1:] - g[:-1]) / f[:-1]


def beta_rho(rs, rg):
    b = np.cov(rs, rg)[0, 1] / np.var(rg, ddof=1)
    return b, np.corrcoef(rs, rg)[0, 1], len(rs)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = load()
    s = df["spot_price"].to_numpy(float)
    same = pd.Series(np.r_[np.nan, s[1:] == s[:-1]], index=df["d"].dt.year)
    print(f"现货价格与前一交易日相同的比例：全样本 {np.nanmean(same):.3f}")
    print("分年份：", same.groupby(level=0).mean().round(2).to_dict())

    week_end = df.groupby(df["d"].dt.to_period("W-FRI")).tail(1).index.to_numpy()
    month_end = df.groupby(df["d"].dt.to_period("M")).tail(1).index.to_numpy()
    rows, ll_rows, dim_rows = [], [], []
    for lab, G, F in [("新序列（合约级重建）", "G_new", "F_new"), ("原序列", "G", "dominant_contract_price")]:
        g, f = df[G].to_numpy(float), df[F].to_numpy(float)
        # 四种期限（日、周、月为不重叠收益；120 天为正文使用的重叠收益）
        for horizon, idx in [("日", np.arange(len(df))), ("周", week_end), ("月", month_end)]:
            b, r, n = beta_rho(*returns(df, G, F, idx))
            rows.append(dict(期货序列=lab, 期限=horizon, beta=round(b, 3), 相关系数=round(r, 3), 观测数=n))
        rs = s[H:] / s[:-H] - 1
        rg = (g[H:] - g[:-H]) / f[:-H]
        b, r, n = beta_rho(rs, rg)
        rows.append(dict(期货序列=lab, 期限="120 天（正文，重叠）", beta=round(b, 3), 相关系数=round(r, 3), 观测数=n))

        # 周度领先滞后：corr(现货_t, 期货_{t+k})，k<0 表示期货在前（期货领先现货）
        rs_w, rg_w = returns(df, G, F, week_end)
        for k in range(-4, 5):
            if k < 0:
                c = np.corrcoef(rs_w[-k:], rg_w[:k])[0, 1]
            elif k > 0:
                c = np.corrcoef(rs_w[:-k], rg_w[k:])[0, 1]
            else:
                c = np.corrcoef(rs_w, rg_w)[0, 1]
            ll_rows.append(dict(期货序列=lab, 期货相对现货的周数=k, 相关系数=round(c, 3)))

        # Dimson 回归：现货周收益对期货当周及前 L 周收益回归，系数之和为修正 β
        for L in [0, 1, 2, 4]:
            X = np.column_stack([rg_w[L - j: len(rg_w) - j] for j in range(L + 1)])
            y = rs_w[L:]
            Xc = np.column_stack([np.ones(len(y)), X])
            params, *_ = np.linalg.lstsq(Xc, y, rcond=None)
            coef = params[1:]
            r2 = 1 - np.sum((y - Xc @ params) ** 2) / np.sum((y - y.mean()) ** 2)
            dim_rows.append(dict(期货序列=lab, 包含的滞后周数=L, 当周系数=round(coef[0], 3),
                                 滞后项系数=", ".join(f"{c:.3f}" for c in coef[1:]) or "—",
                                 系数之和_修正beta=round(coef.sum(), 3), R2=round(r2, 3)))

    t1, t2, t3 = pd.DataFrame(rows), pd.DataFrame(ll_rows), pd.DataFrame(dim_rows)
    print("\n【1. 不同期限的套保比率和相关系数】")
    print(t1.to_string(index=False))
    print("\n【2. 周度领先滞后相关（负数周 = 期货在前，即期货领先现货）】")
    print(t2.pivot(index="期货相对现货的周数", columns="期货序列", values="相关系数").to_string())
    print("\n【3. Dimson 回归（周度）：现货收益对期货当周和前几周收益】")
    print(t3.to_string(index=False))
    out = os.path.join(m.DATA, "周度套保与领先滞后.xlsx")
    with pd.ExcelWriter(out) as w:
        t1.to_excel(w, sheet_name="不同期限beta", index=False)
        t2.to_excel(w, sheet_name="周度领先滞后", index=False)
        t3.to_excel(w, sheet_name="Dimson回归", index=False)
    print("\n已保存：", out)
