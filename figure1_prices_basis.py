# -*- coding: utf-8 -*-
"""
Figure 1: bitumen spot price, dominant SHFE futures price and basis (spot minus dominant futures), daily.
图 1：沥青现货价、主力期货价与基差（现货 − 主力期货），日度。

Run:   python3 figure1_prices_basis.py   (after step2_download_spot_history.py)
Input: 数据/沥青现货与基差_生意社_全部.csv
Output: 数据/Figure1_prices_basis.png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "数据")

df = pd.read_csv(os.path.join(DATA, "沥青现货与基差_生意社_全部.csv"))
df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
df = df.sort_values("date")
df["basis"] = df["spot_price"] - df["dominant_contract_price"]

BLUE, ORANGE, GREY = "#2a78d6", "#e8762c", "#555555"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

ax1.plot(df["date"], df["spot_price"], color=BLUE, lw=1.2, label="Spot (100ppi)")
ax1.plot(df["date"], df["dominant_contract_price"], color=ORANGE, lw=1.0, label="Dominant SHFE futures")
ax1.set_ylabel("Price (CNY/t)")
ax1.set_title("(a) Spot and dominant futures prices", loc="left")
ax1.legend(frameon=False, loc="upper left")
ax1.grid(axis="y", color="#e5e5e5", lw=0.6)

ax2.plot(df["date"], df["basis"], color=GREY, lw=0.9)
ax2.axhline(0, color="black", lw=0.6)
ax2.set_ylabel("Basis (CNY/t)")
ax2.set_title("(b) Basis: spot minus dominant futures", loc="left")
ax2.grid(axis="y", color="#e5e5e5", lw=0.6)

fig.tight_layout()
out = os.path.join(DATA, "Figure1_prices_basis.png")
fig.savefig(out, dpi=300)
print(f"Saved: {out}")
print(f"Sample: {df['date'].min().date()} to {df['date'].max().date()}, {len(df)} days; "
      f"mean basis {df['basis'].mean():.0f} CNY/t, s.d. {df['basis'].std():.0f} CNY/t")
