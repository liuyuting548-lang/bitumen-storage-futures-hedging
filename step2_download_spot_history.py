# -*- coding: utf-8 -*-
"""
第二步：从生意社下载沥青现货价格与基差的完整历史（2013年10月至今）
运行方法：和第一步一样，在 IDLE 里打开本文件，按 F5（或 Run → Run Module）
说明：
  - 数据源需要逐个交易日抓取，全部下载大约需要 1 小时左右，请保持电脑不休眠、网络连接。
  - 按月份分段保存，每下载完一个月就会显示一行进度。
  - 中途断了没关系，重新运行会自动跳过已下载完的月份，接着下载。
  - 全部完成后，会合并成一个总文件：沥青现货与基差_生意社_全部.csv
"""
import os
import socket
import datetime
import warnings
import pandas as pd
import akshare as ak

warnings.filterwarnings("ignore")   # 不再显示“非交易日”之类的红色提示
socket.setdefaulttimeout(30)        # 网络请求最多等 30 秒，避免一直卡住

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "数据", "生意社分月")
os.makedirs(OUT, exist_ok=True)
# Data end date used in the paper. Use datetime.date.today() to extend the sample.
today = datetime.date(2026, 12, 11)

# 生成要下载的月份列表：2013年10月 到 本月
months = []
y, m = 2013, 10
while (y, m) <= (today.year, today.month):
    months.append((y, m))
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)

print(f"共需下载 {len(months)} 个月的数据，开始……\n")
for i, (y, m) in enumerate(months, start=1):
    path = os.path.join(OUT, f"{y}-{m:02d}.csv")
    is_current = (y, m) == (today.year, today.month)
    if os.path.exists(path) and not is_current:
        continue  # 已下载过的月份直接跳过
    start = datetime.date(y, m, 1)
    nxt = datetime.date(y + (m == 12), 1 if m == 12 else m + 1, 1)
    end = min(nxt - datetime.timedelta(days=1), today)
    try:
        df = ak.futures_spot_price_daily(
            start_date=start.strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"), symbols="BU"
        )
        n = 0 if df is None else len(df)
        if n > 0:
            df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"[{i}/{len(months)}] {y}年{m:02d}月：{n} 个交易日")
    except Exception as e:
        print(f"[{i}/{len(months)}] {y}年{m:02d}月 出错：{type(e).__name__}: {str(e)[:150]}")
        print("  （先跳过，全部跑完后再运行一次本程序，会自动补下载出错的月份）")

# 合并
files = sorted(f for f in os.listdir(OUT) if f.endswith(".csv"))
if files:
    all_df = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in files], ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["date"]).sort_values("date")
    final = os.path.join(os.path.dirname(OUT), "沥青现货与基差_生意社_全部.csv")
    all_df.to_csv(final, index=False, encoding="utf-8-sig")
    print("\n" + "#" * 60)
    print(f"合并完成：共 {len(all_df)} 个交易日，{all_df['date'].min()} 至 {all_df['date'].max()}")
    print(f"文件：{final}")
    print("#" * 60)
