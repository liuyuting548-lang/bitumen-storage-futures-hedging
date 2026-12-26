# -*- coding: utf-8 -*-
"""
第十七步（任务 C2 的可行性测试，第 3 版）：AKShare 能否取到沥青每个合约的逐日结算价？

第 1 版的结果：
  - get_futures_daily 在 AKShare 1.20.31 起改名为 futures_daily，本版改用新名字；
  - 新浪单合约接口只能取到未到期或近期的合约（BU2606 可以，BU1406、BU1812 取不到）。
第 2 版卡在 interface_info（联网查说明文档），第 3 版去掉这一步，并给每次请求设 30 秒上限。
本版测试上期所官方日行情 futures_daily：抽查 2013、2018、2022、2026 年各一天。
如果参数又有变化，程序会打印该函数的参数说明，便于修改。
运行时间：约 1 分钟（需要联网）。结果只打印在屏幕上，不保存文件。
"""
import inspect
import socket
import time
import akshare as ak
import pandas as pd

socket.setdefaulttimeout(30)   # 每次联网请求最多等 30 秒，超时就报错并继续
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("AKShare 版本：", ak.__version__)

fn = getattr(ak, "futures_daily", None)
if fn is None:
    raise SystemExit("这个版本里没有 futures_daily，请截图发回。")
print("futures_daily 的参数：", inspect.signature(fn))
# 第 3 版：去掉 interface_info（它会联网查说明文档，在英国容易卡住）


def call(day):
    """按几种可能的参数写法依次尝试"""
    tries = [dict(start_date=day, end_date=day, market="SHFE"),
             dict(start_date=day, end_date=day, exchange="SHFE"),
             dict(date=day, market="SHFE")]
    last = None
    for kw in tries:
        try:
            return fn(**kw), kw
        except TypeError as e:
            last = e
    raise last


print("\n【A. 上期所日行情 futures_daily】")
for day in ["20131009", "20180601", "20221201", "20261211"]:
    try:
        df, kw = call(day)
        vcol = next((c for c in ["variety", "品种"] if c in df.columns), None)
        scol = next((c for c in ["symbol", "合约", "代码"] if c in df.columns), None)
        if vcol is not None:
            bu = df[df[vcol].astype(str).str.upper() == "BU"]
        elif scol is not None:
            bu = df[df[scol].astype(str).str.upper().str.startswith("BU")]
        else:
            bu = df.iloc[0:0]
        print(f"\n{day}（参数 {kw}）：全部 {len(df)} 行，其中沥青 {len(bu)} 个合约；列：{list(df.columns)}")
        if len(bu):
            print(bu.head(12).to_string(index=False))
    except Exception as e:
        print(f"{day}：出错 -> {type(e).__name__}: {e}")
    time.sleep(1)

print("\n测试完成。请把整个窗口的输出截图发回。")
