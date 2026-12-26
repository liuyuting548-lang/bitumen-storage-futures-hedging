# -*- coding: utf-8 -*-
"""
第十八步（任务 C2）：下载上期所沥青全部合约的逐日行情

用途：重建滚动期货收益需要合约级数据——每天每个沥青合约的结算价、前结算价、成交量和持仓量。
数据来源：AKShare 的 futures_daily（上期所官方日行情），一天一个请求。
下载的日期：与正文数据相同的 3,204 个交易日（读取“数据/沥青现货与基差_生意社_全部.csv”的日期）。

运行前：在海外需要打开能访问国内网站的 VPN（例如 QuickFox 的智能模式）。
运行时间：约 1 小时。可以断点续传：中途中断或出错后再运行，会跳过已经下载的日期。
输出（“数据”文件夹）：
  上期所沥青合约日行情.csv    每天每个沥青合约一行
  上期所沥青合约日行情_失败日期.txt   两轮重试后仍失败的日期（正常情况下为空）
"""
import os
import socket
import time
import pandas as pd
import akshare as ak

socket.setdefaulttimeout(30)          # 每次联网请求最多等 30 秒
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "数据")
OUT = os.path.join(DATA, "上期所沥青合约日行情.csv")
FAIL = os.path.join(DATA, "上期所沥青合约日行情_失败日期.txt")
COLS = ["symbol", "date", "open", "high", "low", "close", "volume",
        "open_interest", "turnover", "settle", "pre_settle", "variety"]


def trading_dates():
    df = pd.read_csv(os.path.join(DATA, "沥青现货与基差_生意社_全部.csv"), usecols=["date"])
    return [str(d) for d in df["date"]]


def done_dates():
    if not os.path.exists(OUT):
        return set()
    return set(pd.read_csv(OUT, usecols=["date"], dtype=str)["date"])


def fetch(day):
    df = ak.futures_daily(start_date=day, end_date=day, market="SHFE")
    bu = df[df["variety"].astype(str).str.upper() == "BU"].copy()
    bu["date"] = day
    return bu.reindex(columns=COLS)


def run_pass(days, label):
    failed = []
    t0 = time.time()
    for i, day in enumerate(days, 1):
        try:
            bu = fetch(day)
            if bu.empty:
                raise ValueError("当天没有沥青合约")
            bu.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False, encoding="utf-8-sig")
        except Exception as e:
            failed.append(day)
            print(f"  {day} 失败：{type(e).__name__}: {str(e)[:80]}")
        if i % 50 == 0 or i == len(days):
            left = (time.time() - t0) / i * (len(days) - i) / 60
            print(f"{label}：已完成 {i}/{len(days)}，失败 {len(failed)}，预计还需 {left:.0f} 分钟")
        time.sleep(0.5)
    return failed


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    all_days = trading_dates()
    todo = [d for d in all_days if d not in done_dates()]
    print(f"共 {len(all_days)} 个交易日，已下载 {len(all_days) - len(todo)} 个，本次要下载 {len(todo)} 个。")
    failed = run_pass(todo, "第一轮") if todo else []
    if failed:
        print(f"\n第一轮有 {len(failed)} 个日期失败，等 30 秒后重试……")
        time.sleep(30)
        failed = run_pass(failed, "重试")
    with open(FAIL, "w", encoding="utf-8") as f:
        f.write("\n".join(failed))

    d = pd.read_csv(OUT, dtype={"date": str, "symbol": str})
    print(f"\n全部完成！共 {d['date'].nunique()} 个交易日、{d['symbol'].nunique()} 个合约、{len(d)} 行。")
    print(f"日期范围：{d['date'].min()} 至 {d['date'].max()}；仍然失败的日期：{len(failed)} 个。")
    print("结果已保存：", OUT)
