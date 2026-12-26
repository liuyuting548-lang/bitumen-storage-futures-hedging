# -*- coding: utf-8 -*-
"""
step24b_storage_paths.py —— 冬储量随持有成本的变化（论文图 3 的数据）

在基准决策日（2026-12-11），对 h = 0, 50, 100, 200, 300, 400, 600 元/吨，
用完整模型（整数手、手续费、需求不确定）求最优冬储量，资金设定为：
  共同预算 θ = 0.59 / 0.88 / 1.18，以及分账户（保证金 300 万元）。
输出：数据/冬储路径.csv（每算完一次就写入一行，中途停下也不会丢失已算出的结果）。
运行时间：约 10 秒。算完后程序会自动退出。
"""
import os
import csv
import time
import model_core as m
import step22_backtest_redesign as s22
import step24_critical_holding_cost as s24

H_GRID = [0, 50, 100, 200, 300, 400, 600]
SETTINGS = [("共同预算 θ=0.59", dict(budget="common", K=0.59 * s22.P0_BAR * s24.P["D_BAR"])),
            ("共同预算 θ=0.88", dict(budget="common", K=0.88 * s22.P0_BAR * s24.P["D_BAR"])),
            ("共同预算 θ=1.18", dict(budget="common", K=1.18 * s22.P0_BAR * s24.P["D_BAR"])),
            ("分账户", dict(budget="margin"))]

if __name__ == "__main__":
    out = os.path.join(m.DATA, "冬储路径.csv")
    print("开始计算，共 28 次求解……", flush=True)
    base = s22.scenarios(s24.T_END, s24.P)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["设定", "持有成本", "最优冬储_吨"])
        for name, kw in SETTINGS:
            for h in H_GRID:
                t = time.time()
                q = round(s24.solve(base, s24.P, h, integer=True, **kw))
                w.writerow([name, h, q])
                f.flush()
                print(f"  {name}，h = {h}：冬储 {q} 吨（用时 {time.time() - t:.1f} 秒）", flush=True)
    print("\n已保存：", out, flush=True)
    os._exit(0)          # 直接退出，避免求解器在程序结束时卡住
