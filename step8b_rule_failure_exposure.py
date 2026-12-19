# -*- coding: utf-8 -*-
"""
第八步（修订版，任务 A4）：规则改用 step6b 的买方敞口基准；其余与 step8 相同。
第八步：样本外检验“简单规则什么时候失效”

论文第 5 节（样本内）发现：在以下条件下，模型的最优方案会偏离“存满仓库 + 剩余部分按最小方差比率套保”的简单规则：
  · 仓储成本 h 较高（约 200 元/吨以上）
  · 可用于保证金的资金 B 不足
  · 需求不确定性大
本程序把这些条件放到“只用当时数据决策、半年后用真实价格结算”的月度样本外回测里，检验：
  在这些条件下，模型是否真的比简单规则更好？好多少？是否显著？

比较的策略（与 step6 一致）：
  model       本模型（均值-CVaR，每次按当前参数重新求解）
  storage_mv  简单规则：存满仓库 + 剩余部分按最小方差比率套保（规则本身不随 h、需求波动变化）
  mv          只做期货：全部预期用量按最小方差比率套保
  storage     只冬储
  nohedge     不套保

评价指标（单位：元/吨，越低越好）：
  平均超支、最坏 20% 平均超支，以及“综合 = 平均 + 最坏 20%”（与模型的目标“期望成本 + λ×CVaR”、λ=1 对应）
显著性：模型 − 规则，移动块 bootstrap（块长 6 个月，5000 次），单侧 p 值（H0：模型不比规则好）
主口径用 2017 年起的子样本（至少 3 年期货历史数据，见论文 5.3 节），全样本一并报告。

运行方法：IDLE 打开本文件 → Run → Run Module（需要和 model_core.py、step6_benchmarks_tests_robustness.py 放在同一文件夹）
运行时间：约 10–15 分钟（9 组设定，每组把月度回测完整重跑一遍），屏幕会逐组显示进度
输出（“数据”文件夹）：规则失效_样本外检验结果.xlsx
"""
import os
import time
import numpy as np
import pandas as pd
import model_core as m
import step6b_benchmarks_exposure as s6   # 修订版：规则按买方敞口 x_MV 计算并受覆盖上限约束

BASE = dict(m.BASE)
SUB = 20170101
HIST = dict(method="hist")
B_BOOT = 5000

# 设定：(名称, 相对正文基准参数的改动)
SETTINGS = [
    ("正文设定（h=100）", {}),
    ("仓储成本 h=200", dict(H_COST=200)),
    ("仓储成本 h=300", dict(H_COST=300)),
    ("仓储成本 h=400", dict(H_COST=400)),
    ("保证金资金 B=100万", dict(B_MARGIN=1_000_000)),
    ("保证金资金 B=50万", dict(B_MARGIN=500_000)),
    ("h=300 且 B=100万", dict(H_COST=300, B_MARGIN=1_000_000)),
    ("需求波动 0.40", dict(D_CV=0.40)),
    ("需求波动 0.40 且 h=200", dict(D_CV=0.40, H_COST=200)),
]
STRATS = ["model", "storage_mv", "mv", "storage", "nohedge"]


def tail(x):
    return s6.tail(np.asarray(x))


def boot_model_vs_rule(a, b, rng):
    """a = 模型，b = 规则（逐期配对）。返回 平均、最坏20%、综合 三个差值（模型 − 规则）的观测值、95% 区间、单侧 p 值"""
    n, L = len(a), s6.BLOCK
    nb = int(np.ceil(n / L))
    stat = lambda x, y: np.array([x.mean() - y.mean(), tail(x) - tail(y),
                                  (x.mean() + tail(x)) - (y.mean() + tail(y))])
    obs = stat(a, b)
    bs = np.empty((B_BOOT, 3))
    for i in range(B_BOOT):
        st = rng.integers(0, n - L + 1, nb)
        idx = (st[:, None] + np.arange(L)).ravel()[:n]
        bs[i] = stat(a[idx], b[idx])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    p = np.mean(bs - bs.mean(axis=0) <= obs, axis=0)   # 以 0 为中心平移后的单侧 p 值
    return obs, lo, hi, p


def evaluate(name, wide, long, sample):
    rng = np.random.default_rng(2026)
    row = {"设定": name, "样本": sample, "决策点数": len(wide)}
    for k in STRATS:
        x = wide[k].to_numpy()
        row[f"{s6.NAMES[k]}_平均"] = round(x.mean(), 1)
        row[f"{s6.NAMES[k]}_最坏20%"] = round(tail(x), 1)
        row[f"{s6.NAMES[k]}_综合"] = round(x.mean() + tail(x), 1)
    obs, lo, hi, p = boot_model_vs_rule(wide["model"].to_numpy(), wide["storage_mv"].to_numpy(), rng)
    for j, lab in enumerate(["平均", "最坏20%", "综合"]):
        row[f"模型−规则_{lab}"] = round(obs[j], 1)
        row[f"模型−规则_{lab}_CI95"] = f"[{lo[j]:.1f}, {hi[j]:.1f}]"
        row[f"模型−规则_{lab}_p"] = round(p[j], 4)
    mod = long[(long["策略"] == "model") & (long["决策日"].isin(wide.index))]
    row["模型_平均冬储量_吨"] = round(mod["冬储量_吨"].mean())
    row["模型_平均期货手数"] = round(mod["期货手数"].mean())
    row["模型偏离规则的决策点占比_%"] = round(100 * (mod["冬储量_吨"] < BASE["Q_MAX"] - 1).mean(), 1)
    return row


if __name__ == "__main__":
    t_start = time.time()
    rows, detail = [], []
    for name, chg in SETTINGS:
        t = time.time()
        p = dict(BASE, **chg)
        wide, long = s6.run(p, HIST, monthly=True)
        long.insert(0, "设定", name)
        detail.append(long)
        r = evaluate(name, wide[wide.index >= SUB], long, "2017 年起")
        rows += [r, evaluate(name, wide, long, "全样本")]
        print(f"{name:<22} 完成（{time.time() - t:.0f} 秒） 2017 年起：模型综合 {r['本模型_综合']:.1f}，"
              f"规则综合 {r['冬储 + 最小方差套保_综合']:.1f}，差 {r['模型−规则_综合']:+.1f}（p={r['模型−规则_综合_p']:.3f}），"
              f"模型平均冬储 {r['模型_平均冬储量_吨']} 吨")

    res = pd.DataFrame(rows)
    # 简表：每组设定一行（2017 年起），便于直接放进论文
    short = res[res["样本"] == "2017 年起"][[
        "设定", "决策点数", "模型_平均冬储量_吨", "模型_平均期货手数", "模型偏离规则的决策点占比_%",
        "本模型_平均", "冬储 + 最小方差套保_平均", "本模型_最坏20%", "冬储 + 最小方差套保_最坏20%",
        "最小方差套保（OLS）_最坏20%", "模型−规则_综合", "模型−规则_综合_CI95", "模型−规则_综合_p"]]
    print("\n【简表：2017 年起】")
    print(short.to_string(index=False))

    out = os.path.join(m.DATA, "规则失效_样本外检验结果_修订版.xlsx")
    with pd.ExcelWriter(out) as w:
        short.to_excel(w, sheet_name="简表_2017起", index=False)
        res.to_excel(w, sheet_name="完整结果", index=False)
        pd.concat(detail).to_excel(w, sheet_name="逐期明细", index=False)
    print(f"\n全部完成！用时 {(time.time() - t_start) / 60:.1f} 分钟。结果已保存：{out}")
