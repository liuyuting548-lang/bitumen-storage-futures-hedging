# -*- coding: utf-8 -*-
"""
第十三步（修订版，任务 A7）：使用 step12b 的修正基准，重算表 8 和图 8。
第十三步：总资金约束扩展的稳健性检验 + Figure 8

1. 稳健性：step12 中“追加保证金储备比例”r = 0.30 来自 step10（同一段数据算出的 95% 分位），
   审稿人可能认为用了未来信息。这里把 r 换成 0.20 和 0.40 重跑，看结论是否改变。
2. Figure 8：横轴改为“冬季资金占全部用量货值的比例”θ = K / (P̄0 × D̄)（正文中 κ 已表示需求波动，故用 θ）（P̄0 为 2017 年起各决策日现货均价），
   纵轴为最坏 20% 情形平均超支（元/吨），比较五种策略。论文按每吨和相对资金报告，不用绝对金额。

运行方法：在“终端”进入“代码”文件夹，运行 python3 step13_capital_robustness_figure.py
（需要与 model_core.py、step6、step8、step12 放在同一文件夹）
运行时间：约 6–8 分钟（3 种储备比例 × 4 档资金）
输出（“数据”文件夹）：总资金约束_稳健性结果.xlsx、Figure8_capital_budget.png
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import model_core as m
import step6_benchmarks_tests_robustness as s6
import step8_rule_failure_oos as s8
import step12b_capital_budget_enum as s12   # 修订版：枚举全覆盖规则、买方敞口手数、可行性检查

import sys
RESERVES = [float(a) for a in sys.argv[1:]] or [0.20, 0.30, 0.40]   # 可在命令行指定，例如 python3 step13b_capital_enum_figure.py 0.30
SUB = s12.SUB
COLORS = {"model": "#257de0", "mv": "#f47230", "storage": "#00b894", "rule": "#f2a600",
          "rule2": "#7b61c9", "nohedge": "#9c9c9c"}
LABELS = {"storage": "Storage only", "mv": "Futures only (MV)", "rule": "Store-first rule",
          "rule2": "Full-coverage rule (enumeration)", "model": "Model (capital constraint)", "nohedge": "No hedge"}

if __name__ == "__main__":
    t_start = time.time()
    rows, tests = [], []
    rng = np.random.default_rng(2026)
    p0_bar = None
    for r in RESERVES:
        s12.RESERVE = r                       # step12 的函数读取这个全局变量
        for K in s12.BUDGETS:
            t = time.time()
            wide, long = s12.run_budget(K)
            ws = wide[wide.index >= SUB]
            if p0_bar is None:                # 2017 年起决策日现货均价（与 r、K 无关，只算一次）
                idx = {d: i for i, d in enumerate(s6.df["date"].to_numpy())}
                p0_bar = float(np.mean([s6.SPOT[idx[d]] for d in ws.index]))
            kappa = K / (p0_bar * s12.FIRM["D_BAR"])
            for k in ["nohedge", "storage", "mv", "rule", "rule2", "model"]:
                x = ws[k].to_numpy()
                g = long[(long["策略"] == k) & (long["决策日"] >= SUB)]
                rows.append({"储备比例r": r, "资金K_亿元": K / 1e8, "资金比例θ": round(kappa, 3), "策略": k,
                             "平均冬储_吨": round(g["冬储量_吨"].mean()), "平均锁定_吨": round(g["锁定吨数"].mean()),
                             "平均超支_元每吨": round(x.mean(), 1), "最坏20%_元每吨": round(s6.tail(x), 1),
                             "综合_元每吨": round(x.mean() + s6.tail(x), 1)})
            for b in ["rule", "rule2", "mv"]:
                obs, lo, hi, pv = s8.boot_model_vs_rule(ws["model"].to_numpy(), ws[b].to_numpy(), rng)
                tests.append({"储备比例r": r, "资金比例θ": round(kappa, 3), "对比": f"model − {b}",
                              "平均差": round(obs[0], 1), "最坏20%差": round(obs[1], 1), "综合差": round(obs[2], 1),
                              "综合差_CI95": f"[{lo[2]:.1f}, {hi[2]:.1f}]", "单侧p值": round(pv[2], 4)})
            print(f"r={r:.2f}  θ={kappa:.2f}（{K/1e8:g} 亿）完成（{time.time()-t:.0f} 秒）", flush=True)

    res, tst = pd.DataFrame(rows), pd.DataFrame(tests)
    pd.set_option("display.width", 250)
    print("\n【最坏 20% 超支（元/吨），2017 年起】")
    print(res.pivot_table(index=["储备比例r", "资金比例θ"], columns="策略", values="最坏20%_元每吨").round(0).to_string())
    print("\n【模型 − 各规则：综合差（元/吨）与单侧 p 值】")
    print(tst.to_string(index=False))

    # ---------- Figure 8（r = 0.30） ----------
    base = res[res["储备比例r"] == 0.30]
    if base.empty:
        base = res[res["储备比例r"] == RESERVES[0]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    for k in ["storage", "mv", "rule", "rule2", "model"]:
        d = base[base["策略"] == k].sort_values("资金比例θ")
        ax.plot(d["资金比例θ"], d["最坏20%_元每吨"], marker="o", lw=2.4 if k in ("model", "rule2") else 1.6,
                ls="--" if k == "rule2" else "-", color=COLORS[k], label=LABELS[k])
    ax.set_xlabel("Winter capital budget / value of expected demand (θ)")
    ax.set_ylabel("Mean of worst 20% overspend (CNY/t)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_fig = os.path.join(m.DATA, "Figure8_capital_budget_修订版.png")
    fig.savefig(out_fig)

    out = os.path.join(m.DATA, "总资金约束_稳健性结果_修订版" + "_".join(f"{r:.2f}" for r in RESERVES) + ".xlsx")
    with pd.ExcelWriter(out) as w:
        res.to_excel(w, sheet_name="汇总_2017起", index=False)
        tst.to_excel(w, sheet_name="显著性检验", index=False)
    print(f"\n全部完成！用时 {(time.time() - t_start) / 60:.1f} 分钟。结果：{out}；图：{out_fig}")
