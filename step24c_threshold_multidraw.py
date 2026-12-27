# -*- coding: utf-8 -*-
"""
step24c_threshold_multidraw.py —— 临界持有成本：多需求抽样 + 多随机种子（替代 step24 中受需求模拟影响的数字）

问题：step24 每个价格情景只配 1 个需求值（种子 42），门槛 h* 带有模拟误差。
     换种子测试：κ = 0.2 时 h* 在 343–374 元/吨之间（11 个种子，均值 355，标准差 11）。
做法：
  1. 每个价格情景配 M = 5 个独立的需求值（情景数 = 3,084 × 5），降低模拟误差；
  2. 用 R = 5 个不同的随机种子各算一遍，报告均值和最小–最大范围；
  3. 门槛二分法：区间 [0, 1500] 元/吨，12 次迭代（精度约 0.4 元/吨），判断标准与 step24 相同：
     冬储量比 h = 0 时少 1 吨以上。
  4. 模型构建改为稀疏矩阵一次性传给 HiGHS（结果与 step24 的逐行构建相同，速度快很多）。
覆盖：逐步加回现实因素的 C–F 行、需求不确定 κ 的比较静态、共同预算 θ 的比较静态。
     A、B 两行和基差风险比较静态的需求是固定的，不受影响，仍用 step24 的结果。
另外输出冬储路径（图 3）的多种子均值，写入 数据/冬储路径.csv（覆盖 step24b 的单种子结果）。

需要先运行 step19、step24。输出：数据/临界持有成本_多抽样.xlsx、数据/冬储路径.csv。
运行时间：自动用多个 CPU 核并行；8 核电脑约 15–25 分钟，2 核约 1 小时。建议在终端运行：python3 step24c_threshold_multidraw.py
"""
import os
import csv
import time
import numpy as np
import pandas as pd
import highspy
import scipy.sparse as sp
import model_core as m
import step22_backtest_redesign as s22
import step24_critical_holding_cost as s24

P = s24.P
T_END = s24.T_END
M_DRAWS = 5
SEEDS = [101, 202, 303, 404, 505]
H_LO, H_HI, N_ITER = 0.0, 1500.0, 12


def multi_scen(p, seed, M=M_DRAWS):
    """价格情景重复 M 次，每次配一组独立的需求抽样"""
    base = s22.scenarios(T_END, p)
    n = len(base["P"])
    rng = np.random.default_rng(seed)
    D = np.maximum(0.3 * p["D_BAR"], p["D_BAR"] * (1 + p["D_CV"] * rng.standard_normal(n * M)))
    return dict(base, P=np.tile(base["P"], M), dG=np.tile(base["dG"], M), D=D)


def solve(sc, p, h, budget="none", K=None, integer=False):
    """与 step24.solve 相同的模型，用稀疏矩阵构建。变量顺序：q, n, eta, y(S), z(S), u(S)"""
    Pp, dG, D = sc["P"], sc["dG"], sc["D"].astype(float)
    S = len(Pp)
    P0, L, v, lam, a = sc["P0"], p["LOT"], p["V_SALVAGE"], p["LAMBDA"], p["ALPHA"]
    fee = p["C_FEE"] if integer else 0.0
    nv = 3 + 3 * S
    iy, iz, iu = 3, 3 + S, 3 + 2 * S
    # 目标
    c = np.zeros(nv)
    c[0] = P0 + h
    c[1] = (-L * dG.sum() + fee * S) / S
    c[2] = lam
    c[iy:iy + S] = Pp / S
    c[iz:iz + S] = -v * Pp / S
    c[iu:iu + S] = lam / ((1 - a) * S)
    offset = -P0 * D.mean()
    # 约束
    r = np.arange(S)
    # 平衡：q + y_s − z_s = D_s
    A1 = sp.csr_matrix((np.concatenate([np.ones(S), np.ones(S), -np.ones(S)]),
                        (np.concatenate([r, r, r]), np.concatenate([np.zeros(S, int), iy + r, iz + r]))),
                       shape=(S, nv))
    # CVaR：u_s − loss_s + eta ≥ 0  →  u_s − (P0+h)q − P_s y_s + vP_s z_s + (L dG_s − fee) n + eta ≥ −P0 D_s
    A2 = sp.csr_matrix((np.concatenate([np.ones(S), -(P0 + h) * np.ones(S), -Pp, v * Pp, L * dG - fee, np.ones(S)]),
                        (np.tile(r, 6), np.concatenate([iu + r, np.zeros(S, int), iy + r, iz + r,
                                                        np.ones(S, int), 2 * np.ones(S, int)]))),
                       shape=(S, nv))
    rows = [A1, A2]
    lo = [D, -P0 * D]
    hi = [D, np.full(S, highspy.kHighsInf)]
    extra = [([0, 1], [1.0, L], p["D_BAR"])]                       # 覆盖上限 q + L n ≤ D̄
    if budget == "margin":
        extra.append(([1], [p["M_RATE"] * sc["F0"] * L], p["B_MARGIN"]))
    elif budget == "common":
        extra.append(([0, 1], [P0, (p["M_RATE"] + s22.R_RES) * sc["F0"] * L], K))
    for cols, vals, ub in extra:
        row = np.zeros(nv)
        row[cols] = vals
        rows.append(sp.csr_matrix(row))
        lo.append(np.array([-highspy.kHighsInf]))
        hi.append(np.array([ub]))
    A = sp.vstack(rows).tocsc()
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = nv, A.shape[0]
    lp.col_cost_ = c
    lp.offset_ = offset
    lb = np.zeros(nv)
    ub = np.full(nv, highspy.kHighsInf)
    ub[0] = p["Q_MAX"]
    lb[2] = -highspy.kHighsInf
    lp.col_lower_, lp.col_upper_ = lb, ub
    lp.row_lower_, lp.row_upper_ = np.concatenate(lo), np.concatenate(hi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    if integer:
        integ = [highspy.HighsVarType.kContinuous] * nv
        integ[1] = highspy.HighsVarType.kInteger
        lp.integrality_ = integ
    hs = highspy.Highs()
    hs.setOptionValue("output_flag", False)
    hs.setOptionValue("threads", 1)
    hs.passModel(lp)
    hs.run()
    return hs.getSolution().col_value[0]


def threshold(sc, p, **kw):
    """冬储量开始低于 h = 0 时冬储量的持有成本 h*（二分法）"""
    q0 = solve(sc, p, 0.0, **kw)
    if q0 < 1:
        return 0.0, q0
    lo, hi = H_LO, H_HI
    if solve(sc, p, hi, **kw) >= q0 - 1:
        return np.inf, q0
    for _ in range(N_ITER):
        mid = (lo + hi) / 2
        if solve(sc, p, mid, **kw) >= q0 - 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, q0


def summarize(vals):
    a = np.array(vals, float)
    return dict(均值=round(a.mean()), 最小=round(a.min()), 最大=round(a.max()), 标准差=round(a.std(ddof=1), 1))


K88 = 0.88 * s22.P0_BAR * P["D_BAR"]
STEPS = [("C 再加入需求不确定（κ = 0.20）", {}),
         ("D 再加入保证金限制（分账户 300 万元）", dict(budget="margin")),
         ("E 再加入整数手和手续费（= 正文模型，分账户）", dict(budget="margin", integer=True)),
         ("F 共同预算 θ = 0.88（基准设定），整数手", dict(budget="common", K=K88, integer=True))]
KAPPAS = [0.1, 0.3, 0.4]                      # κ = 0.2 即 C 行
THETAS = [0.59, 0.70, 0.80, 0.88, 1.00, 1.18]
H_GRID = [0, 50, 100, 200, 300, 400, 600]
PATHS = [("共同预算 θ=0.59", dict(budget="common", K=0.59 * s22.P0_BAR * P["D_BAR"], integer=True)),
         ("共同预算 θ=0.88", dict(budget="common", K=K88, integer=True)),
         ("共同预算 θ=1.18", dict(budget="common", K=1.18 * s22.P0_BAR * P["D_BAR"], integer=True)),
         ("分账户", dict(budget="margin", integer=True))]


def job(task):
    """一个独立的计算任务（供多进程并行调用）"""
    kind, key, kappa, seed, kw, h = task
    p = dict(P, D_CV=kappa)
    sc = multi_scen(p, seed)
    if kind == "thr":
        hstar, q0 = threshold(sc, p, **kw)
        return task, (hstar, q0)
    return task, solve(sc, p, h, **kw)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    t_start = time.time()
    chk = dict(s22.scenarios(T_END, P))
    h_chk, _ = threshold(chk, P)
    print(f"自检（M = 1，种子 42）：h* = {h_chk:.0f}，step24 为 344", flush=True)

    tasks = []
    for name, kw in STEPS:
        tasks += [("thr", name, 0.2, sd, kw, None) for sd in SEEDS]
    for kp in KAPPAS:
        tasks += [("thr", f"kappa{kp}", kp, sd, {}, None) for sd in SEEDS]
    for th in THETAS:
        kw = dict(budget="common", K=th * s22.P0_BAR * P["D_BAR"])
        tasks += [("q0", f"theta{th}", 0.2, sd, kw, 0.0) for sd in SEEDS]
    for name, kw in PATHS:
        for h in H_GRID:
            tasks += [("path", name, 0.2, sd, kw, float(h)) for sd in SEEDS]
    # 门槛任务最慢，先排
    tasks.sort(key=lambda t: t[0] != "thr")
    n_cpu = max(1, (os.cpu_count() or 2) - 1)
    print(f"共 {len(tasks)} 个任务，用 {n_cpu} 个进程并行……", flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=n_cpu) as ex:
        for k, (task, val) in enumerate(ex.map(job, tasks), 1):
            res[(task[0], task[1], task[3], task[5])] = val
            if k % 10 == 0 or task[0] == "thr":
                print(f"  完成 {k}/{len(tasks)}（{(time.time() - t_start) / 60:.1f} 分钟）", flush=True)

    rows_steps, rows_cs, paths = [], [], []
    for name, _ in STEPS:
        hv = [res[("thr", name, sd, None)][0] for sd in SEEDS]
        qv = [res[("thr", name, sd, None)][1] for sd in SEEDS]
        rows_steps.append(dict(设定=name, **{f"h星_{k}": v for k, v in summarize(hv).items()},
                               h为0时冬储_均值=round(np.mean(qv))))
        print(f"{name}：h* 均值 {np.mean(hv):.0f}（{min(hv):.0f}–{max(hv):.0f}）", flush=True)
    for kp in [0.1, 0.2, 0.3, 0.4]:
        key = STEPS[0][0] if kp == 0.2 else f"kappa{kp}"
        hv = [res[("thr", key, sd, None)][0] for sd in SEEDS]
        rows_cs.append(dict(维度="需求不确定 κ", 取值=kp, **{f"h星_{k}": v for k, v in summarize(hv).items()}))
        print(f"κ = {kp}：h* 均值 {np.mean(hv):.0f}（{min(hv):.0f}–{max(hv):.0f}）", flush=True)
    for th in THETAS:
        qv = [res[("q0", f"theta{th}", sd, 0.0)] for sd in SEEDS]
        rows_cs.append(dict(维度="共同预算 θ（连续手数，h = 0 时冬储量）", 取值=th,
                            h为0时冬储_均值=round(np.mean(qv)), h为0时冬储_最小=round(min(qv)),
                            h为0时冬储_最大=round(max(qv))))
        print(f"θ = {th}：h = 0 时冬储 {np.mean(qv):.0f} 吨（{min(qv):.0f}–{max(qv):.0f}）", flush=True)
    for name, _ in PATHS:
        for h in H_GRID:
            qv = [res[("path", name, sd, float(h))] for sd in SEEDS]
            paths.append([name, h, round(float(np.mean(qv))), round(min(qv)), round(max(qv))])
        print(f"冬储路径 {name}：" + "，".join(str(r[2]) for r in paths[-len(H_GRID):]), flush=True)

    out = os.path.join(m.DATA, "临界持有成本_多抽样.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        pd.DataFrame(rows_steps).to_excel(w, sheet_name="逐步加回现实因素", index=False)
        pd.DataFrame(rows_cs).to_excel(w, sheet_name="比较静态", index=False)
        pd.DataFrame([dict(M_每个价格情景的需求抽样数=M_DRAWS, 种子=", ".join(map(str, SEEDS)),
                           二分区间=f"[{H_LO}, {H_HI}]", 迭代次数=N_ITER, 自检_M1种子42=round(h_chk))]
                     ).to_excel(w, sheet_name="设置", index=False)
    with open(os.path.join(m.DATA, "冬储路径.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["设定", "持有成本", "最优冬储_吨", "最小_吨", "最大_吨"])
        wr.writerows(paths)
    print(f"\n已保存：{out} 和 数据/冬储路径.csv（用时 {(time.time() - t_start) / 60:.1f} 分钟）", flush=True)
    os._exit(0)
