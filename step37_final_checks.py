# -*- coding: utf-8 -*-
"""
step37：投稿前的三项补充检验（第六轮疑问 9、15、6）

A  结论是否依赖少数基差冲击？
   (1) 找出对“模型 − 1:1 期货”CVaR 差距贡献最大的一段行情（连续 6 个决策日），剔除后重算；
   (2) 把 2017 年起的决策日按连续 6 个一段分块，逐段剔除，报告 CVaR 差距的范围和显著性。
   只用 step29 的缓存，不新增回测。
B  Z2 检验的重叠问题：只用不重叠的决策日（每 6 个取 1 个，6 种起点）重算 Z2 和单侧 p 值。
C  强制平仓的两种设定：独立划拨的储备（step29 的 liq_*）与灵活调配全部未用资金（新增 LIQ="flex"）。
   新增 3 个回测（θ=0.59、0.88、1.18）。

运行：python3 step37_final_checks.py（需先运行 step29；约 5–10 分钟）
输出：数据/v04_投稿前检验.xlsx
"""
import os
import time
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import bt_core as bt
import step22_backtest_redesign as s22
import step31_v04_risk_checks as s31

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "数据", "v04_cache")
SUB = 20170101
LAB = {"K2": "θ=0.59", "K3": "θ=0.88", "K4": "θ=1.18", "SEP": "分账户"}


def load(name):
    return np.load(os.path.join(CACHE, name + ".npz"))


def cvar(L):
    return s22.metrics(L)["CVaR95"]


def jval(L):
    return s22.metrics(L)["目标值_均值加CVaR"]


def cmp_row(Lm, Ln, stat="CVaR95"):
    c = bt.compare(Lm, Ln, 6)[stat]
    lo, hi = c["CI_基本"]
    return c["差值"], lo, hi, bt.fmt_p(c["p_a更好"], c["a更好_零次"])


# ---------------- A 剔除基差冲击 ----------------
def part_a():
    rows, rows_j = [], []
    for s in ["K3", "K4", "SEP"]:
        z = load(f"base_{s}")
        sel = z["dates"] >= SUB
        d = z["dates"][sel]
        Lm, Ln = z["loss_model"][sel], z["loss_naive"][sel]
        T = len(d)
        full = cvar(Lm) - cvar(Ln)
        # (1) 剔除后差距缩小最多的连续 6 个决策日
        best, best_i = None, None
        for i in range(T - 5):
            keep = np.ones(T, bool)
            keep[i:i + 6] = False
            g = cvar(Lm[keep]) - cvar(Ln[keep])
            if best is None or g > best:
                best, best_i = g, i
        keep = np.ones(T, bool)
        keep[best_i:best_i + 6] = False
        diff, lo, hi, p = cmp_row(Lm[keep], Ln[keep])
        dj, loj, hij, pj = cmp_row(Lm[keep], Ln[keep], "目标值_均值加CVaR")
        rows.append(dict(设定=LAB[s], 检验="全部决策日", 剔除的决策日="—", CVaR差=round(full, 1),
                         降幅=f"{-full / cvar(Ln):.1%}", CI95="", p="", J差=round(jval(Lm) - jval(Ln), 1)))
        rows.append(dict(设定=LAB[s], 检验="剔除影响最大的一段（连续 6 个决策日）",
                         剔除的决策日=f"{d[best_i]}–{d[best_i + 5]}", CVaR差=round(diff, 1),
                         降幅=f"{-diff / cvar(Ln[keep]):.1%}", CI95=f"[{lo:.1f}, {hi:.1f}]", p=p,
                         J差=f"{dj:.1f} [{loj:.1f}, {hij:.1f}] p={pj}"))
        # (2) 逐段剔除
        gaps, sig, gj, sigj = [], 0, [], 0
        for b0 in range(0, T, 6):
            keep = np.ones(T, bool)
            keep[b0:b0 + 6] = False
            diff, lo, hi, p = cmp_row(Lm[keep], Ln[keep])
            dj, loj, hij, pj = cmp_row(Lm[keep], Ln[keep], "目标值_均值加CVaR")
            gaps.append(diff)
            gj.append(dj)
            sig += hi < 0
            sigj += hij < 0
            rows_j.append(dict(设定=LAB[s], 剔除的决策日=f"{d[b0]}–{d[min(b0 + 5, T - 1)]}", CVaR差=round(diff, 1),
                               CI95=f"[{lo:.1f}, {hi:.1f}]", J差=round(dj, 1), J_CI95=f"[{loj:.1f}, {hij:.1f}]"))
        rows.append(dict(设定=LAB[s], 检验=f"逐段剔除（{len(gaps)} 段）", 剔除的决策日="每次一段",
                         CVaR差=f"{min(gaps):.1f} 至 {max(gaps):.1f}", 降幅="",
                         CI95=f"{sig}/{len(gaps)} 段剔除后仍显著", p="",
                         J差=f"{min(gj):.1f} 至 {max(gj):.1f}；{sigj}/{len(gj)} 段仍显著"))
    return pd.DataFrame(rows), pd.DataFrame(rows_j)


# ---------------- B Z2 的不重叠子样本 ----------------
def part_b():
    rng = np.random.default_rng(2026)
    rows_all = s31.basis_table()
    out = []
    for lab, f in [("全样本", lambda r: True), ("2017 年起", lambda r: r["决策日"] >= SUB)]:
        rr = [r for r in rows_all if f(r)]
        z, p = s31.z2_test(rr, rng)
        out.append(dict(样本=lab, 子样本="全部决策日（假设独立）", 决策日数=len(rr), Z2=round(z, 3), 单侧p=round(p, 3)))
        for k in range(6):
            sub = rr[k::6]
            z, p = s31.z2_test(sub, rng)
            out.append(dict(样本=lab, 子样本=f"不重叠：起点 {k + 1}，每 6 个取 1 个", 决策日数=len(sub),
                            Z2=round(z, 3), 单侧p=round(p, 3)))
    return pd.DataFrame(out)


# ---------------- C 强制平仓的两种设定 ----------------
def job(s):
    path = os.path.join(CACHE, f"liqflex_{s}.npz")
    if os.path.exists(path):
        return path, 0.0
    t = time.time()
    res = bt.run(dict(LIQ="flex"), s, ["naive", "rule2", "model", "cvarfut"])
    np.savez_compressed(path, dates=res["dates"], **{f"loss_{k}": v for k, v in res["loss"].items()},
                        **{f"pos_{k}": v for k, v in res["pos"].items()})
    return path, time.time() - t


def liq_freq(s, mode):
    """2017 年起被强制平仓的决策日比例"""
    p = dict(bt.BASEP, LIQ=mode)
    out = {}
    z = load(f"base_{s}")
    for k in ["naive", "rule2", "model"]:
        hit = 0
        n_d = 0
        for i, t0 in enumerate(z["idx"]):
            if z["dates"][i] < SUB:
                continue
            q, n = z[f"pos_{k}"][i]
            sc = bt.scenarios(int(t0), p)
            tau = bt.liquidation_day(int(t0), int(t0) + p["H"], int(n), sc, p, bt.DEFAULT, s, i, q)
            hit += tau is not None
            n_d += 1
        out[k] = hit / n_d
    return out


def part_c():
    rows = []
    names = {"naive": "1:1 期货", "rule2": "全覆盖规则", "model": "模型", "cvarfut": "CVaR 最优纯期货"}
    for s in ["K2", "K3", "K4"]:
        base = load(f"base_{s}")
        sel = base["dates"] >= SUB
        variants = [("不平仓（正文）", base)]
        if os.path.exists(os.path.join(CACHE, f"liq_{s}.npz")):
            variants.append(("独立划拨储备", load(f"liq_{s}")))
        variants.append(("灵活调配全部未用资金", load(f"liqflex_{s}")))
        for lab, z in variants:
            r = dict(设定=LAB[s], 强平设定=lab)
            for k in ["naive", "rule2", "model"]:
                r[f"{names[k]}J"] = round(jval(z[f"loss_{k}"][sel]), 1)
            dm, lo, hi, p = cmp_row(z["loss_model"][sel], z["loss_naive"][sel], "目标值_均值加CVaR")
            r["模型−1:1"] = f"{dm:.1f} [{lo:.1f}, {hi:.1f}]"
            dr, lo, hi, p = cmp_row(z["loss_model"][sel], z["loss_rule2"][sel], "目标值_均值加CVaR")
            r["模型−规则"] = f"{dr:.1f} [{lo:.1f}, {hi:.1f}]"
            rows.append(r)
        for mode, lab in [("full", "独立划拨储备"), ("flex", "灵活调配全部未用资金")]:
            f = liq_freq(s, mode)
            rows.append(dict(设定=LAB[s], 强平设定=f"强平频率：{lab}",
                             **{f"{names[k]}J": f"{v:.1%}" for k, v in f.items()}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    T = ["K2", "K3", "K4"]
    c = os.cpu_count() or 2
    with ProcessPoolExecutor(max_workers=min(3, c if c <= 2 else c - 1)) as ex:
        for path, sec in ex.map(job, T):
            print(f"  {os.path.basename(path)}（{sec:.0f} 秒）", flush=True)
    a, aj = part_a()
    print("\n【A 剔除基差冲击（2017 年起，CVaR 与 J：模型 − 1:1 期货）】\n" + a.to_string(index=False), flush=True)
    b = part_b()
    print("\n【B Z2 检验：全部决策日与不重叠子样本】\n" + b.to_string(index=False), flush=True)
    cc = part_c()
    print("\n【C 强制平仓的两种设定（2017 年起，J）】\n" + cc.to_string(index=False), flush=True)
    out = os.path.join(HERE, "数据", "v04_投稿前检验.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        a.to_excel(w, sheet_name="A_剔除基差冲击", index=False)
        aj.to_excel(w, sheet_name="A_逐段剔除明细", index=False)
        b.to_excel(w, sheet_name="B_Z2不重叠", index=False)
        cc.to_excel(w, sheet_name="C_强平设定", index=False)
    print("\n已保存：", out, flush=True)
    os._exit(0)
