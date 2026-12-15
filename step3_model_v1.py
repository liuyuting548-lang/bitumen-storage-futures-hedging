# -*- coding: utf-8 -*-
"""
第三步：沥青采购-套保联合决策模型（单期均值-CVaR 混合整数线性规划）——基准结果

运行方法：IDLE 打开本文件 → Run → Run Module（需要和 model_core.py 放在同一个文件夹）
参数在 model_core.py 的 BASE 里统一设置；想临时改某个参数，可以在下面 p 里改，例如 p["LAMBDA"] = 2

模型故事：企业在冬季（现在）决定
  q = 冬储量（吨），现在按现货价买入并储存到旺季
  n = 买入期货手数（整数，每手 10 吨），持有主力合约，到期前移仓，旺季时平仓
旺季到来时，价格和用量揭晓，不足部分按当时现货价补买，多余部分折价处理。
目标：最小化  平均成本 + λ × CVaR(成本)
"""
import os
import pandas as pd
import model_core as m

p = dict(m.BASE)
# p["B_MARGIN"] = 8_000_000   # ← 想试别的参数，去掉行首的 # 并修改数值

df = m.load_data()
sc = m.make_scenarios(df, len(df) - 1, p)
print(f"数据截至 {df['date'].iloc[-1]}：现货 P0 = {sc['P0']:.0f} 元/吨，期货 F0 = {sc['F0']:.0f} 元/吨")
print(f"共生成 {len(sc['P'])} 个情景（每个情景 = 历史上某一段 {p['H']} 个交易日的价格变化，期货按移仓滚动计算）")
print("正在求解，请稍候（通常几秒钟）……\n")

q_opt, n_opt = m.solve(sc, p, integer=True)
q_lp, n_lp = m.solve(sc, p, integer=False)
q_free, n_free = m.solve(sc, dict(p, COVER_CAP=False))   # 对照：不加覆盖上限

rows = []
policies = m.benchmark_policies(sc, p, q_opt, n_opt, q_free, n_free)
policies["本模型（手数取连续值）"] = (q_lp, n_lp)
for name, (q, n) in policies.items():
    c = m.cost_vector(q, n, sc, p)
    rows.append([name, round(q), round(n, 1), f"{p['LOT'] * n / p['D_BAR']:.0%}",
                 round(c.mean() / 1e4, 1), round(m.cvar(c, p["ALPHA"]) / 1e4, 1)])
res = pd.DataFrame(rows, columns=["策略", "冬储量(吨)", "期货手数", "期货套保比例", "平均成本(万元)", "CVaR(万元)"])
print(res.to_string(index=False))

nc = m.max_lots(sc, p)
print(f"\n（保证金上限允许最多 {nc} 手；λ = {p['LAMBDA']}，α = {p['ALPHA']}）")
if n_opt >= nc:
    print("提示：最优期货手数碰到了保证金上限——资金不够限制了套保。")
if q_opt >= p["Q_MAX"] - 1:
    print("提示：最优冬储量碰到了仓库容量上限——仓储能力限制了冬储。")
if q_opt + p["LOT"] * n_opt >= p["D_BAR"] - 1:
    print("提示：冬储 + 期货正好等于预期用量——覆盖上限约束是“紧的”。")
res.to_csv(os.path.join(m.DATA, "模型结果_基准.csv"), index=False, encoding="utf-8-sig")
print("结果已保存到：数据/模型结果_基准.csv")
