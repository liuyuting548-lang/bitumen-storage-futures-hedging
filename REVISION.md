# Revision, December 2026

These scripts implement the first round of revisions to Draft v0.2, following Prof. Christian Ewald's revision notes (pages 2–4). The original scripts are kept unchanged, so the published Draft v0.2 results can still be reproduced. Each revised script is a copy of the original with the changes listed below, and its outputs carry the suffix `_修订版` (revised).

Run the revised scripts from the same folder as `model_core.py` and the original scripts; several of them import the originals.

| Script | What changes | Paper | Approx. time |
|---|---|---|---|
| `step15_exposure_hedge.py` | Minimum-variance hedge of the buyer's exposure, x_MV(q) = Cov(P·A_q, ΔG)/Var(ΔG), compared with the price-ratio rule (D̄ − q)β, with and without demand–price correlation | Section 3.4 | ~10 s |
| `step6b_benchmarks_exposure.py` | Main backtest; the minimum-variance benchmarks use x_MV and the same margin and coverage limits as the model | Sections 5.3–5.5, Tables 3–5 | 4–5 min |
| `step7b_figures_exposure.py` | Figures 2 and 7 with the revised rule (needs the step6b output) | Figures 2, 7 | ~15 s |
| `step8b_rule_failure_exposure.py` | Departures from the rule, with the revised rule | Section 5.6, Table 6 | 3–4 min |
| `step9b_demand_price_corr_exposure.py` | Demand–price correlation, original and revised rule side by side | Section 5.7, Table 7 | 2–5 min |
| `step10b_margin_call_exposure.py` | Margin-call stress test for the revised rule (needs the step6b output) | Section 5.7 | ~10 s |
| `step11b_fhs_exposure.py` | Filtered historical simulation with the revised rule; volatility-scaled scenarios are demeaned multiplicatively so that all prices stay positive | Section 5.7 | 4–6 min |
| `step12b_capital_budget_enum.py` | Shared cash budget: exact enumeration rule for full coverage, x_MV lots rounded down within cash and coverage limits, feasibility checks, six edge-case tests and a diagnosis of the original rule | Section 6.1 | ~1 min |
| `step13b_capital_enum_figure.py` | Table 8 and Figure 8 with the step12b benchmarks, for r = 0.20, 0.30 and 0.40 | Section 6.2, Table 8, Figure 8 | 4–5 min |
| `step16_lots_and_relaxation.py` | Target and executed lots for each benchmark, how often each limit binds, and the continuous relaxation of the lot count for the base buyer and a buyer one-fiftieth the size | Section 5.1, Table 2 | 1–2 min |

Suggested order: `step15`, `step6b`, `step7b`, `step8b`, `step9b`, `step10b`, `step11b`, `step12b`, `step13b`, `step16`.

The bootstrap p-values in Section 6.2 come from running `step13b_capital_enum_figure.py` with its default settings (all three reserve ratios in one run). Running a single ratio gives slightly different p-values because the random draws follow a different order.

# Revision, stages 2–4 (Draft v0.3, December 2026)

These scripts implement the second round of revisions, following Prof. Ewald's reply of 24 December 2026: the loss is the budget overrun C − P₀D, storage and futures margin share one cash budget, the rolled futures position is rebuilt from contract-level SHFE data, and the critical holding cost result is added. Earlier scripts are kept unchanged.

Run from the same folder as `model_core.py`. Downloading contract data (step17–18) needs access to the SHFE data service through AKShare; from outside mainland China this may require a VPN. Running from the Terminal (`python3 stepXX.py`) is more reliable than IDLE.

| Script | What it does | Paper | Approx. time |
|---|---|---|---|
| `step17_test_contract_data.py` | Tests that AKShare returns SHFE bitumen contract-level daily data for a few dates | — | seconds |
| `step18_download_contract_data.py` | Downloads settlement price, volume and open interest of every bitumen contract on every spot trading day (resumable) | Section 4.2 | ~1–2 h |
| `step19_rebuild_rolled_futures.py` | Rebuilds the rolled futures position: lagged maximum open interest, forward-only rolls, forced roll before the delivery month; compares it with the published dominant-contract series | Section 4.2, Appendix B | seconds |
| `step20_basis_risk_backtest.py` | Direct test of the scenarios' forecast of basis risk (exceedances, one-sided bootstrap, Kupiec, non-overlapping dates) | Section 5.7, Figure 5 | ~1 min |
| `step21_weekly_hedge_leadlag.py` | Stale spot quotes, lead–lag between spot and futures, hedge ratios by frequency, Dimson regression | Section 4.1 | seconds |
| `step22_backtest_redesign.py` | Main backtest under the new loss: common budget θ = 0.29–1.18 and separate accounts; pooled CVaR over dates × demand draws; paired block bootstrap | Sections 5.3–5.6, Tables 4–5 | a few min |
| `step23_rho_and_demeaning.py` | Demand correlated with prices under the new loss; multiplicative vs additive demeaning | Section 5.8, Table 7 | 3–5 min |
| `step24_critical_holding_cost.py` | Critical holding cost: theory vs numerical threshold, adding frictions one at a time; comparative statics | Sections 3.5, 5.2, Table 3, Figure 2 | a few min |
| `step24b_storage_paths.py` | Optimal storage as a function of the holding cost by cash budget (single demand simulation; superseded by step24c) | Section 5.2, Figure 3 | ~10 s |
| `step24c_threshold_multidraw.py` | Thresholds with uncertain demand, storage at h = 0 by budget and storage paths, with five demand draws per price scenario and five independent demand simulations (mean and range); writes `数据/临界持有成本_多抽样.xlsx` and `数据/冬储路径.csv` | Section 5.2, Table 3, Figures 2b and 3 | 15–25 min on 8 cores, ~1 h on 2 |
| `step25_robustness_new.py` | One-at-a-time robustness (α, λ, H, κ, h, 5-year window) | Section 5.8, Table 6 | 10–20 min |
| `step27_bootstrap_full.py` | Full out-of-sample test report: full sample and from 2017, block lengths 6 and 12, CVaR and J; p-values as (k+1)/(B+1) | Appendix C, Table 5 | ~2–5 min |
| `step28_cvar_futures_only.py` | Futures-only hedge optimised with the same mean-CVaR objective (storage fixed at zero) and hindsight-best constant hedge ratios; isolates the value of storage from the choice of objective | Section 5.6 | ~2–5 min |
| `step10c_margin_call_new.py` | Margin-call stress test on the reconstructed series, with the step22 positions (needs the step22 `.npz` files) | Section 5.8 | ~10 s |
| `step26_figures_v03.py` | Figures 2–5 of Draft v0.3 | Figures 2–5 | seconds |

Suggested order: `step17`, `step18`, `step19`, `step20`, `step21`, `step22`, `step23`, `step24`, `step24c`, `step25`, `step27`, `step28`, `step10c`, `step26`.

The SHFE contract data and the 100ppi spot data are not redistributed; the scripts above download them.

# Revision, stage 5 (Draft v0.4, December 2026)

Draft v0.4 answers fifteen queries raised in a close reading of Draft v0.3. Four changes affect earlier results:

1. **Bootstrap p-values.** All one-sided p-values now centre the bootstrap differences at the observed difference (Hall and Wilson, 1991), and all intervals are basic bootstrap intervals, so p-values and intervals always agree. Earlier versions centred at the bootstrap mean, which overstated some significance levels. Affected: `step22`, `step23`, `step25`, `step27`, `step28` (one line each, marked "Hall–Wilson"). Main consequence: with θ = 0.59 the model's gain over the 1:1 hedge is no longer significant (J: p = 0.217 from 2017), and with θ = 0.88 the full-coverage rule is significantly better than the model (p = 0.024).
2. **Full-coverage rule.** The paper now describes the rule as the code implements it: maximise coverage, then storage; no scenarios are used.
3. **"About a third from cash"** is replaced by a Shapley decomposition and a same-cash comparison.
4. **New analytical result** (Proposition 2: interior storage and a coverage gap when cash binds), with proof in Appendix A.

| Script | What it does | Paper | Approx. time |
|---|---|---|---|
| `bt_core.py` | General backtest engine with switches for every v0.4 check (reserve, financing, roll fees, slippage, demand distribution, demand–price correlation, scenario demand draws, coverage floor, forced liquidation, capacity, horizon) | — | — |
| `step29_v04_runs.py` | Runs the 115 backtests used in v0.4 in parallel and caches them in `数据/v04_cache/`; also builds the one-day-lag roll series `数据/滚动期货_换月滞后一天.csv` | Sections 5–6, Appendix D | 20–40 min on 8 cores |
| `step30_v04_analysis.py` | Reads the cache and writes `数据/v04_检验结果.xlsx` (38 sheets: tests, equivalence, Shapley, liquidation, reserve, lag, slippage, fees, liquidity, winter, loss definition, financing, salvage, capacity, horizon, mechanism, seeds, demand distribution, break-even) | Tables 4–8, Section 6, Appendix D | ~10 min |
| `step31_v04_risk_checks.py` | Basis-risk test with short training windows, Acerbi–Székely Z2, VaR coverage of the full loss, power simulation, hedge ratios by period, exit threshold h_zero; writes `数据/v04_风险检验.xlsx` | Sections 3.6, 4.1, 5.9, Table 4 | ~5 min |
| `step32_v04_tables.py` | Builds Tables D.1–D.2 directly from `v04_检验结果.xlsx` (no hand copying) | Appendix D | seconds |
| `step24c_threshold_multidraw.py` | Updated: optional coverage floor and reserve setting | Section 5.2 | as before |

Suggested order after the stage 2–4 scripts: `step22` (needed for the `.npz` files), `step27`, `step28`, `step23`, `step25`, `step29`, `step30`, `step31`, `step32`.

| `step33_v04_followup.py` | Follow-up checks (reads the step29 cache only): drift vs estimation error in the model–rule gap; bootstrap interval of the out-of-sample break-even holding cost; Shapley shares for different starting budgets; gains by season of decision; Proposition 2 regimes on the base date (closed form vs numerical); writes `数据/v04_补充检验.xlsx` | Sections 3.6, 5.3, 5.5, 5.7, 6 | ~2 min |
| `step34_prop2_check.py` | Independent check of Proposition 2: 10,000 random parameter sets, closed form vs direct numerical minimisation in every regime (including h ≥ h_crit); and the base-date full-coverage rule computed with the `enum_rule` function used in the backtest (4,380 t, 562 lots) | Section 3.6, Appendix A, Table 2 | ~1 min |
| `step35_drift_models.py` | Re-runs the model with three drift assumptions in the scenarios (zero; historical mean; historical mean shrunk by half and by three quarters), using only data before each decision; compares with the full-coverage rule and the 1:1 hedge. Adds the switch `DRIFT_KEEP` to `bt_core.py` (default 0 = zero drift, results unchanged) | Section 5.7 | 5–15 min |
| `step36_stability.py` | Stability checks: out-of-sample break-even holding cost across five demand seeds, two subperiods and the full sample (35 extra backtests); Shapley storage share for starting budgets of CNY 3, 5, 10, 15 and 20 million (2 extra backtests); TOST conclusions for margins of 10, 20, 25 and 50 CNY/t; writes `数据/v04_稳定性.xlsx` | Sections 5.3, 5.5, 5.7 | 5–15 min |
| `step37_final_checks.py` | Pre-submission checks (round 8): (A) drops the six consecutive decisions with the largest influence, then each of 19 six-decision blocks in turn, and re-tests model − 1:1 in CVaR and J; (B) Acerbi–Székely Z2 on all decisions and on six non-overlapping subsamples; (C) forced liquidation with a flexible reserve (`LIQ="flex"` in `bt_core.py`: all unused budget can meet margin calls) against the ring-fenced reserve. Output: `数据/v04_投稿前检验.xlsx`. Runtime about 2–3 minutes after the liqflex backtests. |

### Round 8 (30 Dec 2026): paper changes
- Prop. 1 states indifference at h = h_crit; Prop. 2 text states the β = 0 case; constant c in Prop. 2 renamed ψ (c stays the futures fee).
- Coverage gap split on the base date: 445 t = 259 t (MV) + 186 t (cash shortfall); the full-coverage rule hedges 275 t above MV.
- Volume term: CVaR is not additive, so an independent volume term would still change the policy (normal example in Section 3.2); budget-loss results use positions optimised for the price overrun.
- K defined as cash committed at the decision date; θ described as a label; fixed design parameters stated; rounding of K (29.97m written as 30m).
- "At least as good" replaced by "no consistent, material advantage"; causal wording softened; break-even by period added to the threshold table, intro, discussion and conclusion.
- Z2 conventions and non-overlapping subsamples (one of six rejects); flexible-reserve liquidation; event-exclusion robustness; purchase-premium limitation.
- References sorted alphabetically; \paragraph double periods removed; appendix tables kept before the references; AI declaration rewritten to Elsevier's current wording; Zenodo DOI removed until the v0.4 release is archived.
| `step38_base_date_table.py` | Table 3 (policies on the base date, 11 December 2026) as a standalone script: positions from `bt_core.policies`, in-sample mean, CVaR95 and J on that date's scenarios. Reproduces every entry of Table 3. Output: `数据/v04_表3_基准日.xlsx`. |

### Documentation (30 Dec 2026)
- README rewritten for Draft v0.4: run order for the scripts used in the paper, paper section and table for each, runtimes, random seeds, software environment, data files with SHA-256 checksums. Earlier-draft scripts listed separately.
- CITATION.cff: title, affiliation (Glasgow International College) and version updated.
