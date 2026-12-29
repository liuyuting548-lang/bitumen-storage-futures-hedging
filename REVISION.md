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
| `step10c_margin_call_new.py` | Margin-call stress test on the reconstructed series, with the step22 positions (needs the step22 `.npz` files) | Section 5.8 | ~10 s |
| `step26_figures_v03.py` | Figures 2–5 of Draft v0.3 | Figures 2–5 | seconds |

Suggested order: `step17`, `step18`, `step19`, `step20`, `step21`, `step22`, `step23`, `step24`, `step24c`, `step25`, `step27`, `step10c`, `step26`.

The SHFE contract data and the 100ppi spot data are not redistributed; the scripts above download them.
