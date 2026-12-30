# Storage versus futures under scarce cash: replication code

Replication code for the paper:

> Liu, Y. *Storage versus Futures under Scarce Cash: Hedging Bitumen Procurement with Physical Inventory and Futures.* Working paper, Draft v0.4, December 2026.

The code builds the data set (spot prices and a rolled futures position reconstructed from contract-level SHFE data), solves the mean-CVaR model of the price overrun with storage and futures margin under one cash budget, backtests it out of sample against futures-only hedges and simple rules, and runs every statistical test, robustness check and numerical check reported in the paper.

Code comments and console messages are in Chinese; this README describes each script in English. `REVISION.md` records what changed between draft versions and which script answers which reviewer query.

## Software environment

Python 3.10 or later. Install the packages with

```bash
pip install -r requirements.txt
```

The optimisation uses the open-source HiGHS solver through `highspy`; no commercial solver is needed.

`requirements.txt` gives minimum versions. The exact versions used for the final run are in `requirements-lock.txt` (created with `pip freeze > requirements-lock.txt` on the machine used for the final run). The results in Draft v0.4 were produced in two environments, which gave the same numbers:

| Environment | Python | numpy | pandas | scipy | matplotlib | openpyxl | highspy |
|---|---|---|---|---|---|---|---|
| Linux (development) | 3.13.18 | 2.5.3 | 3.0.5 | 1.18.1 | 3.11.2 | 3.1.5 | 1.16.1 |
| macOS (author's reproduction) | 3.15 | see `requirements-lock.txt` | | | | | |

## Data

The raw price data belong to their providers and are not redistributed. Three files are needed, all in the `数据` (data) folder:

| File | Content | Script | Downloaded |
|---|---|---|---|
| `沥青现货与基差_生意社_全部.csv` | Daily 100ppi (生意社) bitumen benchmark spot price with the published dominant futures price, 9 Oct 2013 – 11 Dec 2026, 3,204 trading days | `step2_download_spot_history.py` | 13 Dec 2026 |
| `上期所沥青合约日行情.csv` | SHFE daily data for every bitumen contract (settlement, previous settlement, close, volume, open interest), 42,893 contract-days | `step18_download_contract_data.py` | 25 Dec 2026 (no failed dates) |
| `滚动期货_合约级重建.csv` | Rolled futures position reconstructed from the contract data (derived, not downloaded) | `step19_rebuild_rolled_futures.py` | — |

Both downloads use the open-source [AKShare](https://github.com/akfamily/akshare) library (version 1.20.78). The spot script fetches one month at a time, takes about an hour and can be restarted; the contract script sends one request per trading day. Both stop at 11 December 2026, the end of the paper's sample.

The providers may revise their data, so a later download can differ slightly from the files used in the paper. To check that your files are the same, compare their SHA-256 checksums (`shasum -a 256 <file>` on macOS, `sha256sum <file>` on Linux):

```
d295e5dea5606bb9636cff13bf9867a6a9cb2ee1d31ba7a0b03e00cdad216776  沥青现货与基差_生意社_全部.csv
1ad8e6a4a0464859f9081be756e8e50557473315d0341c5d7cb5ed5c41e2a60b  上期所沥青合约日行情.csv
5f7de13a1aaf13a4fc46c1cda466cf1f32763be05375541966c4a0a46f92bc5b  滚动期货_合约级重建.csv
```

## Random seeds

Every random draw uses a fixed seed, so a rerun gives identical numbers.

| Where | Seed | Used for |
|---|---|---|
| `model_core.py`, `BASE["SEED"]` | 42 | Demand paired with each price scenario in the optimisation |
| `step22_backtest_redesign.py`, `bt_core.py` | 42 + decision-date index | The 2,000 demand draws per decision date in the backtest (same draws for every strategy) |
| `bt_core.compare`, `step22`, `step27`, `step30`, `step33`, `step37` | 2026 | Paired moving-block bootstrap (1,000 replications, blocks of 6 and 12 decisions) and the $Z_2$ simulation |
| `step24c_threshold_multidraw.py` | 101, 202, 303, 404, 505 | Five demand simulations for the numerical thresholds (Table 4, Figures 2–3) |
| `step36_stability.py`, `step29_v04_runs.py` | (101, 1101), (202, 2202), (303, 3303), (404, 4404), (505, 5505) | Scenario and evaluation demand seeds for the seed-stability checks |
| `step31_v04_risk_checks.py` | 7 and 2026 | Power simulation of the basis-risk tests; $Z_2$ and bootstrap tests |
| `step34_prop2_check.py` | 7 | 10,000 random parameter sets for the check of Proposition 2 |

## Running the code

Run the scripts from this folder in the order below, in Terminal (`cd` into this folder, then `python3 <script>`). On macOS, run long scripts from Terminal rather than IDLE. Each script reads its inputs from and writes its outputs to `数据`. Times are those printed in each script's header, for a recent laptop.

**Modules that are imported, not run:** `model_core.py` (parameters `BASE`, data loading), `step6_benchmarks_tests_robustness.py`, `step12b_capital_budget_enum.py` (the full-coverage rule `enum_rule`), `step15_exposure_hedge.py` (minimum-variance hedge of the buyer's exposure), `step22_backtest_redesign.py` and `step24c_threshold_multidraw.py` (shared functions), and `bt_core.py` (the backtest engine used from step 29 on; `python3 bt_core.py` runs a self-check that reproduces step 22).

| Order | Script | Paper | Output in `数据` | Time |
|---|---|---|---|---|
| 1 | `step2_download_spot_history.py` | Section 4.1 | spot data file | ~1 h |
| 2 | `step18_download_contract_data.py` | Section 4.2 | contract data file | ~1 h |
| 3 | `step19_rebuild_rolled_futures.py` | Section 4.2, Appendix B, Table B.12 | `滚动期货_合约级重建.csv`, `滚动期货_重建对比.xlsx` | ~10 s |
| 4 | `figure1_prices_basis.py` | Figure 1 | `Figure1_prices_basis.png` | seconds |
| 5 | `step21_weekly_hedge_leadlag.py` | Section 4.1 (stale quotes, hedge ratios by horizon, lead–lag) | `周度套保与领先滞后.xlsx` | ~5 s |
| 6 | `step34_prop2_check.py` | Appendix A (numerical check of Proposition 2), Section 5.8 (the rule's 4,380 t on the base date) | screen | 1–2 min |
| 7 | `step38_base_date_table.py` | Section 5.1, Table 3 | `v04_表3_基准日.xlsx` | ~10 s |
| 8 | `step24_critical_holding_cost.py` | Sections 3.5 and 5.2, Table 4 (steps A–B) | `临界持有成本.xlsx` | 2–4 min |
| 9 | `step24c_threshold_multidraw.py` | Section 5.2, Table 4 (steps C–F), Table 5 | `临界持有成本_多抽样.xlsx`, `冬储路径.csv` | 15–25 min on 8 cores, ~1 h on 2 |
| 10 | `step22_backtest_redesign.py` | Sections 5.4–5.5, Tables 6–7 | `回测重构_结果.xlsx`, `回测重构_*.npz` | 15–25 min |
| 11 | `step23_rho_and_demeaning.py` | Section 3.7 (demeaning), Section 6, Table 11 | `相关性与去均值.xlsx` | 3–5 min |
| 12 | `step25_robustness_new.py` | Section 6, Table 10 | `稳健性_新口径.xlsx` | 8–15 min |
| 13 | `step27_bootstrap_full.py` | Appendix C, Tables C.13–C.14 | `回测检验_完整.xlsx` | 10–20 min |
| 14 | `step28_cvar_futures_only.py` | Section 5.7 | `纯期货CVaR对照.xlsx` | 5–15 min |
| 15 | `step20_basis_risk_backtest.py` | Section 5.9 | `基差风险_直接检验.xlsx` | ~10 s |
| 16 | `step26_figures_v03.py` | Figures 2–5 (needs steps 8–10 and 15) | `Figure2_threshold_v03.png` … `Figure5_basis_test_v03.png` | seconds |
| 17 | `step29_v04_runs.py` | All v0.4 backtest variants (cached) | `v04_cache/*.npz` | 15–25 min on 8 cores, ~1 h on 2 |
| 18 | `step30_v04_analysis.py` | Tables 5, 7–9, Section 5.6 (Shapley), Section 6, Appendix D | `v04_检验结果.xlsx` | 10–20 min |
| 19 | `step31_v04_risk_checks.py` | Section 5.9 (power, $Z_2$, training window), $h_{\mathrm{zero}}$ in Table 5 | `v04_风险检验.xlsx` | 3–6 min |
| 20 | `step32_v04_tables.py` | Tables D.15–D.16 (LaTeX, read from step 18's output) | `v04_附录D_表格.tex` | seconds |
| 21 | `step33_v04_followup.py` | Table 1 (Proposition 2 on the base date), Section 5.8 (drift vs estimation), break-even interval in Table 5, Shapley sensitivity, Section 6 (winter decisions) | `v04_补充检验.xlsx` | 3–5 min |
| 22 | `step35_drift_models.py` | Section 5.8 (drift assumptions in the scenarios) | `v04_漂移设定.xlsx` | 5–15 min |
| 23 | `step36_stability.py` | Table 5 (break-even by period and seed), Section 5.6, Section 5.8 (equivalence margins) | `v04_稳定性.xlsx` | 5–15 min |
| 24 | `step37_final_checks.py` | Section 6 (single episodes, flexible reserve), Section 5.9 ($Z_2$ on non-overlapping dates) | `v04_投稿前检验.xlsx` | 5–10 min |

Scripts 29–37 reuse cached results: if a run is interrupted, start it again and it skips what is already saved.

**Not needed for Draft v0.4:** `step3`–`step14`, `step16`, `step17` and `step24b` belong to earlier drafts (which used a different loss and the published dominant-contract futures series) or were feasibility tests. They are kept so that the history in `REVISION.md` can be checked. `step6`, `step12b` and `step15` must stay in the folder because later scripts import them.

## Parameters

The base parameters (planned demand 10,000 t, demand dispersion κ = 0.20, holding cost 100 CNY/t, salvage ratio 0.9, fee 10 CNY per lot, margin rate 15%, margin-call reserve 0.30, warehouse capacity 6,000 t, α = 0.95, λ = 1, a 120-trading-day horizon, 10 t per lot) are set in `BASE` in `model_core.py` and `BASEP` in `bt_core.py`. The cash budgets θ = 0.29, 0.59, 0.88 and 1.18 are `THETAS` in `step22_backtest_redesign.py`; with the average spot price $\bar P_0$ = 3,405.2275 CNY/t they correspond to K = CNY 9.88, 20.09, 29.97 and 40.18 million.

## Licence

Code: MIT licence (see `LICENSE`). The data remain subject to the providers' terms of use.

## Citation

Please cite the paper; citation metadata are in `CITATION.cff`.
