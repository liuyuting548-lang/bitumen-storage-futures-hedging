# Joint procurement and futures hedging for bitumen
[![DOI](https://zenodo.org/badge/github/1498400567.svg)](https://doi.org/10.5281/zenodo.25257062)

Replication code for the paper:

> Liu, Y. *Joint Procurement and Futures Hedging for Bitumen under Price and Demand Uncertainty: A Mean-CVaR Model with Integer Lots and Margin Constraints.* Working paper, 2026.

The code solves a mean-CVaR mixed-integer linear program that jointly decides winter storage and SHFE bitumen futures hedging, backtests it out of sample against hedge-ratio benchmarks and a simple rule, and reproduces every table and figure in the paper.

Code comments and console messages are in Chinese; this README describes each script in English.

## Requirements

Python 3.10 or later (tested with Python 3.13). Install the packages with

```bash
pip install -r requirements.txt
```

The optimisation uses the open-source HiGHS solver through `highspy`; no commercial solver is needed.

## Data

All results use one file, `数据/沥青现货与基差_生意社_全部.csv`: daily bitumen spot prices from 100ppi (生意社) together with the nearby and dominant SHFE futures prices, 9 October 2013 to 11 December 2026 (3,204 trading days). The raw data are not redistributed here because they belong to the data provider. Download them with

```bash
python3 step2_download_spot_history.py
```

The script calls the open-source [AKShare](https://github.com/akfamily/akshare) function `futures_spot_price_daily` one month at a time, takes about an hour, and can be restarted: it skips months that are already saved. It stops at 11 December 2026, the end of the paper's sample. Data revisions by the provider may cause small differences from the published numbers.

## Running the code

Run the scripts from this folder, in this order. Every script reads its inputs from and writes its outputs to the `数据` (data) folder.

| Script | Paper | Output | Approx. time |
|---|---|---|---|
| `step2_download_spot_history.py` | Section 4.1 | data file | ~1 h |
| `figure1_prices_basis.py` | Figure 1 | `Figure1_prices_basis.png` | seconds |
| `model_core.py` | Sections 3–4 (model, scenarios, parameters) | imported by the others | — |
| `step3_model_v1.py` | Section 5.1, Table 2 | `模型结果_基准.csv` | seconds |
| `step4_sensitivity.py` | Section 5.2, Figures 3–6 | `敏感性分析结果.xlsx`, figures | a few minutes |
| `step5_out_of_sample.py` | Section 5.3 (winter backtest) | `样本外检验结果.xlsx` | 1–2 min |
| `step6_benchmarks_tests_robustness.py` | Sections 5.3–5.5, Tables 3–5 | `基准_显著性_稳健性结果.xlsx` | 5–10 min |
| `step7_figures.py` | Figures 2 and 7 | `Figure2_holding_cost.png`, `Figure7_out_of_sample.png` | a few minutes |
| `step8_rule_failure_oos.py` | Section 5.6, Table 6 | `规则失效_样本外检验结果.xlsx` | 10–15 min |
| `step9_demand_price_corr.py` | Section 5.7, Table 7 | `需求价格相关_检验结果.xlsx` | 2–5 min |
| `step10_margin_call_stress.py` | Section 5.7 (margin calls) | `追加保证金_压力测试结果.xlsx` | ~10 s |
| `step11_fhs_robustness.py` | Section 5.7 (filtered historical simulation) | `FHS_稳健性检验结果.xlsx` | 4–6 min |
| `step12_capital_budget.py` | Section 6 (total capital budget) | `总资金约束_对比结果.xlsx` | 5–8 min |
| `step13_capital_robustness_figure.py` | Section 6.2, Table 8, Figure 8 | `总资金约束_稳健性结果.xlsx`, `Figure8_capital_budget.png` | 6–8 min |

Times are for a recent laptop. On macOS, run long scripts from Terminal rather than IDLE, for example `cd` into this folder and then `python3 step8_rule_failure_oos.py`.

`step4_sensitivity.py` and `step5_out_of_sample.py` also save preliminary versions of the holding-cost and winter-backtest figures (`step4_holding_cost_preliminary.png`, `step5_winter_backtest_preliminary.png`); the versions in the paper are produced by `step7_figures.py`.

Base parameters (margin rate 15%, margin budget CNY 3 million, warehouse capacity 6,000 t, expected demand 10,000 t, holding cost 100 CNY/t, salvage ratio 0.9, fee 10 CNY per lot, demand coefficient of variation 0.20, α = 0.95, λ = 1, a 120-trading-day horizon, 10 t per lot) are set in `BASE` in `model_core.py`. Demand scenarios and bootstrap tests use fixed random seeds, so the results are reproducible.

## Licence

Code: MIT licence (see `LICENSE`). The data remain subject to the provider's terms of use.

## Citation

Please cite the paper; citation metadata are in `CITATION.cff`.
