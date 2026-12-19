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
