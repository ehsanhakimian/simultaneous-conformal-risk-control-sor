# SC-PSD empirical validation module

This folder is the audit layer for the manuscript **Simultaneous Conformal Risk Control for Multi-Venue Smart Order Routing**. It is kept separate from the core implementation in `code/` so that theorem diagnostics, comparator studies, external-data checks, and sensitivity experiments remain auditable.

## Evidence blocks

### 1. Controlled validation (`run_empirical_validation.py`)

This script generates the forecasting ablation, routing benchmarks, theorem-linked diagnostics, repeated-seed robustness study, distribution-shift stress tests, graph falsification exercise, and scalability profile. The revised diagnostic block also checks the execution-proxy decision-loss theorem on the simultaneous conformal event.

### 2. Major-revision extensions (`major_revision_extensions.py`)

This script adds two evidence blocks requested in the major revision:

- **Factorial paired-effect study.** It varies `alpha` in {0.05, 0.10, 0.20}, `lambda` in {0.10, 0.20, 0.80}, venue count in {4, 8, 12}, and four PSD specifications (Diagonal, ResidualCov, DynamicGraph, PermutedGraph). Six fixed independent seeds are used in every cell. The archived tables report paired differences against ConformalDiag and 95% Student-t confidence intervals for mean cost, within-test dispersion, maximum venue share, and CVaR95.
- **External NASDAQ-ITCH published-parameter transfer.** The script imports only the three *lit-pool* mean/variance coefficients reported by Ji, Xu, and Zhu for PSX, BX, and NASDAQ. Their synthetic dark-pool coefficients are deliberately excluded. The resulting curves and 66 feasible allocations for a 10-share parent order provide an external market-derived proxy check.

The second block is **not** a re-estimation from raw ITCH files, a live multi-venue routing backtest, or a profitability test. It is labeled in the paper as a **market-data proxy validation / published-parameter transfer**.

### 3. Raw LOBSTER/ITCH adapter (`run_lobster_proxy_validation.py`)

A separate adapter is provided for a future raw-feed validation when synchronized source files are legally available. It accepts LOBSTER-compatible message/order-book CSV pairs, aligns venue states on a common one-second grid, and computes point-in-time spread, top-five depth, imbalance, signed order flow, cancellation activity, trade activity, realized volatility, and cross-venue dislocation. It enforces chronological 50/20/15/15 train/calibration/validation/test partitions and reports simultaneous conformal coverage.

No raw LOBSTER/ITCH file is bundled with this package, and the manuscript does not claim that this adapter was executed on proprietary data.

## Reproduction

From the package root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r code/requirements.txt
PYTHONPATH=code python empirical_validation/run_empirical_validation.py
PYTHONPATH=code python empirical_validation/major_revision_extensions.py
```

For the raw-data adapter, see its `--help` output and supply the required venue files explicitly. It never downloads, fabricates, or silently imputes missing exchange observations.

## Principal archived outputs

- `results/empirical_validation/tables/execution_proxy_decision_regret_diagnostics.csv`
- `results/empirical_validation/tables/effect_size_grid_seed_level.csv`
- `results/empirical_validation/tables/effect_size_grid_paired_ci.csv`
- `results/empirical_validation/tables/effect_size_grid_summary.csv`
- `results/empirical_validation/tables/external_itch_parameter_transfer_curves.csv`
- `results/empirical_validation/tables/external_itch_three_lit_action_surface.csv`
- `results/empirical_validation/tables/external_itch_three_lit_mv_transfer.csv`
- `data/external_market_proxy/jxz_itch_lit_pool_parameters.csv`

## Evidentiary boundary

The policy-performance outcomes in the manuscript remain controlled simulation. The external parameter transfer adds market-derived grounding but does not convert those outcomes into evidence of actual fills, realized slippage, or live execution savings. The graph construction remains optional; dynamic and node-permuted graph specifications are deliberately retained as a falsification comparison rather than promoted as an independent source of economic superiority.
