##### Simultaneous Conformal Risk Control for Multi-Venue Smart Order Routing

Reproducibility repository for the manuscript “Simultaneous Conformal Risk Control for Multi-Venue Smart Order Routing.”

# Contents

- `code/` — core SC-PSD routing, conformal calibration, models, metrics, and tests.
- `empirical_validation/` — theorem diagnostics, benchmark studies, sensitivity experiments, distribution-shift tests, graph falsification, and external market-proxy validation.
- `empirical_rigor/` — walk-forward validation, cost decomposition, bootstrap inference, multiple-testing checks, and data-integrity diagnostics.
- `visualization/` — scripts used to regenerate the publication figures.
- `data/` — generated simulation outputs, routing allocations, and published market-proxy coefficients used by the external validation.
- `results/` — archived tables, diagnostics, statistical outputs, and publication figures.
- `manuscript/` — LaTeX manuscript/supplement sources and bibliography for cross-reference.

# Evidence boundary

The routing-policy comparisons are controlled simulations. The external market-data extension is a **published-parameter transfer** using lit-pool coefficients reported from synchronized NASDAQ BX, PSX, and Nasdaq Stock Market ITCH books in Ji, Xu, and Zhu (2026). It is **not** a new reconstruction of raw ITCH messages and **not** a live multi-venue execution backtest. No proprietary NASDAQ ITCH or LOBSTER raw files are redistributed here.

A raw-data adapter is included for future use with legally obtained LOBSTER/ITCH-style files supplied by the researcher.

## Reproduce

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate              # Linux/macOS
# .venv\Scripts\Activate.ps1          # Windows PowerShell
pip install -r requirements.txt

PYTHONPATH=code python code/run_experiment.py --out results --data-out data
PYTHONPATH=code python code/run_multiseed.py
PYTHONPATH=code python empirical_validation/run_empirical_validation.py
PYTHONPATH=code python empirical_validation/major_revision_extensions.py
PYTHONPATH=code python empirical_rigor/run_empirical_rigor.py
python visualization/generate_all_figures.py
PYTHONPATH=code python -m pytest -q code/tests empirical_validation/tests empirical_rigor/tests
```

#  Key archived outputs

- `results/empirical_validation/tables/effect_size_grid_paired_ci.csv`
- `results/empirical_validation/tables/execution_proxy_decision_regret_diagnostics.csv`
- `results/empirical_validation/tables/external_itch_parameter_transfer_curves.csv`
- `results/empirical_validation/tables/external_itch_three_lit_action_surface.csv`
- `results/empirical_validation/tables/monte_carlo_paired_inference.csv`
- `results/empirical_rigor/tables/walk_forward_policy_results.csv`
- `results/empirical_rigor/tables/white_reality_check.json`
- `data/external_market_proxy/jxz_itch_lit_pool_parameters.csv`

# Author

Ehsan Hakimian  
University of Applied Sciences for Business & Society BFI Vienna  
ORCID: 0009-0001-4721-1361

## Citation

Citation metadata are provided in `CITATION.cff`. Add the journal DOI to that file once the article is published.


