# Conformal Cost Certificates and Allocation Stability in Multi-Venue Smart Order Routing

Research code, controlled-experiment replication files and approved daily historical-market summaries. Author: Ehsan Hakimian, UAS for Business & Society, Vienna. Version prepared 18 December 2026.

## Setup
Python 3.11+:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=code:revision pytest -q code/tests empirical_validation/tests empirical_rigor/tests revision
```

The controlled experiment is regenerated with:
```bash
python revision/run_revision.py
python revision/certified_selection.py
python revision/run_refinement.py
python revision/render_results.py
python revision/render_refinement.py
```
The legacy simulation, robustness and validation scripts and original outputs are retained under code/, empirical_validation/, empirical_rigor/, data/ and results/. The supplied NASDAQ lit-pool parameter values are attributed to Ji, Xu and Zhu (DOI 10.1287/opre.2024.0771) in the associated research, not a redistribution of raw ITCH records.

## Historical quote-proxy replication
The author ran the historical evaluation using Tardis first-of-month Kraken and Bitstamp BTC/USD spot top-five book samples. The public results are restricted to day-level summary statistics, tables and plots, file metadata and checksums. Kraken and Bitstamp market data via Tardis.dev. Raw snapshots, aligned panels, decision-level market outputs and trained model weights are not distributed. Tardis support confirmed on 18 December 2026 that these described publication and replication uses are covered by clauses 9.3 and 9.4, without additional permission or fee, subject to the applicable terms. See DATA_USE_NOTE.md. Researchers with appropriate data-use rights may acquire the original input from the provider. See https://docs.tardis.dev/legal/terms-of-service and https://docs.tardis.dev/downloadable-csv-files. The date-dependent Kraken identifiers are encoded in revision/market_proxy.py. Only run the following after confirming the applicable terms:
```bash
python revision/market_proxy.py pilot --confirm-terms
python revision/market_proxy.py all --confirm-terms
python revision/market_proxy.py return --confirm-terms
mkdir -p results/market_proxy
unzip -o market_derived_private/MARKET_RESULTS_FOR_REVIEW.zip -d results/market_proxy
python revision/render_market.py
```
Downloading and evaluating the source inputs is a local-only operation. The five authorized summary and metadata files are supplied in results/market_proxy/; to validate and regenerate the existing public market tables and plot without acquiring raw inputs, run python revision/render_market.py. Do not commit private raw files, aligned panels, decision-level outputs, fitted models or other material outside the authorized scope.

## Citation and scope
CITATION.cff records the research software metadata. This work concerns observable quote proxies and constrained allocation, rather than actual executions. The main/supplementary publication documents are held separately for journal submission. Code licensing is subject to the author's approval; third-party data retain their own terms.
