# Empirical rigor module

This folder implements journal-style empirical safeguards for SC-PSD while keeping the scientific object straight: SC-PSD is a multi-venue execution router, not a security-selection strategy.

Run from the package root:

```bash
PYTHONPATH=code python empirical_rigor/run_empirical_rigor.py
PYTHONPATH=code pytest -q code/tests empirical_validation/tests empirical_rigor/tests
```

The module adds expanding walk-forward testing, transaction-cost decomposition, moving-block inference, White-style reality-check and Romano-Wolf-style multiple-testing corrections, execution-savings risk diagnostics, regime analysis, parameter sensitivity, and point-in-time leakage checks. All numerical coefficients in the cost stress layer are synthetic unless explicitly replaced by dated exchange/vendor inputs.
