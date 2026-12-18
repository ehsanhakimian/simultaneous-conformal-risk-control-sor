"""Validate and standardize synchronized multi-venue microstructure records.

This adapter performs strict schema/integrity checks only. It intentionally does not download,
reconstruct, or fabricate proprietary exchange data. Expected input is one CSV/Parquet table on a
common decision clock with one row per (timestamp, symbol, venue). The supervised target is market_cost_proxy_bps, a common-horizon post-decision market observable defined for every venue regardless of the selected route; it is not a counterfactual realized fill cost.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = [
    "timestamp", "symbol", "venue", "spread_bps", "depth", "queue_imbalance",
    "order_flow", "cancel_intensity", "trade_to_order", "volatility",
    "fee_bps", "latency_ms", "dislocation_bps", "market_cost_proxy_bps", "capacity_share",
]
NUMERIC = [c for c in REQUIRED if c not in {"timestamp", "symbol", "venue"}]
NONNEGATIVE = ["spread_bps", "depth", "cancel_intensity", "trade_to_order", "volatility", "latency_ms", "capacity_share"]


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise ValueError("Input must be CSV or Parquet")


def validate(df: pd.DataFrame, *, min_venues: int = 2, require_capacity: bool = True) -> dict:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("Input contains no rows")

    if df[["timestamp", "symbol", "venue"]].isna().any().any():
        raise ValueError("timestamp, symbol, and venue may not contain missing values")

    bad_numeric = []
    for c in NUMERIC:
        converted = pd.to_numeric(df[c], errors="coerce")
        bad = int(converted.isna().sum() - df[c].isna().sum())
        if bad > 0:
            bad_numeric.append((c, bad))
        df[c] = converted
    if bad_numeric:
        raise ValueError(f"Non-numeric values found in numeric columns: {bad_numeric}")
    if df[NUMERIC].isna().any().any():
        cols = df[NUMERIC].columns[df[NUMERIC].isna().any()].tolist()
        raise ValueError(f"Missing values in required numeric columns: {cols}")
    if not np.isfinite(df[NUMERIC].to_numpy(float)).all():
        raise ValueError("Required numeric columns contain inf/-inf")

    for c in NONNEGATIVE:
        if (df[c] < 0).any():
            raise ValueError(f"{c} must be nonnegative")
    if (df["queue_imbalance"].abs() > 1.000001).any():
        raise ValueError("queue_imbalance must lie in [-1, 1]")

    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamp contains values that cannot be parsed")
    df["timestamp"] = ts

    dup = int(df.duplicated(["timestamp", "symbol", "venue"]).sum())
    if dup:
        raise ValueError(f"Found {dup} duplicate timestamp/symbol/venue rows")

    group = df.groupby(["symbol", "timestamp"], sort=False)
    venue_counts = group["venue"].nunique()
    insufficient = int((venue_counts < min_venues).sum())
    if insufficient:
        raise ValueError(f"Found {insufficient} decision times with fewer than {min_venues} venues")

    capacity_sum = group["capacity_share"].sum()
    capacity_short = int((capacity_sum < 1.0 - 1e-10).sum())
    if require_capacity and capacity_short:
        raise ValueError(
            f"Found {capacity_short} decision times where total capacity_share < 1; "
            "a unit parent order would be infeasible"
        )

    report = {
        "rows": int(len(df)),
        "symbols": int(df["symbol"].nunique()),
        "venues": int(df["venue"].nunique()),
        "decision_times": int(len(venue_counts)),
        "start_utc": df["timestamp"].min().isoformat(),
        "end_utc": df["timestamp"].max().isoformat(),
        "min_venues_per_decision": int(venue_counts.min()),
        "median_venues_per_decision": float(venue_counts.median()),
        "max_venues_per_decision": int(venue_counts.max()),
        "min_total_capacity_share": float(capacity_sum.min()),
        "capacity_infeasible_decisions": capacity_short,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="CSV or Parquet with one row per timestamp/symbol/venue")
    ap.add_argument("--out", default="data/real_market_standardized.parquet")
    ap.add_argument("--report", default="data/real_market_validation_report.json")
    ap.add_argument("--min-venues", type=int, default=2)
    ap.add_argument(
        "--allow-capacity-shortfall", action="store_true",
        help="Validate but do not reject decision times with total capacity_share < 1",
    )
    args = ap.parse_args()

    df = load(Path(args.input))
    report = validate(
        df, min_venues=max(1, args.min_venues),
        require_capacity=not args.allow_capacity_shortfall,
    )
    df = df.sort_values(["symbol", "timestamp", "venue"], kind="stable").reset_index(drop=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out, index=False)
    except (ImportError, ModuleNotFoundError):
        out = out.with_suffix(".csv")
        df.to_csv(out, index=False)
        report["storage_fallback"] = "CSV (Parquet engine unavailable)"
    report["output"] = str(out)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Validated {report['rows']:,} rows, {report['symbols']} symbol(s), "
        f"{report['venues']} venues, {report['decision_times']:,} decision times; wrote {out}"
    )
    print(f"Validation report: {report_path}")


if __name__ == "__main__":
    main()
