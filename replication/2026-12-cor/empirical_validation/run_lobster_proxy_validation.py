"""Raw LOBSTER/ITCH-style market-data proxy validation adapter.

The script is intentionally data-source agnostic at the venue layer.  For each
venue it expects a LOBSTER-compatible orderbook CSV and message CSV, reconstructs
point-in-time spread/depth/imbalance features, aligns venue states on a common
one-second clock, creates a fully observable future quote-cost proxy, and applies
chronological train/calibration/validation/test partitions.

No market file is bundled with this research package.  Therefore manuscript
results must not claim that this adapter was executed on raw LOBSTER or ITCH data
unless the user supplies licensed/public files and archives the resulting tables.

Example
-------
python empirical_validation/run_lobster_proxy_validation.py \
  --venue NASDAQ:path/to/orderbook.csv:path/to/message.csv \
  --horizon-seconds 5

For synchronized multi-venue data, repeat --venue with one triplet per venue.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))

from gcsor.conformal import SimultaneousConformal  # noqa: E402


def read_lobster_pair(orderbook: Path, message: Path, venue: str, levels: int = 5) -> pd.DataFrame:
    """Read a LOBSTER orderbook/message pair and return event-level state features."""
    ob = pd.read_csv(orderbook, header=None)
    msg = pd.read_csv(message, header=None)
    if len(ob) != len(msg):
        raise ValueError(f"{venue}: orderbook and message files have different row counts")
    if ob.shape[1] < 4 * levels:
        raise ValueError(f"{venue}: orderbook has fewer than {levels} requested levels")
    if msg.shape[1] < 6:
        raise ValueError(f"{venue}: message file must have six LOBSTER columns")

    # LOBSTER orderbook columns repeat ask price, ask size, bid price, bid size.
    ask_p = np.column_stack([ob.iloc[:, 4 * j].to_numpy(float) for j in range(levels)]) / 10000.0
    ask_q = np.column_stack([ob.iloc[:, 4 * j + 1].to_numpy(float) for j in range(levels)])
    bid_p = np.column_stack([ob.iloc[:, 4 * j + 2].to_numpy(float) for j in range(levels)]) / 10000.0
    bid_q = np.column_stack([ob.iloc[:, 4 * j + 3].to_numpy(float) for j in range(levels)])
    t = msg.iloc[:, 0].to_numpy(float)
    event_type = msg.iloc[:, 1].to_numpy(int)
    event_size = msg.iloc[:, 3].to_numpy(float)
    direction = msg.iloc[:, 5].to_numpy(float)

    best_ask, best_bid = ask_p[:, 0], bid_p[:, 0]
    valid = (best_ask > 0) & (best_bid > 0) & (best_ask < 1e5) & (best_bid < 1e5) & (best_ask >= best_bid)
    mid = 0.5 * (best_ask + best_bid)
    spread_bps = 1e4 * (best_ask - best_bid) / np.maximum(mid, 1e-12)
    bid_depth = bid_q.sum(axis=1)
    ask_depth = ask_q.sum(axis=1)
    depth = bid_depth + ask_depth
    imbalance = (bid_depth - ask_depth) / np.maximum(depth, 1.0)

    # Signed event flow follows LOBSTER direction convention.  The feature is
    # descriptive, not interpreted as a causal trade sign.
    signed_size = direction * event_size
    is_cancel = np.isin(event_type, [2, 3])
    is_execution = np.isin(event_type, [4, 5])

    df = pd.DataFrame({
        "seconds": t,
        "mid": mid,
        "spread_bps": spread_bps,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        "depth": depth,
        "imbalance": imbalance,
        "signed_event_size": signed_size,
        "is_cancel": is_cancel.astype(float),
        "is_execution": is_execution.astype(float),
    })
    df = df.loc[valid].copy()
    df["clock_second"] = np.floor(df["seconds"]).astype(int)

    # Last book state in the second + flow statistics accumulated during it.
    state = df.groupby("clock_second", as_index=False).agg(
        mid=("mid", "last"),
        spread_bps=("spread_bps", "last"),
        bid_depth=("bid_depth", "last"),
        ask_depth=("ask_depth", "last"),
        depth=("depth", "last"),
        imbalance=("imbalance", "last"),
        order_flow=("signed_event_size", "sum"),
        cancel_rate=("is_cancel", "mean"),
        trade_activity=("is_execution", "mean"),
    )
    state["log_mid_return"] = np.log(state.mid).diff().fillna(0.0)
    state["realized_vol"] = state.log_mid_return.rolling(30, min_periods=5).std().fillna(0.0) * np.sqrt(30.0)
    state["venue"] = venue
    return state


def align_venues(venue_states: list[pd.DataFrame], horizon_seconds: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Align venue states and return time, X[T,m,10], Y[T,m], venue names."""
    if not venue_states:
        raise ValueError("at least one venue is required")
    names = [str(v.venue.iloc[0]) for v in venue_states]
    starts = [int(v.clock_second.min()) for v in venue_states]
    ends = [int(v.clock_second.max()) for v in venue_states]
    grid = np.arange(max(starts), min(ends) + 1, dtype=int)
    if len(grid) <= horizon_seconds + 20:
        raise ValueError("insufficient overlapping clock range after venue alignment")

    aligned = []
    for v in venue_states:
        x = v.set_index("clock_second").reindex(grid).ffill().bfill()
        aligned.append(x)

    m, T = len(aligned), len(grid)
    mids = np.column_stack([a.mid.to_numpy(float) for a in aligned])
    cross_mid = np.median(mids, axis=1)
    X = np.zeros((T, m, 10), dtype=float)
    Y = np.full((T, m), np.nan, dtype=float)

    for j, a in enumerate(aligned):
        X[:, j, 0] = a.spread_bps.to_numpy(float)
        X[:, j, 1] = np.log1p(a.depth.to_numpy(float))
        X[:, j, 2] = a.imbalance.to_numpy(float)
        X[:, j, 3] = np.tanh(a.order_flow.to_numpy(float) / np.maximum(a.depth.to_numpy(float), 1.0))
        X[:, j, 4] = a.cancel_rate.to_numpy(float)
        X[:, j, 5] = a.trade_activity.to_numpy(float)
        X[:, j, 6] = 1e4 * a.realized_vol.to_numpy(float)
        X[:, j, 7] = 0.0  # fees require a date-specific external schedule
        X[:, j, 8] = 0.0  # feed/network latency is not identifiable from LOBSTER timestamps alone
        X[:, j, 9] = 1e4 * (a.mid.to_numpy(float) - cross_mid) / np.maximum(cross_mid, 1e-12)

        future_mid = a.mid.shift(-horizon_seconds).to_numpy(float)
        quote_move = 1e4 * np.abs(future_mid - a.mid.to_numpy(float)) / np.maximum(a.mid.to_numpy(float), 1e-12)
        Y[:, j] = 0.5 * a.spread_bps.to_numpy(float) + quote_move

    valid = np.all(np.isfinite(Y), axis=1)
    return grid[valid], X[valid], Y[valid], names


def chronological_split(n: int) -> dict[str, np.ndarray]:
    bounds = [0, int(0.50*n), int(0.70*n), int(0.85*n), n]
    labels = ["train", "calibration", "validation", "test"]
    return {lab: np.arange(bounds[i], bounds[i+1]) for i, lab in enumerate(labels)}


def fit_and_evaluate(times: np.ndarray, X: np.ndarray, Y: np.ndarray, names: list[str], out: Path) -> dict:
    """Fit pooled ridge, calibrate a simultaneous rectangle and archive diagnostics."""
    split = chronological_split(len(times))
    T, m, p = X.shape
    venue_onehot = np.tile(np.eye(m), (T, 1))
    D = np.hstack([X.reshape(T*m, p), venue_onehot])
    yvec = Y.reshape(T*m)
    scaler = StandardScaler()
    train_rows = np.concatenate([np.arange(t*m, (t+1)*m) for t in split["train"]])
    model = Ridge(alpha=8.0).fit(scaler.fit_transform(D[train_rows]), yvec[train_rows])
    pred = model.predict(scaler.transform(D)).reshape(T, m)

    # Build the scale from pre-decision spread, volatility, cancellations, and
    # cross-venue dislocation.  Coefficients are fixed and never estimated from
    # future outcomes.
    scale = np.maximum(
        0.10 + 0.10*X[:, :, 0] + 0.04*X[:, :, 6] + 0.10*X[:, :, 4] + 0.05*np.abs(X[:, :, 9]),
        1e-6,
    )
    conf = SimultaneousConformal(alpha=0.10).fit(Y[split["calibration"]], pred[split["calibration"]], scale[split["calibration"]])
    half = conf.half_width(scale)
    coverage, marginal = conf.coverage(Y[split["test"]], pred[split["test"]], half[split["test"]])

    rows = []
    for lab, idx in split.items():
        err = Y[idx] - pred[idx]
        rows.append({
            "Partition": lab,
            "StartClockSecond": int(times[idx[0]]),
            "EndClockSecond": int(times[idx[-1]]),
            "Observations": len(idx),
            "MAE_bps": float(np.mean(np.abs(err))),
            "RMSE_bps": float(np.sqrt(np.mean(err*err))),
        })
    pd.DataFrame(rows).to_csv(out / "lobster_chronological_partition_results.csv", index=False)

    feature_rows = []
    for j, name in enumerate(names):
        idx = split["test"]
        feature_rows.append({
            "Venue": name,
            "MeanSpread_bps": float(X[idx, j, 0].mean()),
            "P95Spread_bps": float(np.quantile(X[idx, j, 0], .95)),
            "MeanLogDepth": float(X[idx, j, 1].mean()),
            "MeanImbalance": float(X[idx, j, 2].mean()),
            "SDImbalance": float(X[idx, j, 2].std(ddof=1)),
            "MarginalCoverage": float(marginal[j]),
        })
    pd.DataFrame(feature_rows).to_csv(out / "lobster_spread_depth_imbalance_diagnostics.csv", index=False)

    return {
        "evidentiary_status": "raw market-data proxy validation; not live routed fills",
        "venues": names,
        "n_aligned_seconds": int(T),
        "target_horizon_is_forward_quote_proxy": True,
        "simultaneous_test_coverage": float(coverage),
        "qhat": float(conf.qhat_),
    }


def _parse_venue_arg(value: str) -> tuple[str, Path, Path]:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--venue must be NAME:ORDERBOOK_CSV:MESSAGE_CSV")
    return parts[0], Path(parts[1]), Path(parts[2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", action="append", required=True, type=_parse_venue_arg,
                    help="NAME:ORDERBOOK_CSV:MESSAGE_CSV; repeat for synchronized venues")
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--horizon-seconds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "external_raw_market_validation"))
    args = ap.parse_args()

    states = []
    for name, ob, msg in args.venue:
        states.append(read_lobster_pair(ob, msg, name, levels=args.levels))
    times, X, Y, names = align_venues(states, args.horizon_seconds)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = fit_and_evaluate(times, X, Y, names, out)
    meta.update({"horizon_seconds": args.horizon_seconds, "levels": args.levels})
    (out / "validation_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
