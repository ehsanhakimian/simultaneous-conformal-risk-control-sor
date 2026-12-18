"""Check chronological alignment and the integrity of market inputs."""

from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np

REQUIRED = ["exchange_timestamp","receive_timestamp","venue","symbol","side","bid","ask","bid_size","ask_size"]
OPTIONAL = ["event_type","price","size","order_id","fee_bps","rebate_bps","clearing_fee_bps","transaction_tax_bps","borrow_cost_bps","listing_start","listing_end"]


def write_schema(path: str | Path) -> None:
    schema = {
        "description": "Point-in-time synchronized multi-venue MBO/MBP input contract for simultaneous conformal risk-control validation.",
        "required_columns": REQUIRED,
        "optional_columns": OPTIONAL,
        "rules": [
            "exchange_timestamp and receive_timestamp must parse as timestamps",
            "receive_timestamp may not precede exchange_timestamp",
            "bid <= ask; sizes nonnegative",
            "symbol/venue observations must be historically active when listing history is supplied",
            "fee/rebate schedules must be mapped by effective date rather than current fee tables",
            "duplicate venue-symbol-timestamp rows require an explicit event sequence or deduplication rule",
            "the supervised target must be a fixed-horizon market-cost proxy observable at every venue, not a route-dependent realized fill outcome",
        ],
    }
    Path(path).write_text(json.dumps(schema, indent=2), encoding="utf-8")


def validate_frame(df: pd.DataFrame, *, min_venues: int = 2) -> dict:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    x = df.copy()
    for c in ["exchange_timestamp","receive_timestamp"]:
        x[c] = pd.to_datetime(x[c], errors="coerce", utc=True)
    if x[["exchange_timestamp","receive_timestamp"]].isna().any().any():
        raise ValueError("unparseable timestamp")
    if (x["receive_timestamp"] < x["exchange_timestamp"]).any():
        raise ValueError("receive timestamp precedes exchange timestamp")
    for c in ["bid","ask","bid_size","ask_size"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
        if (~np.isfinite(x[c])).any():
            raise ValueError(f"nonfinite {c}")
    if (x["bid"] > x["ask"]).any():
        raise ValueError("crossed book observation detected")
    if (x[["bid_size","ask_size"]] < 0).any().any():
        raise ValueError("negative displayed size")
    venues = int(x["venue"].nunique())
    if venues < min_venues:
        raise ValueError("insufficient venue count for routing study")
    duplicates = int(x.duplicated(["exchange_timestamp","venue","symbol"]).sum())
    return {"rows": int(len(x)), "venues": venues, "symbols": int(x["symbol"].nunique()), "duplicate_keys": duplicates}


def survivorship_audit(universe: pd.DataFrame) -> dict:
    """Check that a historical security universe retains exit/delisting information."""
    required = {"symbol","listing_start","listing_end"}
    if not required.issubset(universe.columns):
        raise ValueError("historical universe requires symbol, listing_start, listing_end")
    u = universe.copy()
    u["listing_start"] = pd.to_datetime(u["listing_start"], errors="coerce")
    u["listing_end"] = pd.to_datetime(u["listing_end"], errors="coerce")
    if u["listing_start"].isna().any():
        raise ValueError("missing listing_start")
    exits = int(u["listing_end"].notna().sum())
    return {"securities": int(len(u)), "historical_exits_retained": exits, "exit_fraction": float(exits/max(len(u),1))}
