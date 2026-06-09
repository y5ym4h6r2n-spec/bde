"""
BDE Hash Ribbons
================
Hash Ribbons is a miner capitulation indicator.

Logic:
    - Compute 30-day and 60-day moving averages of Bitcoin's estimated hashrate.
    - When 30DMA crosses BELOW 60DMA: miners are capitulating (selling BTC to
      cover costs). This is a stress signal — bear market deepening.
    - When 30DMA crosses BACK ABOVE 60DMA: capitulation is over. Historically
      one of the strongest buy signals in BTC's history.
    - Optional: wait for 10DMA of price to cross above 20DMA price MA after
      hashrate recovery for additional confirmation.

Data source:
    Yahoo Finance does not have hashrate data.
    We approximate using BTC mining difficulty from blockchain.info (free, no key).
    Mining difficulty is proportional to hashrate and available via public API.

    Endpoint: https://blockchain.info/charts/difficulty?timespan=all&format=json
    Alternative: https://blockchain.info/q/getdifficulty (current only)

    If the API is unavailable, Hash Ribbons cannot be computed and returns None.
    The system degrades gracefully — it's an additional signal, not required.

Historical performance:
    Hash Ribbons recovery has historically preceded major BTC recoveries:
    2019, 2020, 2023. It is a lagging indicator (fires after capitulation ends)
    which makes it consistent with the Recovery Capture Philosophy.
"""

import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "..", "data", "hash_ribbons.csv")

FAST_WINDOW = 30   # days
SLOW_WINDOW = 60   # days


def _fetch_difficulty() -> pd.Series:
    """
    Fetch Bitcoin mining difficulty history.
    Primary: blockchain.info charts API
    Fallback: CoinGecko doesn't have difficulty, so we try alternative endpoint.
    Returns Series of difficulty values indexed by date.
    """
    urls = [
        "https://api.blockchain.info/charts/difficulty?timespan=5years&format=json&sampled=true",
        "https://blockchain.info/charts/difficulty?timespan=5years&format=json&sampled=true",
    ]
    data = None
    for url in urls:
        try:
            resp = requests.get(url, timeout=20, headers={"Accept": "application/json"})
            if resp.status_code == 200 and resp.text.strip():
                data = resp.json().get("values", [])
                if data:
                    break
        except Exception:
            continue

    if not data:
        raise RuntimeError("All blockchain.info difficulty endpoints failed or returned empty.")

    records = {}
    for point in data:
        date = pd.Timestamp(int(point["x"]), unit="s").normalize()
        records[date] = float(point["y"])
    s = pd.Series(records).sort_index()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    all_days = pd.date_range(s.index[0], s.index[-1], freq="D")
    s = s.reindex(all_days).ffill()
    return s


def load_difficulty(refresh: bool = False) -> pd.Series | None:
    """Load mining difficulty, using cache if fresh."""
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    if os.path.exists(CACHE_PATH) and not refresh:
        s = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True).iloc[:, 0]
        s.index = pd.to_datetime(s.index).tz_localize(None)
        last = s.index[-1]
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        if (today - last).days <= 3:   # difficulty updates ~2 weeks, cache 3 days
            return s

    try:
        s = _fetch_difficulty()
        s.to_csv(CACHE_PATH)
        return s
    except Exception as e:
        if os.path.exists(CACHE_PATH):
            print(f"  [Hash Ribbons] Refresh failed ({e}), using cache.")
            s = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True).iloc[:, 0]
            s.index = pd.to_datetime(s.index).tz_localize(None)
            return s
        print(f"  [Hash Ribbons] Unavailable: {e}. Signal will show N/A.")
        return None


def compute_hash_ribbons(difficulty: pd.Series) -> pd.DataFrame:
    """
    Compute Hash Ribbon signals from difficulty series.

    Returns DataFrame with columns:
        fast_ma:          30-day MA of difficulty
        slow_ma:          60-day MA of difficulty
        capitulating:     True when fast < slow (miners under stress)
        recovery:         True when fast crosses back above slow (capitulation over)
        recovery_active:  True for 30 days after a recovery cross (persistence)
    """
    df = pd.DataFrame(index=difficulty.index)
    df["difficulty"] = difficulty
    df["fast_ma"] = difficulty.rolling(FAST_WINDOW, min_periods=FAST_WINDOW).mean()
    df["slow_ma"] = difficulty.rolling(SLOW_WINDOW, min_periods=SLOW_WINDOW).mean()

    df["capitulating"] = df["fast_ma"] < df["slow_ma"]

    # Recovery cross: fast was below slow, now above
    fast_above = df["fast_ma"] >= df["slow_ma"]
    fast_was_below = df["fast_ma"].shift(1) < df["slow_ma"].shift(1)
    df["recovery_cross"] = fast_above & fast_was_below

    # Persist recovery signal for 30 days
    df["recovery_active"] = df["recovery_cross"].rolling(30, min_periods=1).max().astype(bool)

    return df


def get_hash_ribbon_signal(btc_index: pd.DatetimeIndex, refresh: bool = False) -> pd.DataFrame | None:
    """
    Returns Hash Ribbon signals aligned to BTC's daily index.
    Returns None if difficulty data is unavailable.
    """
    difficulty = load_difficulty(refresh=refresh)
    if difficulty is None:
        return None

    hr = compute_hash_ribbons(difficulty)
    # Align to BTC index
    aligned = hr.reindex(btc_index, method="ffill")
    return aligned
