"""
BDE Fear & Greed Index Client
==============================
Source: alternative.me (free, no API key required)
Endpoint: https://api.alternative.me/fng/?limit=0&format=json

Data: daily Fear & Greed score 0-100
    0-24   = Extreme Fear
    25-44  = Fear
    45-55  = Neutral
    56-74  = Greed
    75-100 = Extreme Greed

Use in BDE:
    Buy side:  Extreme Fear (< 20) = opportunity context
    Sell side: Extreme Greed (> 75) = distribution context

This is an independent signal — it's based on volatility, market
momentum, social media, surveys, dominance, and trends. Not price alone.
It is NOT a timing signal on its own. It is a context signal.

Caching: stored in BDE/data/fear_greed.csv. Refreshed if stale > 1 day.
"""

import os
import json
import requests
import pandas as pd
from datetime import datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "..", "data", "fear_greed.csv")

EXTREME_FEAR_THRESHOLD = 20
EXTREME_GREED_THRESHOLD = 75


def fetch_fear_greed() -> pd.DataFrame:
    """
    Fetch full Fear & Greed history from alternative.me.
    Returns DataFrame indexed by date with column 'fng_value' (int).
    """
    url = "https://api.alternative.me/fng/?limit=0&format=json"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()["data"]
    records = []
    for row in data:
        try:
            date = pd.to_datetime(int(row["timestamp"]), unit="s").normalize()
            records.append({
                "date": date,
                "fng_value": int(row["value"]),
                "fng_label": str(row["value_classification"]),
            })
        except Exception:
            continue
    df = pd.DataFrame(records).set_index("date").sort_index()
    return df


def load_fear_greed(refresh: bool = False) -> pd.DataFrame:
    """
    Load Fear & Greed data, using cache if fresh.
    Returns DataFrame indexed by date.
    """
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    if os.path.exists(CACHE_PATH) and not refresh:
        df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        last = df.index[-1]
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        if (today - last).days <= 1:
            return df
        # Stale — refresh
    try:
        df = fetch_fear_greed()
        df.to_csv(CACHE_PATH)
        return df
    except Exception as e:
        if os.path.exists(CACHE_PATH):
            print(f"  [Fear & Greed] Refresh failed ({e}), using cached data.")
            df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            return df
        raise RuntimeError(f"Fear & Greed: no cache and fetch failed: {e}")


def get_current_fng() -> dict:
    """Get the most recent Fear & Greed value."""
    df = load_fear_greed()
    latest = df.iloc[-1]
    return {
        "date": df.index[-1],
        "value": int(latest["fng_value"]),
        "label": latest["fng_label"],
        "extreme_fear": int(latest["fng_value"]) <= EXTREME_FEAR_THRESHOLD,
        "extreme_greed": int(latest["fng_value"]) >= EXTREME_GREED_THRESHOLD,
    }
