"""
BDE CVDD – Cumulative Value Days Destroyed
==========================================
On-chain valuation model developed by Willy Woo that has historically
identified long-term Bitcoin price floors.

Formula
-------
    CVDD(t) = Σ CDD(i) / (days_since_genesis(t) × 6,000,000)

Where:
    CDD(i)             = Coin Days Destroyed on day i (on-chain metric)
    days_since_genesis = calendar days since the Bitcoin genesis block
                         (2009-01-03), inclusive up to t
    6,000,000          = Woo's empirical scaling constant

Interpretation
--------------
    Price at or below CVDD → historically very strong buy zone.
    Price well above CVDD  → bull market territory.

Data source
-----------
    CDD is fetched from NASDAQ Data Link (formerly Quandl), dataset BCHAIN/BCDDE.
    This is a free public dataset; a free API key is recommended.

    Getting a free key (takes ~2 minutes):
        https://data.nasdaq.com/account/profile
    Then set in your environment:
        export NASDAQ_API_KEY=your_key_here
    Or add to BDE_v5/config.py:
        NASDAQ_API_KEY = "your_key_here"

    The module falls back to the DEMO key if none is provided.
    DEMO is rate-limited to ~50 requests/day, which is fine for normal use
    since data is cached for 24 hours.

Usage
-----
    from utils.cvdd import compute_cvdd, plot_cvdd

    cvdd = compute_cvdd()
    plot_cvdd(btc_close, cvdd)
"""

import os
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "..", "data")
CDD_CACHE = os.path.join(DATA_DIR, "cdd_daily.csv")

GENESIS    = pd.Timestamp("2009-01-03")
_CVDD_SCALE = 6_000_000


# ── API key resolution ────────────────────────────────────────────────────────

def _nasdaq_api_key() -> str:
    """
    Return the NASDAQ Data Link API key.
    Resolution order:
        1. NASDAQ_API_KEY environment variable
        2. NASDAQ_API_KEY in BDE_v5/config.py
        3. "DEMO" fallback (rate-limited to ~50 req/day)
    """
    # 1. Environment variable
    key = os.environ.get("NASDAQ_API_KEY", "").strip()
    if key:
        return key

    # 2. config.py
    try:
        import config as _cfg
        key = getattr(_cfg, "NASDAQ_API_KEY", "").strip()
        if key:
            return key
    except ImportError:
        pass

    return "DEMO"


# ── Fetch ─────────────────────────────────────────────────────────────────────

def _fetch_cdd() -> pd.DataFrame:
    """
    Fetch Bitcoin Coin Days Destroyed from NASDAQ Data Link (BCHAIN/BCDDE).

    Returns a DataFrame with column 'cdd' and a daily DatetimeIndex,
    sorted ascending from ~2009-01-09.
    """
    api_key = _nasdaq_api_key()
    url = "https://data.nasdaq.com/api/v3/datasets/BCHAIN/BCDDE.json"

    resp = requests.get(
        url,
        params={"api_key": api_key, "order": "asc"},
        timeout=30,
    )

    # Helpful error for rate limiting or auth issues
    if resp.status_code == 429:
        raise RuntimeError(
            "NASDAQ Data Link rate limit hit. "
            "Register for a free key at https://data.nasdaq.com/account/profile "
            "and set NASDAQ_API_KEY in your environment or config.py."
        )
    if resp.status_code == 403:
        raise RuntimeError(
            "NASDAQ Data Link API key rejected (status 403). "
            "Register at https://data.nasdaq.com/account/profile for a free key "
            "and set NASDAQ_API_KEY in your environment or config.py."
        )
    resp.raise_for_status()

    payload = resp.json()
    ds = payload.get("dataset", {})
    rows = ds.get("data", [])

    if not rows:
        raise RuntimeError("NASDAQ Data Link returned empty dataset for BCHAIN/BCDDE.")

    df = pd.DataFrame(rows, columns=["date", "cdd"])
    df.index = pd.to_datetime(df["date"]).dt.normalize()
    df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    df = df[["cdd"]].astype(float)

    # Fill small gaps (weekends appear in some date ranges)
    full_range = pd.date_range(df.index[0], df.index[-1], freq="D")
    df = df.reindex(full_range)
    df.index.name = "Date"
    df["cdd"] = df["cdd"].interpolate(method="time", limit=7).fillna(0)

    return df


# ── Cache ──────────────────────────────────────────────────────────────────────

def _load_cdd(refresh: bool = False) -> pd.DataFrame:
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CDD_CACHE) and not refresh:
        df = pd.read_csv(CDD_CACHE, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        last  = df.index[-1]
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        if (today - last).days <= 1:
            return df
        try:
            fresh = _fetch_cdd()
            fresh.to_csv(CDD_CACHE)
            return fresh
        except Exception as exc:
            warnings.warn(
                f"[BDE CVDD] CDD refresh failed ({exc}), "
                f"using cached data through {last.date()}.",
                stacklevel=2,
            )
            return df
    else:
        df = _fetch_cdd()
        df.to_csv(CDD_CACHE)
        return df


# ── Compute ───────────────────────────────────────────────────────────────────

def compute_cvdd(refresh: bool = False) -> pd.Series:
    """
    Compute CVDD from Bitcoin Coin Days Destroyed.

    Returns a daily pd.Series in USD (DatetimeIndex, tz-naive).
    """
    cdd = _load_cdd(refresh=refresh)["cdd"]

    days_elapsed = ((cdd.index - GENESIS).days + 1).astype(float)
    cumulative_cdd = cdd.cumsum()
    cvdd = cumulative_cdd / (days_elapsed * _CVDD_SCALE)

    cvdd.name = "cvdd"
    return cvdd


# ── Signal helper ─────────────────────────────────────────────────────────────

def cvdd_signal(btc_close: pd.Series, cvdd: pd.Series = None) -> pd.Series:
    """
    Return price / CVDD ratio. Values < 1.0 = historic buy zone.
    """
    if cvdd is None:
        cvdd = compute_cvdd()
    combined = pd.concat(
        [btc_close.rename("price"), cvdd.rename("cvdd")],
        axis=1, join="inner",
    )
    ratio = combined["price"] / combined["cvdd"]
    ratio.name = "price_to_cvdd"
    return ratio


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_cvdd(
    btc_close: pd.Series,
    cvdd: pd.Series = None,
    ax=None,
    title: str = "Bitcoin Price vs CVDD",
    start: str = "2011-01-01",
):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    if cvdd is None:
        cvdd = compute_cvdd()

    combined = pd.concat(
        [btc_close.rename("price"), cvdd.rename("cvdd")],
        axis=1, join="inner",
    ).loc[start:]

    price = combined["price"]
    cv    = combined["cvdd"]

    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 7))

    ax.semilogy(price.index, price.values, color="black", linewidth=1.0, label="BTC Price")
    ax.semilogy(cv.index, cv.values, color="#26c6da", linewidth=1.5, linestyle="--", label="CVDD")

    below = price[price <= cv]
    if not below.empty:
        ax.scatter(below.index, below.values, color="#26c6da", s=8, alpha=0.6, label="Price ≤ CVDD")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Price (USD, log scale)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.grid(True, which="both", alpha=0.2, linestyle=":")
    ax.legend(loc="upper left", fontsize=9)
    return ax
