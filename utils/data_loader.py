"""
BDE Data Loader
===============
Single source of truth for all price data.

Sources:
- BTC  → Binance public REST API (BTCUSDT daily klines, no key required)
- SPX  → FRED CSV endpoint (series SP500, no key required)
- DXY  → FRED CSV endpoint (series DTWEXBGS — Fed's Nominal Broad Dollar Index)

Design decisions:
- No API keys required for any source.
- Data is cached to CSV in BDE/data/ to avoid redundant downloads.
- Pre-2017 data is flagged as LOW_QUALITY for BTC. Do not rely on it for statistics.
- All returned DataFrames have a DatetimeIndex (UTC-normalized, tz-naive).
- Callers receive a plain DataFrame; caching is internal.
- Data is validated on load — anomalies are logged as warnings, not crashes.
"""

import os
import warnings
import pandas as pd
from io import StringIO
from datetime import datetime, timezone

# ── Paths ────────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "..", "data")
BTC_CACHE = os.path.join(DATA_DIR, "btc_daily.csv")
SPX_CACHE = os.path.join(DATA_DIR, "spx_daily.csv")
DXY_CACHE = os.path.join(DATA_DIR, "dxy_daily.csv")

# Pre-2017 BTC data from any source is unreliable.
RELIABLE_START = pd.Timestamp("2017-01-01")


# ── Fetch: Binance ────────────────────────────────────────────────────────────

def _fetch_binance_btc(start: str = "2014-01-01") -> pd.DataFrame:
    """
    Download BTCUSDT daily OHLCV from Binance public REST API.
    No API key required. Paginates automatically (1 000 candles/request).
    Drops the current incomplete candle.
    """
    import requests

    url = "https://api.binance.com/api/v3/klines"
    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    all_rows = []

    while True:
        resp = requests.get(
            url,
            params={
                "symbol": "BTCUSDT",
                "interval": "1d",
                "startTime": start_ms,
                "limit": 1000,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break
        all_rows.extend(data)
        if len(data) < 1000:
            break
        start_ms = data[-1][0] + 1  # advance past the last returned candle

    if not all_rows:
        raise RuntimeError("No data returned from Binance for BTCUSDT")

    df = pd.DataFrame(
        all_rows,
        columns=[
            "Open time", "Open", "High", "Low", "Close", "Volume",
            "Close time", "Quote volume", "Trades",
            "Taker buy base", "Taker buy quote", "Ignore",
        ],
    )
    df.index = pd.to_datetime(df["Open time"], unit="ms").dt.tz_localize(None)
    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)

    # Drop today's incomplete candle
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    df = df[df.index < today]
    return df


# ── Fetch: Coinbase (fallback when Binance is geo-blocked) ───────────────────

def _fetch_coinbase_btc(start: str = "2017-01-01") -> pd.DataFrame:
    """
    Download BTC-USD daily OHLCV from Coinbase Exchange public REST API.
    No API key required. Used as a fallback when Binance returns HTTP 451
    (Binance geo-blocks cloud-provider / US IPs, e.g. Streamlit Cloud).

    Starts at RELIABLE_START (2017-01-01), NOT Coinbase's full 2015 history.
    Rationale: Coinbase BTC-USD goes back to mid-2015, but pulling that far
    makes the cycle detector add a spurious pre-2017 cycle (Dec-2017 top with a
    truncated ~$368 "bottom") that (a) rests on data the loader itself flags
    LOW_QUALITY and (b) doesn't exist when running on Binance (whose BTCUSDT
    market only starts Aug-2017). Capping here keeps Cloud output identical to
    local and out of the unreliable pre-2017 range.

    Coinbase returns up to 300 candles per request as
    [time, low, high, open, close, volume], so we page in 300-day windows.
    Drops the current incomplete candle.
    """
    import time as _time
    import requests

    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    headers = {"User-Agent": "BDE/1.0 (+https://github.com/y5ym4h6r2n-spec/bde-v5)"}
    end_cap = pd.Timestamp(datetime.now(timezone.utc).date())
    cur = pd.Timestamp(start)
    step = pd.Timedelta(days=300)
    rows = []

    while cur < end_cap:
        seg_end = min(cur + step, end_cap)
        resp = requests.get(
            url,
            params={
                "granularity": 86400,
                "start": cur.isoformat(),
                "end": seg_end.isoformat(),
            },
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        rows.extend(resp.json())
        cur = seg_end
        _time.sleep(0.34)  # stay under Coinbase's public rate limit

    if not rows:
        raise RuntimeError("No data returned from Coinbase for BTC-USD")

    df = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
    df.index = pd.to_datetime(df["time"], unit="s").dt.tz_localize(None)
    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    today = pd.Timestamp(datetime.now(timezone.utc).date())
    df = df[df.index < today]
    return df


def _fetch_btc(start: str = "2017-01-01") -> pd.DataFrame:
    """
    BTC fetch — ONE deterministic source for every environment.

    Uses Coinbase BTC-USD (capped at 2017-01-01) on all hosts. Coinbase is the
    only no-key source reachable everywhere we run: local machines AND cloud
    hosts. (Binance returns HTTP 451 to cloud/US IPs such as Streamlit Cloud, so
    using it locally would make local and Cloud diverge — different exchange,
    different start date, different cycle multiples.) Pinning a single source on
    every host guarantees local and Cloud produce identical history and
    therefore identical cycle/returns stats.

    `_fetch_binance_btc` is kept above for reference/manual use but is no longer
    in the automatic path, to avoid source-dependent divergence across domains.
    """
    return _fetch_coinbase_btc(start)


# ── Fetch: FRED ───────────────────────────────────────────────────────────────

def _fetch_fred(series_id: str) -> pd.DataFrame:
    """
    Download daily data from FRED via the public CSV endpoint (no API key).

    Returns a DataFrame with columns [Open, High, Low, Close, Volume] where
    Open/High/Low mirror Close and Volume is 0 — matching the shape that
    downstream code expects.

    FRED uses "." for missing observations; those rows are dropped.
    """
    import requests

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    df = pd.read_csv(StringIO(resp.text), index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    df.columns = ["Close"]

    # Remove FRED missing-value sentinel
    df = df[df["Close"] != "."].copy()
    df["Close"] = df["Close"].astype(float)
    df = df.dropna(subset=["Close"])

    # Pad OHLV columns so callers don't need to special-case macro series
    df["Open"] = df["Close"]
    df["High"] = df["Close"]
    df["Low"] = df["Close"]
    df["Volume"] = 0.0

    if df.empty:
        raise RuntimeError(f"No data returned from FRED for series {series_id}")
    return df


# ── Validation ────────────────────────────────────────────────────────────────

def _validate(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Sanity-check a price DataFrame. Logs warnings for anomalies and
    interpolates/drops bad rows where safe. Never crashes.

    Checks:
    1. Single-day moves > 50%  — likely bad data
    2. More than 3 consecutive missing weekdays — gap in data
    3. BTC price below $100 after 2017 — physically impossible
    4. Negative or zero prices — corrupted data
    """
    if "Close" not in df.columns:
        return df

    close = df["Close"].copy()

    # 1. Extreme single-day moves (>50%)
    daily_returns = close.pct_change().abs()
    bad_moves = daily_returns[daily_returns > 0.50]
    if not bad_moves.empty:
        for date, ret in bad_moves.items():
            warnings.warn(
                f"[BDE data] {ticker}: suspicious {ret:.0%} move on {date.date()} "
                f"(${float(close.get(date, 0)):,.0f}). Possible bad data.",
                stacklevel=3,
            )

    # 2. Consecutive missing weekdays (>3)
    all_calendar_days = pd.date_range(df.index[0], df.index[-1], freq="D")
    missing = all_calendar_days.difference(df.index)
    if len(missing) > 0:
        missing_weekdays = [d for d in missing if d.weekday() < 5]
        if len(missing_weekdays) > 3:
            gaps = []
            run_start = missing_weekdays[0]
            run_len = 1
            for i in range(1, len(missing_weekdays)):
                if (missing_weekdays[i] - missing_weekdays[i - 1]).days == 1:
                    run_len += 1
                else:
                    if run_len > 3:
                        gaps.append((run_start, run_len))
                    run_start = missing_weekdays[i]
                    run_len = 1
            if run_len > 3:
                gaps.append((run_start, run_len))
            for gap_start, gap_len in gaps:
                warnings.warn(
                    f"[BDE data] {ticker}: {gap_len} consecutive missing weekdays "
                    f"starting {gap_start.date()}. Data may be incomplete.",
                    stacklevel=3,
                )

    # 3. Zero or negative prices
    bad_prices = close[close <= 0]
    if not bad_prices.empty:
        warnings.warn(
            f"[BDE data] {ticker}: {len(bad_prices)} rows with zero/negative Close — dropped.",
            stacklevel=3,
        )
        df = df[df["Close"] > 0]

    # 4. BTC-specific: price below $100 after 2017
    if "BTC" in ticker.upper():
        post_2017 = df[df.index >= pd.Timestamp("2017-01-01")]
        absurd = post_2017[post_2017["Close"] < 100]
        if not absurd.empty:
            warnings.warn(
                f"[BDE data] {ticker}: {len(absurd)} rows with BTC < $100 after 2017 "
                f"— likely corrupted. Rows dropped.",
                stacklevel=3,
            )
            df = df[
                ~(
                    (df.index >= pd.Timestamp("2017-01-01"))
                    & (df["Close"] < 100)
                )
            ]

    return df


# ── Cache layer ───────────────────────────────────────────────────────────────

def _load_or_fetch(cache_path: str, fetch_fn, label: str, refresh: bool = False) -> pd.DataFrame:
    """
    Return cached data if fresh (≤1 day old); otherwise call fetch_fn to refresh.
    Falls back to stale cache if the fetch fails, rather than crashing.

    Parameters
    ----------
    cache_path : str
        Path to the CSV cache file.
    fetch_fn : callable
        Zero-argument callable that returns a fresh DataFrame.
    label : str
        Human-readable name used in warning messages (e.g. "BTC", "SPX").
    refresh : bool
        If True, bypass the staleness check and force a fresh download.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(cache_path) and not refresh:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        last = df.index[-1]
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        if (today - last).days > 1:
            try:
                fresh = fetch_fn()
                fresh.to_csv(cache_path)
                df = fresh
            except Exception as e:
                warnings.warn(
                    f"[BDE data] {label}: refresh failed ({e}), "
                    f"using cached data through {last.date()}.",
                    stacklevel=2,
                )
    else:
        df = fetch_fn()
        df.to_csv(cache_path)

    return _validate(df, label)


# ── Public API ────────────────────────────────────────────────────────────────

def load_btc(refresh: bool = False) -> pd.DataFrame:
    """
    Returns BTCUSDT daily OHLCV from Binance.

    Adds column:
        reliable (bool) — False for rows before 2017-01-01.

    Use df[df.reliable] for any statistics that must be credible.
    """
    df = _load_or_fetch(BTC_CACHE, _fetch_btc, "BTC", refresh=refresh)
    df["reliable"] = df.index >= RELIABLE_START
    return df


def load_spx(refresh: bool = False) -> pd.DataFrame:
    """Returns S&P 500 daily closing price from FRED (series SP500)."""
    return _load_or_fetch(
        SPX_CACHE,
        lambda: _fetch_fred("SP500"),
        "SPX",
        refresh=refresh,
    )


def load_dxy(refresh: bool = False) -> pd.DataFrame:
    """
    Returns the Nominal Broad U.S. Dollar Index from FRED (series DTWEXBGS).
    This is the Federal Reserve's trade-weighted dollar index — a cleaner
    macro measure than the ICE DXY and available daily without an API key.
    """
    return _load_or_fetch(
        DXY_CACHE,
        lambda: _fetch_fred("DTWEXBGS"),
        "DXY",
        refresh=refresh,
    )


def align(*dfs: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """
    Inner-join multiple DataFrames on their DatetimeIndex.
    Use when you need BTC, SPX, DXY to share the same rows.
    """
    combined = pd.concat(
        [df[["Close"]].rename(columns={"Close": f"c{i}"}) for i, df in enumerate(dfs)],
        axis=1,
        join="inner",
    )
    idx = combined.index
    return tuple(df.loc[idx] for df in dfs)
