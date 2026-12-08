"""
BDE Funding Rate Client (v6 — new in this version)
====================================================
Purpose: perpetual futures funding rate as a cycle-adaptive positioning signal.

Why this exists (see BDE_v6_changelog.md for full rationale):
    Puell Multiple, Power Law Z, and Fear & Greed are all *absolute magnitude*
    signals — they were calibrated on cycles with much larger drawdowns
    (92.6x -> 20.9x -> 7.9x bottom-to-top multiples, shrinking every cycle).
    If a future bear stays shallower than 2018/2022, those signals may simply
    never reach their historical "capitulation" levels.

    Funding rate does not have this problem. It measures leveraged positioning,
    not price level. Persistent negative funding during a bear market means
    leveraged shorts are paying longs to stay short — i.e. the crowd is
    positioned for further downside even as spot capitulates — which has
    historically coincided with real bottoms regardless of how far price fell
    to get there. Persistent strongly positive funding is the mirror signal
    on the euphoria side (over-levered longs paying to stay long).

Data source and a real limitation, stated honestly:
    Primary: Binance USD-M futures public API (fapi.binance.com), BTCUSDT
    perpetual. No API key required. BUT Binance blocks requests from many
    cloud-provider and some non-US IPs ("restricted location" per their ToS) —
    this blocked every fetch attempt from the sandbox this file was built in.
    It may or may not be blocked from wherever you actually run BDE_v6 — that
    depends on network origin, not on this code. If it's blocked, this module
    degrades gracefully (same pattern as Puell/FNG elsewhere in this codebase):
    the funding-rate votes simply become unavailable (None) rather than
    crashing anything.

    Fallback (live only, NOT usable for backtesting): OKX's public funding
    rate history endpoint. It works from environments where Binance doesn't,
    but OKX only retains a few months of history — it cannot backfill 2018 or
    2021/2022. There is effectively no free, deep-history funding-rate source
    covering those two cycles: liquid perpetual funding data with reliable
    long history really only exists from ~2019-2020 onward. This means the
    funding-rate votes CANNOT be walk-forward validated against the 2018
    bottom, and only partially against the 2021 top / 2022 bottom. Treat them
    as forward-looking additions, not signals with the same historical
    pedigree as Puell or Power Law Z. Say so wherever this is reported.

Aggregation:
    Binance/OKX report funding at 8-hour intervals. We resample to one
    row per calendar day (mean of that day's funding events) so it lines
    up with the daily cadence every other engine in this system uses.
"""

from __future__ import annotations
import os
import warnings
import pandas as pd
from datetime import datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "..", "data", "funding_rate.csv")

# Binance perpetuals launched Sept 2019 — no reliable funding data before this
# for any venue. Callers must not assume history reaches further back.
FUNDING_DATA_START = pd.Timestamp("2019-09-01")

# Thresholds (per the June 2026 stress-test report's proposal):
# persistent extreme positive funding for 14+ days = leveraged-long euphoria
# persistent negative funding during a bear = capitulation / short-crowding
FUNDING_EXTREME_POSITIVE = 0.0005   # 0.05% per 8h
FUNDING_PERSIST_DAYS = 14


def _fetch_binance() -> pd.DataFrame:
    import requests
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    start_ms = int(FUNDING_DATA_START.timestamp() * 1000)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    rows = []
    cursor = start_ms
    while cursor < now_ms:
        resp = requests.get(
            url,
            params={"symbol": "BTCUSDT", "startTime": cursor, "limit": 1000},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("code"):
            # Binance returns {"code": ..., "msg": ...} on block/error instead
            # of a list — surface it as a real failure so the caller falls
            # back rather than silently caching an empty result.
            raise RuntimeError(f"Binance funding rate: {data.get('msg', data)}")
        if not data:
            break
        rows.extend(data)
        if len(data) < 1000:
            break
        cursor = int(data[-1]["fundingTime"]) + 1

    if not rows:
        raise RuntimeError("No data returned from Binance funding rate endpoint")

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms").dt.normalize()
    df["fundingRate"] = df["fundingRate"].astype(float)
    daily = df.groupby("date")["fundingRate"].mean().rename("funding_rate")
    return daily.to_frame()


def _fetch_okx_recent() -> pd.DataFrame:
    """
    OKX public funding-rate-history — live fallback only. Retains roughly the
    trailing ~3 months; do not rely on this for anything historical.
    """
    import requests
    url = "https://www.okx.com/api/v5/public/funding-rate-history"
    rows = []
    before = None
    for _ in range(20):   # OKX paginates ~100 rows/call; 20 calls is ample for 3 months
        params = {"instId": "BTC-USDT-SWAP", "limit": 100}
        if before:
            params["before"] = before
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", [])
        if not data:
            break
        rows.extend(data)
        before = data[-1]["fundingTime"]

    if not rows:
        raise RuntimeError("No data returned from OKX funding rate endpoint")

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms").dt.normalize()
    df["fundingRate"] = df["fundingRate"].astype(float)
    daily = df.groupby("date")["fundingRate"].mean().rename("funding_rate")
    return daily.to_frame()


def fetch_funding_rate() -> pd.DataFrame:
    """
    Try Binance (deep history) first, then OKX (live-only, ~3mo) as fallback.
    Raises only if both fail — callers (load_funding_rate, and ultimately the
    Opportunity/Euphoria engines) treat that as "signal unavailable", not fatal.
    """
    try:
        return _fetch_binance()
    except Exception as e_binance:
        warnings.warn(
            f"[BDE data] Funding rate: Binance fetch failed ({e_binance}), "
            f"trying OKX fallback (live-recent-only, no deep history).",
            stacklevel=2,
        )
        return _fetch_okx_recent()


def load_funding_rate(refresh: bool = False) -> pd.DataFrame:
    """
    Load funding rate data, cache-first, same staleness pattern as
    utils/fear_greed.py. Returns empty DataFrame (not an exception) if no
    cache exists and every live source fails — callers must handle this by
    treating the funding-rate vote as unavailable, exactly like Puell/FNG
    already do when their sources are down.
    """
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    if os.path.exists(CACHE_PATH) and not refresh:
        df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        last = df.index[-1]
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        if (today - last).days <= 1:
            return df

    try:
        df = fetch_funding_rate()
        # v6.1: MERGE with the cache instead of overwriting it. The OKX fallback
        # only returns ~1 month, so overwriting wiped the Binance history
        # (2019+) whenever Binance was unreachable. New values win on overlap.
        if os.path.exists(CACHE_PATH):
            try:
                old = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
                old.index = pd.to_datetime(old.index).tz_localize(None)
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df = pd.concat([old[~old.index.isin(df.index)], df]).sort_index()
            except Exception:
                pass
        df.to_csv(CACHE_PATH)
        return df
    except Exception as e:
        if os.path.exists(CACHE_PATH):
            warnings.warn(
                f"[BDE data] Funding rate: refresh failed ({e}), using cached data.",
                stacklevel=2,
            )
            df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            return df
        warnings.warn(
            f"[BDE data] Funding rate: no cache and every source failed ({e}). "
            f"Funding-rate votes will be unavailable.",
            stacklevel=2,
        )
        return pd.DataFrame(columns=["funding_rate"])
