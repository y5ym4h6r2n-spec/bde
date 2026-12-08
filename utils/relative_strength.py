"""
BDE Relative Strength (ETH/BTC) — v6 dominance proxy
=====================================================
Purpose: a free, deep-history substitute for "BTC dominance."

Why a substitute instead of the real thing:
    The June 2026 stress-test report proposed BTC dominance (rising during a
    bear = smart money concentrating in BTC specifically = accumulation
    signal; collapsing during a bull = money rotating into alts = euphoria
    signal) as a cycle-adaptive addition. True BTC dominance requires total
    crypto market-cap history across thousands of assets. CoinGecko's
    historical global market-cap endpoint — the free source that report
    assumed — now returns HTTP 10005 "PRO API subscribers only" (checked
    2026-08-14; this evidently changed since the report was written). No
    other free, no-key source with multi-year daily history was found.

    ETH/BTC price ratio is the substitute: it's the classic crypto-native
    proxy for the same underlying rotation. A falling ETH/BTC ratio means
    BTC is outperforming ETH — money concentrating in BTC, same economic
    read as rising dominance. A rising ratio means capital rotating toward
    the largest alt, historically a late-bull/euphoria tell ("alt season").
    It is a narrower proxy than true dominance (one alt, not the whole
    market) but it is free, has full history back to 2017 on the same
    Coinbase feed already used for BTC, and captures the same rotation
    dynamic the report was after. Label it as a proxy everywhere it's shown.

Data source:
    ETH-USD daily OHLCV from Coinbase Exchange's public REST API — identical
    fetch pattern to BTC in utils/data_loader.py, so v6's history and v5's
    BTC history come from the same venue and share exchange-basis quirks
    (rather than mixing a Coinbase BTC series with a Yahoo-sourced ETH series,
    which would reintroduce the cross-venue drift documented in the v5
    Power Law Z investigation).
"""

from __future__ import annotations
import os
import time
import warnings
import pandas as pd
from datetime import datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "..", "data", "eth_daily.csv")

RELIABLE_START = pd.Timestamp("2017-01-01")   # matches BTC's RELIABLE_START

# Trailing window over which we judge ETH/BTC trend direction.
RS_TREND_WINDOW = 45   # days

# Vote thresholds: ratio must have moved this much over the window to count
# as a real rotation rather than noise.
RS_DOMINANCE_RISING_THRESHOLD = -0.10   # ETH/BTC down >=10% over window -> BTC dominance vote (accumulation context)
RS_ALT_SEASON_THRESHOLD       =  0.15   # ETH/BTC up   >=15% over window -> alt-season vote (euphoria context)


def _fetch_eth_coinbase(start: str = "2017-01-01") -> pd.DataFrame:
    """Same pagination pattern as data_loader._fetch_coinbase_btc."""
    import requests

    url = "https://api.exchange.coinbase.com/products/ETH-USD/candles"
    headers = {"User-Agent": "BDE/1.0 (+https://github.com/y5ym4h6r2n-spec/bde-v5)"}
    end_cap = pd.Timestamp(datetime.now(timezone.utc).date())
    cur = pd.Timestamp(start)
    step = pd.Timedelta(days=300)
    rows = []

    while cur < end_cap:
        seg_end = min(cur + step, end_cap)
        resp = requests.get(
            url,
            params={"granularity": 86400, "start": cur.isoformat(), "end": seg_end.isoformat()},
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        rows.extend(resp.json())
        cur = seg_end
        time.sleep(0.34)

    if not rows:
        raise RuntimeError("No data returned from Coinbase for ETH-USD")

    df = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
    df.index = pd.to_datetime(df["time"], unit="s").dt.tz_localize(None)
    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    return df[df.index < today]


def load_eth(refresh: bool = False) -> pd.DataFrame:
    """Cache-first ETH-USD loader, same staleness pattern as load_btc()."""
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    if os.path.exists(CACHE_PATH) and not refresh:
        df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        last = df.index[-1]
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        if (today - last).days > 1:
            try:
                fresh = _fetch_eth_coinbase(str(RELIABLE_START.date()))
                fresh.to_csv(CACHE_PATH)
                return fresh
            except Exception as e:
                warnings.warn(
                    f"[BDE data] ETH: refresh failed ({e}), using cached data through {last.date()}.",
                    stacklevel=2,
                )
                return df
        return df

    df = _fetch_eth_coinbase(str(RELIABLE_START.date()))
    df.to_csv(CACHE_PATH)
    return df


def calc_eth_btc_relative_strength(btc_close: pd.Series, eth_close: pd.Series) -> pd.DataFrame:
    """
    Returns a DataFrame indexed like btc_close (inner-joined with eth_close)
    with columns:
        eth_btc_ratio        raw ETH/BTC price ratio
        rs_change_45d        % change in the ratio over RS_TREND_WINDOW days
        dominance_rising     True = BTC outperforming ETH over the window
                              (accumulation-context vote for OpportunityEngine)
        alt_season           True = ETH sharply outperforming BTC over the
                              window (euphoria-context vote for EuphoriaEngine)
    """
    idx = btc_close.index.intersection(eth_close.index)
    ratio = (eth_close.loc[idx] / btc_close.loc[idx]).rename("eth_btc_ratio")

    df = ratio.to_frame()
    df["rs_change_45d"] = df["eth_btc_ratio"].pct_change(RS_TREND_WINDOW)
    df["dominance_rising"] = df["rs_change_45d"] <= RS_DOMINANCE_RISING_THRESHOLD
    df["alt_season"] = df["rs_change_45d"] >= RS_ALT_SEASON_THRESHOLD
    return df
