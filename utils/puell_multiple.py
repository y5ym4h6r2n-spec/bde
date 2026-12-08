"""
BDE Puell Multiple — v6: fee-inclusive
========================================
Formula (unchanged concept):
    Puell Multiple = today's miner revenue (USD) / 365-day MA of that revenue

Interpretation (unchanged):
    < 0.5   = miners selling at a loss / near capitulation -> historic buy zone
    0.5-1.0 = below average miner revenue -> caution / opportunity
    1.0-2.0 = normal
    > 4.0   = miners extremely profitable -> historic sell zone

v6 change — what was wrong and what changed:
    v4/v5 approximated daily revenue as `subsidy(date) x 144 blocks/day x price`,
    which excludes transaction fees entirely. The original May 2026 review
    flagged this directly: in 2017 and early 2021, fees ran 20-40% of total
    miner revenue during congested periods, so a fee-exclusive Puell reads
    LOWER (more bullish/more-capitulated-looking) than reality specifically
    in the high-fee windows that matter most for the sell side. That's the
    wrong direction of error to carry into a signal meant to catch euphoria.

    v6 pulls actual total miner revenue (block subsidy + fees, in USD)
    directly from blockchain.info's public charts API, which has full daily
    history back to 2009-01-17 with no API key required. This is real
    revenue data, not an approximation — it removes the bias rather than
    just documenting it.

    The old subsidy-only calculation is kept as `compute_puell_multiple_legacy()`
    and used as an automatic fallback if blockchain.info is unreachable, so a
    single flaky external dependency can't take out the whole vote. When the
    fallback is in use, the fee-exclusion bias described above is back in
    effect for that stretch — a UserWarning is raised so it doesn't silently
    masquerade as the corrected version.
"""

from __future__ import annotations
import os
import warnings
import pandas as pd
from datetime import datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "..", "data", "miners_revenue.csv")

PUELL_BUY_THRESHOLD  = 0.5
PUELL_SELL_THRESHOLD = 4.0

# ── Legacy (subsidy-only) fallback ──────────────────────────────────────────

HALVING_DATES = [
    (pd.Timestamp("2009-01-03"),  50.0),
    (pd.Timestamp("2012-11-28"),  25.0),
    (pd.Timestamp("2016-07-09"),  12.5),
    (pd.Timestamp("2020-05-11"),   6.25),
    (pd.Timestamp("2024-04-19"),   3.125),
    (pd.Timestamp("2028-04-15"),   1.5625),
]
BLOCKS_PER_DAY = 144


def get_subsidy(date: pd.Timestamp) -> float:
    subsidy = HALVING_DATES[0][1]
    for halving_date, new_subsidy in HALVING_DATES[1:]:
        if date >= halving_date:
            subsidy = new_subsidy
        else:
            break
    return subsidy


def compute_puell_multiple_legacy(btc: pd.DataFrame) -> pd.Series:
    """Subsidy-only approximation. Kept as a fallback — see module docstring."""
    close = btc["Close"]
    subsidies = pd.Series([get_subsidy(d) for d in close.index], index=close.index)
    daily_revenue = subsidies * BLOCKS_PER_DAY * close
    ma_365 = daily_revenue.rolling(365, min_periods=365).mean()
    puell = daily_revenue / ma_365
    puell.name = "puell_multiple"
    return puell


# ── v6: fee-inclusive via blockchain.info ───────────────────────────────────

def _fetch_miners_revenue() -> pd.DataFrame:
    """
    Total daily miner revenue (subsidy + fees, USD) from blockchain.info.
    Full history from 2009-01-17, no API key. Public charts API.
    """
    import requests
    url = "https://api.blockchain.info/charts/miners-revenue"
    resp = requests.get(url, params={"timespan": "all", "format": "json", "sampled": "false"}, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    values = data.get("values", [])
    if not values:
        raise RuntimeError("No data returned from blockchain.info miners-revenue")

    df = pd.DataFrame(values)
    df["date"] = pd.to_datetime(df["x"], unit="s").dt.normalize()
    df = df.rename(columns={"y": "revenue_usd"})[["date", "revenue_usd"]]
    df = df.drop_duplicates("date").set_index("date").sort_index()
    return df


def load_miners_revenue(refresh: bool = False) -> pd.DataFrame:
    """Cache-first loader, same staleness pattern used throughout utils/."""
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    if os.path.exists(CACHE_PATH) and not refresh:
        df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        last = df.index[-1]
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        if (today - last).days <= 1:
            return df
        try:
            fresh = _fetch_miners_revenue()
            fresh.to_csv(CACHE_PATH)
            return fresh
        except Exception as e:
            warnings.warn(
                f"[BDE data] Miner revenue: refresh failed ({e}), using cached data "
                f"through {last.date()}.",
                stacklevel=2,
            )
            return df

    df = _fetch_miners_revenue()
    df.to_csv(CACHE_PATH)
    return df


def compute_puell_multiple(btc: pd.DataFrame) -> pd.Series:
    """
    Fee-inclusive Puell Multiple (v6 default). Falls back to the subsidy-only
    legacy calculation if blockchain.info is unreachable and there's no cache
    to fall back on either — never raises, matching every other engine's
    "degrade, don't crash" contract in this codebase.
    """
    try:
        revenue = load_miners_revenue()
        if revenue.empty:
            raise RuntimeError("empty miner revenue series")
        rev = revenue["revenue_usd"].reindex(btc.index, method="ffill")
        ma_365 = rev.rolling(365, min_periods=365).mean()
        puell = rev / ma_365
        puell.name = "puell_multiple"
        return puell
    except Exception as e:
        warnings.warn(
            f"[BDE data] Fee-inclusive Puell unavailable ({e}) — falling back to "
            f"subsidy-only legacy calculation (re-introduces the fee-exclusion "
            f"bias documented in the module docstring for this stretch of data).",
            stacklevel=2,
        )
        return compute_puell_multiple_legacy(btc)
