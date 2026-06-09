"""
BDE Puell Multiple
==================
Measures miner stress relative to historical norms.

Formula:
    Daily miner revenue (USD) = block subsidy (BTC) × BTC price
    Puell Multiple = today's revenue / 365-day MA of revenue

Interpretation:
    < 0.5   = miners selling at a loss / near capitulation → historic buy zone
    0.5-1.0 = below average miner revenue → caution / opportunity
    1.0-2.0 = normal
    > 4.0   = miners extremely profitable → historic sell zone

Has marked every major BTC bottom:
    2015, 2018, 2020, 2022 — all had Puell < 0.5

Data source:
    Block subsidy schedule is hardcoded (known in advance from Bitcoin protocol).
    BTC price from our existing Yahoo Finance data.
    No external API needed for the calculation itself.

Block subsidy schedule (halvings occur every 210,000 blocks):
    Block 0        – 209,999:   50 BTC   (genesis 2009-01-03)
    Block 210,000  – 419,999:   25 BTC   (halving 2012-11-28)
    Block 420,000  – 629,999:   12.5 BTC (halving 2016-07-09)
    Block 630,000  – 839,999:   6.25 BTC (halving 2020-05-11)
    Block 840,000  – 1,049,999: 3.125 BTC (halving 2024-04-19)
    Block 1,050,000+:           1.5625 BTC (halving ~2028)

We approximate daily miner revenue as:
    subsidy(date) × 144 blocks/day × BTC_price(date)

144 blocks/day is the protocol target (1 block per 10 minutes).
Actual blocks vary but average close to 144 over any meaningful period.
"""

import pandas as pd
import numpy as np


# ── Block subsidy schedule ────────────────────────────────────────────────────

HALVING_DATES = [
    (pd.Timestamp("2009-01-03"),  50.0),
    (pd.Timestamp("2012-11-28"),  25.0),
    (pd.Timestamp("2016-07-09"),  12.5),
    (pd.Timestamp("2020-05-11"),   6.25),
    (pd.Timestamp("2024-04-19"),   3.125),
    (pd.Timestamp("2028-04-15"),   1.5625),  # estimated
]

BLOCKS_PER_DAY = 144

PUELL_BUY_THRESHOLD  = 0.5   # below = capitulation = opportunity
PUELL_SELL_THRESHOLD = 4.0   # above = miners extremely profitable = danger


def get_subsidy(date: pd.Timestamp) -> float:
    """Return the block subsidy in BTC for a given date."""
    subsidy = HALVING_DATES[0][1]
    for halving_date, new_subsidy in HALVING_DATES[1:]:
        if date >= halving_date:
            subsidy = new_subsidy
        else:
            break
    return subsidy


def compute_puell_multiple(btc: pd.DataFrame) -> pd.Series:
    """
    Compute Puell Multiple from BTC price data.

    Args:
        btc: Daily BTC OHLCV DataFrame (from data_loader.load_btc())

    Returns:
        Series of Puell Multiple values indexed by date.
        NaN for the first 365 days (insufficient history for MA).
    """
    close = btc["Close"]

    # Daily miner revenue approximation
    subsidies = pd.Series(
        [get_subsidy(d) for d in close.index],
        index=close.index
    )
    daily_revenue = subsidies * BLOCKS_PER_DAY * close

    # 365-day moving average of revenue
    ma_365 = daily_revenue.rolling(365, min_periods=365).mean()

    puell = daily_revenue / ma_365
    puell.name = "puell_multiple"
    return puell
