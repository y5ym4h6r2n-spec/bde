"""
Staged entry (v6.2)
===================
A BUY at Opportunity STRONG deploys 50% of the allocation (STAGED_ENTRY in
capital_allocation.py). Before v6.2 nothing ever deployed the other 50%: once
the position was LONG, further BUYs were ignored. This module defines the ADD
signal that deploys it.

While a half-size position is held, ADD fires at the first daily close where
any of these holds:
  1. Opportunity is EXCEPTIONAL (the staging rule's original intent)
  2. the close is within ADD_NEAR_FLOOR (10%) of the live price floor
     (realized price x the previous bear's bottom ratio; see floor_model.py).
     Past bottoms closed 7-27% above that floor.
  3. Confirmation is CONFIRMED (price structure, not just an RSI bounce)

This rule is untested: 2018 and 2022 BUYs were EXCEPTIONAL (full size), so no
half-size position has existed before 2026.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from config import ADD_NEAR_FLOOR, FLOOR_DAILY_FILE

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def entry_size(opportunity_level: str) -> float:
    """Share of the allocation a BUY deploys."""
    from engines.capital_allocation import STAGED_ENTRY
    return float(STAGED_ENTRY.get(opportunity_level, 1.0))


def load_live_floor() -> pd.Series | None:
    """Daily live floor (walk-forward) from site/data/floor_daily.json, or None.
    Written by floor_model.py; missing until the first floor-model run."""
    path = os.path.join(_ROOT, FLOOR_DAILY_FILE)
    try:
        with open(path) as fh:
            d = json.load(fh)
        s = pd.Series(d["live_floor"], index=pd.to_datetime(d["date"]), dtype=float)
        return s[~s.index.duplicated()].sort_index()
    except Exception:
        return None


def floor_on(floor: pd.Series | None, date) -> float | None:
    """Live floor for `date`; the last known value up to 5 days back (the floor
    moves about 1% a month, and today's value is written after the close)."""
    if floor is None or not len(floor):
        return None
    s = floor.loc[:pd.Timestamp(date)]
    if not len(s) or (pd.Timestamp(date) - s.index[-1]).days > 5:
        return None
    return float(s.iloc[-1])


def add_reasons(opp, conf, close: float, live_floor: float | None) -> list[str]:
    """Reasons an ADD fires today (empty list = no ADD)."""
    reasons = []
    if opp.opportunity_level == "EXCEPTIONAL":
        reasons.append("Opportunity EXCEPTIONAL")
    if live_floor and close <= live_floor * (1 + ADD_NEAR_FLOOR):
        reasons.append(f"close within {ADD_NEAR_FLOOR:.0%} of the live floor (${live_floor:,.0f})")
    if conf.state == "CONFIRMED":
        reasons.append("Confirmation CONFIRMED")
    return reasons


def blended_cost(price_1: float, price_2: float) -> float:
    """Average cost when equal amounts of money are spent at two prices."""
    return 2.0 / (1.0 / price_1 + 1.0 / price_2)
