"""
BDE Signal History
==================
Single source of truth for all historical BUY/SELL signals.

Derives everything from the walk-forward simulation — no hardcoding,
no manual state files. The cache is fully reproducible from price data.

Cache file: signal_history.json in project root.

Staleness logic:
  - Missing cache  → full rebuild (walk-forward from BACKTEST_START, ~30-60s)
  - Stale cache    → incremental update (fit engines + walk only new days, ~5-10s)
  - Fresh cache    → return immediately

This is the ONLY place position state lives. dashboard.py and app.py
both call load_signal_history() — no hardcoded lists, no position_state.json.
"""

from __future__ import annotations
import json
import math
import os
import numpy as np
import pandas as pd

import warnings
from config import BACKTEST_START, SIGNAL_HISTORY_CACHE_FILE, ENGINE_VERSION
from engines.staging import entry_size, load_live_floor, floor_on, add_reasons, blended_cost

_CACHE_FILE = os.path.join(os.path.dirname(__file__), "..", SIGNAL_HISTORY_CACHE_FILE)


# ── Engine fitting ────────────────────────────────────────────────────────────

def _fit_engines(btc, spx, dxy):
    from engines.opportunity import OpportunityEngine
    from engines.confirmation import ConfirmationEngine
    from engines.fragility import FragilityEngine
    from engines.environment import EnvironmentEngine
    from engines.euphoria import EuphoriaEngine
    from engines.decision import DecisionEngine
    from engines.cycle import CycleEngine

    opp   = OpportunityEngine().fit(btc)
    conf  = ConfirmationEngine().fit(btc)
    frag  = FragilityEngine().fit(btc, spx, dxy)
    env   = EnvironmentEngine().fit(btc, spx, dxy)
    euph  = EuphoriaEngine().fit(btc)
    dec   = DecisionEngine()
    cycle = CycleEngine().fit(btc)
    return opp, conf, frag, env, euph, dec, cycle


# ── Core simulation ───────────────────────────────────────────────────────────

def _run_days(
    btc, opp, conf, frag, env, euph, dec, cycle,
    start_date: pd.Timestamp,
    initial_position: str,
    initial_entry_date,
    initial_entry_price,
    initial_size=None,
    initial_add_date=None,
    initial_add_price=None,
) -> tuple[list[dict], dict]:
    """
    Walk every day from start_date onward applying the decision engine.
    Returns (new_signals, final_position_dict).
    """
    close = btc["Close"]
    period = close.loc[start_date:]

    position           = initial_position
    entry_date         = pd.Timestamp(initial_entry_date) if initial_entry_date else None
    entry_price        = float(initial_entry_price) if initial_entry_price else None
    # v6.2 staged entry: share of the allocation deployed (0.5 after a STRONG BUY)
    size               = float(initial_size) if (position == "LONG" and initial_size) else (1.0 if position == "LONG" else 0.0)
    add_date           = initial_add_date
    add_price          = float(initial_add_price) if initial_add_price else None
    floor              = load_live_floor()
    alert_active       = False   # True while inside an emergency alert episode
    alert_episode_top  = None    # confirmed top date that triggered the current alert episode
    new_signals: list[dict] = []

    for date in period.index:
        price = float(close[date])
        try:
            o  = opp.evaluate(date)
            c  = conf.evaluate(date)
            f  = frag.evaluate(date)
            e  = env.evaluate(date)
            eu = euph.evaluate(date)
            cy = cycle.evaluate(date)
        except Exception as exc:
            # v6.1: never skip a day silently — a skipped day can hide a signal.
            warnings.warn(f"[BDE] {date.date()} skipped in signal replay: {exc!r}")
            continue

        decision = dec.decide(o, c, f, e, eu, cy, position=position,
                              entry_date=entry_date)

        # Reset alert_active if we move into a new halving cycle (new top confirmed).
        # This ensures distinct future bear episodes each get their own alert marker.
        current_top = cy.last_top_date
        if alert_active and current_top != alert_episode_top:
            alert_active = False

        if decision.action == "BUY_ALERT" and position == "FLAT":
            # Emergency alert — informational only, position stays FLAT.
            # Only record the FIRST day of each bear episode to avoid
            # cluttering the chart with consecutive identical markers.
            if not alert_active:
                alert_active      = True
                alert_episode_top = current_top
                new_signals.append({
                    "type":    "BUY_ALERT",
                    "subtype": "EMERGENCY",
                    "date":    str(date.date()),
                    "price":   round(price, 2),
                })

        elif decision.action == "BUY" and position == "FLAT":
            alert_active      = False
            alert_episode_top = None
            position          = "LONG"
            entry_date        = date
            entry_price       = price
            size              = entry_size(o.opportunity_level)
            add_date, add_price = None, None
            new_signals.append({
                "type":    "BUY",
                "subtype": "STANDARD",
                "date":    str(date.date()),
                "price":   round(price, 2),
                "size":    size,
                "opportunity": o.opportunity_level,
            })

        elif decision.action == "SELL" and position == "LONG":
            alert_active      = False
            alert_episode_top = None
            new_signals.append({
                "type":  "SELL",
                "date":  str(date.date()),
                "price": round(price, 2),
            })
            position    = "FLAT"
            entry_date  = None
            entry_price = None
            size, add_date, add_price = 0.0, None, None

        elif (position == "LONG" and size < 1.0 and entry_date is not None
              and date > entry_date):
            # v6.2: deploy the second half of a staged (STRONG) entry.
            reasons = add_reasons(o, c, price, floor_on(floor, date))
            if reasons:
                size, add_date, add_price = 1.0, str(date.date()), price
                new_signals.append({
                    "type":    "ADD",
                    "date":    str(date.date()),
                    "price":   round(price, 2),
                    "size":    0.5,
                    "reasons": reasons,
                })

    final_position = {
        "state":       position,
        "entry_date":  str(entry_date.date()) if entry_date else None,
        "entry_price": round(float(entry_price), 2) if entry_price else None,
        "size":        size if position == "LONG" else 0.0,
        "add_date":    add_date if position == "LONG" else None,
        "add_price":   round(float(add_price), 2) if (position == "LONG" and add_price) else None,
    }
    return new_signals, final_position


# ── Trade reconstruction ──────────────────────────────────────────────────────

def _trade_return(exit_price: float, buy_price: float, size: float, add_price) -> float:
    """Return on the FULL allocation. A half-size entry keeps the other half in
    cash until an ADD; after an ADD, half was bought at each price."""
    if add_price:
        return 0.5 * (exit_price / buy_price) + 0.5 * (exit_price / add_price) - 1
    return size * (exit_price / buy_price - 1)


def _build_trades(signals: list[dict], current_position: dict,
                  btc_last_price: float, btc_last_date: pd.Timestamp) -> list[dict]:
    """Reconstruct trade list from a flat signal list (v6.2: with staged entries)."""
    trades = []
    pending_buy = None
    pending_add = None

    for sig in signals:
        if sig["type"] == "BUY":
            pending_buy, pending_add = sig, None
        elif sig["type"] == "ADD" and pending_buy:
            pending_add = sig
        elif sig["type"] == "SELL" and pending_buy:
            ep, xp = pending_buy["price"], sig["price"]
            size = 1.0 if pending_add else float(pending_buy.get("size", 1.0))
            ap = pending_add["price"] if pending_add else None
            ed, xd = pd.Timestamp(pending_buy["date"]), pd.Timestamp(sig["date"])
            trades.append({
                "entry_date":  pending_buy["date"],
                "entry_price": ep,
                "add_date":    pending_add["date"] if pending_add else None,
                "add_price":   ap,
                "avg_cost":    round(blended_cost(ep, ap), 2) if ap else ep,
                "size":        size,
                "exit_date":   sig["date"],
                "exit_price":  xp,
                "return":      round(_trade_return(xp, ep, size, ap), 6),
                "days_held":   (xd - ed).days,
                "open":        False,
            })
            pending_buy, pending_add = None, None

    # Open position at end of data
    if current_position["state"] == "LONG" and current_position.get("entry_price"):
        ep = current_position["entry_price"]
        ap = current_position.get("add_price")
        size = float(current_position.get("size") or 1.0)
        ed = pd.Timestamp(current_position["entry_date"])
        trades.append({
            "entry_date":  current_position["entry_date"],
            "entry_price": ep,
            "add_date":    current_position.get("add_date"),
            "add_price":   ap,
            "avg_cost":    round(blended_cost(ep, ap), 2) if ap else ep,
            "size":        size,
            "exit_date":   str(btc_last_date.date()),
            "exit_price":  round(btc_last_price, 2),
            "return":      round(_trade_return(btc_last_price, ep, size, ap), 6),
            "days_held":   (btc_last_date - ed).days,
            "open":        True,
        })

    return trades


# ── Performance statistics ────────────────────────────────────────────────────

def _compute_stats(trades: list[dict], btc_close: pd.Series) -> dict:
    """
    Compute risk-adjusted performance statistics from the trade list.

    Returns a dict with:
        total_return        — compound return across all completed trades (e.g. 12.5 = 1250%)
        cagr                — annualised compound growth rate (strategy)
        bh_return           — buy-and-hold return over same period (first trade entry to last price)
        bh_cagr             — annualised buy-and-hold CAGR
        sharpe              — annualised Sharpe ratio (daily returns during LONG periods, rf=0)
        max_drawdown        — maximum peak-to-trough drawdown during LONG periods
        win_rate            — fraction of completed trades that were profitable
        avg_win             — average return of winning trades
        avg_loss            — average return of losing trades
        completed_trades    — number of completed (closed) trades
        avg_days_held       — average holding period in days
    """
    completed = [t for t in trades if not t["open"]]

    if not completed:
        return {}

    # ── Compound return and CAGR ──────────────────────────────────────────────
    compound = 1.0
    for t in completed:
        compound *= (1 + t["return"])
    # Include open trade unrealised return
    open_trades = [t for t in trades if t["open"]]
    if open_trades:
        compound *= (1 + open_trades[0]["return"])

    first_entry = pd.Timestamp(completed[0]["entry_date"])
    last_exit   = pd.Timestamp(trades[-1]["exit_date"])  # last trade (open or closed)
    total_days  = (last_exit - first_entry).days
    years       = total_days / 365.25
    cagr = compound ** (1.0 / years) - 1 if years > 0 else 0.0

    # ── Buy-and-hold comparison ───────────────────────────────────────────────
    try:
        bh_start_price = float(btc_close.loc[first_entry])
    except KeyError:
        bh_start_price = float(btc_close.iloc[0])
    bh_end_price = float(btc_close.iloc[-1])
    bh_return    = (bh_end_price / bh_start_price) - 1
    bh_cagr      = (1 + bh_return) ** (1.0 / years) - 1 if years > 0 else 0.0

    # ── Daily returns during LONG periods → Sharpe + max drawdown ─────────────
    # Reconstruct day-by-day equity curve during LONG periods.
    long_daily_returns: list[float] = []
    peak = 1.0
    trough = 1.0
    max_dd = 0.0
    equity = 1.0

    for t in trades:
        ed = pd.Timestamp(t["entry_date"])
        xd = pd.Timestamp(t["exit_date"])
        period_close = btc_close.loc[ed:xd]
        if len(period_close) < 2:
            continue
        daily_ret = period_close.pct_change().dropna()
        # v6.2: a staged entry has only part of the allocation invested until
        # its ADD; weight the daily returns by the share invested (approximate:
        # it ignores how the invested share drifts with price between days).
        size = float(t.get("size") or 1.0)
        if size < 1.0 or t.get("add_date"):
            add_d = pd.Timestamp(t["add_date"]) if t.get("add_date") else None
            w = pd.Series([1.0 if (add_d is not None and d > add_d) else (0.5 if add_d is not None else size)
                           for d in daily_ret.index], index=daily_ret.index)
            daily_ret = daily_ret * w
        long_daily_returns.extend(daily_ret.tolist())
        # Track drawdown
        for r in daily_ret:
            equity *= (1 + r)
            if equity > peak:
                peak = equity
            dd = (equity - peak) / peak
            if dd < max_dd:
                max_dd = dd

    sharpe = 0.0
    if long_daily_returns:
        arr = np.array(long_daily_returns)
        mean_r = arr.mean()
        std_r  = arr.std(ddof=1)
        if std_r > 0:
            sharpe = (mean_r / std_r) * math.sqrt(252)

    # ── Win rate and averages ─────────────────────────────────────────────────
    wins   = [t["return"] for t in completed if t["return"] > 0]
    losses = [t["return"] for t in completed if t["return"] <= 0]
    win_rate  = len(wins) / len(completed) if completed else 0.0
    avg_win   = sum(wins) / len(wins) if wins else 0.0
    avg_loss  = sum(losses) / len(losses) if losses else 0.0
    avg_days  = sum(t["days_held"] for t in completed) / len(completed) if completed else 0.0

    return {
        "total_return":      round(compound - 1, 4),
        "cagr":              round(cagr, 4),
        "bh_return":         round(bh_return, 4),
        "bh_cagr":           round(bh_cagr, 4),
        "sharpe":            round(sharpe, 3),
        "max_drawdown":      round(max_dd, 4),
        "win_rate":          round(win_rate, 4),
        "avg_win":           round(avg_win, 4),
        "avg_loss":          round(avg_loss, 4),
        "completed_trades":  len(completed),
        "avg_days_held":     round(avg_days, 1),
    }


# ── Build / update ────────────────────────────────────────────────────────────

def _full_rebuild(btc, spx, dxy) -> dict:
    """Full walk-forward from BACKTEST_START. Used on first run or deleted cache."""
    opp, conf, frag, env, euph, dec, cycle = _fit_engines(btc, spx, dxy)
    signals, current_position = _run_days(
        btc, opp, conf, frag, env, euph, dec, cycle,
        start_date=BACKTEST_START,
        initial_position="FLAT",
        initial_entry_date=None,
        initial_entry_price=None,
    )
    trades = _build_trades(
        signals, current_position,
        float(btc["Close"].iloc[-1]), btc.index[-1],
    )
    stats = _compute_stats(trades, btc["Close"])
    return {
        "engine_version":   ENGINE_VERSION,
        "generated_at":     str(pd.Timestamp.today().date()),
        "data_through":     str(btc.index[-1].date()),
        "signals":          signals,
        "current_position": current_position,
        "trades":           trades,
        "stats":            stats,
    }


def _incremental_update(cache: dict, btc, spx, dxy) -> dict:
    """
    Evaluate only days after cache's data_through.
    Engines are refit on full data (needed for accurate indicators),
    but the simulation loop only covers new days — making this fast.
    """
    cached_through = pd.Timestamp(cache["data_through"])
    new_start = cached_through + pd.Timedelta(days=1)

    if new_start > btc.index[-1]:
        return cache  # already up to date

    opp, conf, frag, env, euph, dec, cycle = _fit_engines(btc, spx, dxy)

    pos = cache["current_position"]
    new_signals, current_position = _run_days(
        btc, opp, conf, frag, env, euph, dec, cycle,
        start_date=new_start,
        initial_position=pos["state"],
        initial_entry_date=pos.get("entry_date"),
        initial_entry_price=pos.get("entry_price"),
        initial_size=pos.get("size"),
        initial_add_date=pos.get("add_date"),
        initial_add_price=pos.get("add_price"),
    )

    all_signals = cache["signals"] + new_signals
    trades = _build_trades(
        all_signals, current_position,
        float(btc["Close"].iloc[-1]), btc.index[-1],
    )
    stats = _compute_stats(trades, btc["Close"])
    return {
        "engine_version":   ENGINE_VERSION,
        "generated_at":     str(pd.Timestamp.today().date()),
        "data_through":     str(btc.index[-1].date()),
        "signals":          all_signals,
        "current_position": current_position,
        "trades":           trades,
        "stats":            stats,
    }


# ── Cache I/O ─────────────────────────────────────────────────────────────────

def _is_stale(cache: dict, btc) -> bool:
    try:
        return btc.index[-1] > pd.Timestamp(cache["data_through"])
    except Exception:
        return True


def _load_cache() -> dict | None:
    try:
        with open(_CACHE_FILE) as f:
            data = json.load(f)
        # Validate required keys — treat incomplete/corrupt cache as missing
        if not all(k in data for k in ("data_through", "signals", "current_position", "trades")):
            return None
        # v6.1: a cache built by different engine logic is rebuilt from scratch.
        if data.get("engine_version") != ENGINE_VERSION:
            return None
        return data
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _save_cache(cache: dict) -> None:
    with open(_CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


# ── Public API ────────────────────────────────────────────────────────────────

def load_signal_history(btc, spx, dxy) -> dict:
    """
    Load signal history. Rebuilds from walk-forward if missing or stale.

    Returns dict with keys:
        generated_at      str date
        data_through      str date
        signals           list of {"type": "BUY"|"SELL", "date": str, "price": float}
        current_position  {"state": "FLAT"|"LONG", "entry_date": str|None, "entry_price": float|None}
        trades            list of trade dicts (entry/exit date+price, return, days_held, open bool)
        stats             dict with CAGR, Sharpe, max_drawdown, win_rate, bh_cagr, etc.
    """
    cache = _load_cache()

    if cache is None:
        cache = _full_rebuild(btc, spx, dxy)
        _save_cache(cache)
    elif _is_stale(cache, btc):
        cache = _incremental_update(cache, btc, spx, dxy)
        _save_cache(cache)

    return cache


def invalidate_cache() -> None:
    """Force a full rebuild on next call to load_signal_history."""
    try:
        os.remove(_CACHE_FILE)
    except FileNotFoundError:
        pass
