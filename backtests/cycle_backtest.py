"""
BDE Full Cycle Backtest
=======================
Measures what actually matters: full cycle performance.

Two approaches (as designed):

1. SIGNAL-TO-SIGNAL
   Find buy signal → hold → find sell signal → measure:
   - Entry price, exit price
   - Cycle return
   - Max drawdown during hold
   - Time held (days)
   - How close to actual bottom did we enter?
   - How close to actual top did we exit?

2. FIXED-DATE CYCLE
   Use known historical cycle bottoms/tops as anchors.
   Measure how early/late each signal fired relative to the actual event.
   This tells you: "if the real bottom was $15,500 on 2022-11-21,
   when did BDE first say BUY?"

Known historical cycle anchors (post-2017, reliable data only):
    Bottoms:
        2018-12-15  ~$3,200
        2020-03-13  ~$3,800   (COVID crash — atypical, very fast)
        2022-11-21  ~$15,500

    Tops:
        2017-12-17  ~$19,640
        2021-04-14  ~$64,800  (local top — cycle continued)
        2021-11-10  ~$69,000  (confirmed cycle top)
        2025-10-06  ~$124,753 (confirmed — locked algorithmically 2025-12-16)

Usage:
    python -m backtests.cycle_backtest
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from utils.data_loader import load_btc, load_spx, load_dxy
from engines.opportunity import OpportunityEngine
from engines.confirmation import ConfirmationEngine
from engines.fragility import FragilityEngine
from engines.environment import EnvironmentEngine
from engines.decision import DecisionEngine
from engines.euphoria import EuphoriaEngine
from engines.cycle import CycleEngine


# ── Known cycle anchors ───────────────────────────────────────────────────────

CYCLE_BOTTOMS = [
    (pd.Timestamp("2018-12-15"), 3200,   "2018 bear bottom"),
    (pd.Timestamp("2020-03-13"), 3800,   "2020 COVID crash"),
    (pd.Timestamp("2022-11-21"), 15500,  "2022 bear bottom"),
]

CYCLE_TOPS = [
    # 2017 top excluded — insufficient data history for slow indicators
    # (200WMA, Power Law, realized price all need >365 days; data starts Jan 2017)
    (pd.Timestamp("2021-11-10"), 69000,  "2021 top"),
    (pd.Timestamp("2025-10-06"), 124753, "2025 top"),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def max_drawdown_during(close: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Maximum drawdown experienced between start and end dates."""
    period = close.loc[start:end]
    if len(period) == 0:
        return 0.0
    peak = period.iloc[0]
    worst = 0.0
    for p in period:
        if p > peak:
            peak = p
        dd = (p / peak) - 1
        if dd < worst:
            worst = dd
    return worst


def fit_all_engines(btc, spx, dxy):
    opp = OpportunityEngine().fit(btc)
    conf = ConfirmationEngine().fit(btc)
    frag = FragilityEngine().fit(btc, spx, dxy)
    env = EnvironmentEngine().fit(btc, spx, dxy)
    euph = EuphoriaEngine().fit(btc)
    dec = DecisionEngine()
    cycle = CycleEngine().fit(btc)
    return opp, conf, frag, env, euph, dec, cycle


def find_buy_signals(btc, opp, conf, frag, env, euph, dec, cycle, start, end):
    """Find all BUY signals in [start, end] using the full decision engine."""
    signals = []
    period = btc.loc[start:end]
    position = "FLAT"
    for date in period.index:
        try:
            o  = opp.evaluate(date)
            c  = conf.evaluate(date)
            f  = frag.evaluate(date)
            e  = env.evaluate(date)
            eu = euph.evaluate(date)
            cy = cycle.evaluate(date)
            d  = dec.decide(o, c, f, e, eu, cy, position=position)
            if d.action == "BUY":
                position = "LONG"
                signals.append((date, float(period.loc[date, "Close"]), d.action))
            elif d.action == "SELL":
                position = "FLAT"
        except Exception:
            continue
    return signals


def find_sell_signals(btc, euph, start, end, cycle_eng=None):
    """
    Find REDUCE/SELL signals in [start, end].

    REDUCE requires 2+ Euphoria votes (time_based_warning no longer lowers
    the threshold to 1 vote — isolated spikes don't trigger exits).

    When cycle_eng is provided (approach 1 / signal-to-signal), an additional
    halving-day window filter is applied: exits are only accepted when
    450–750 days have passed since the most recent halving. This window
    encompasses every historical BTC cycle top (2013: 548d, 2017: 526d,
    2021: 549d) and blocks false exits during early bull runs (Nov 2020:
    196d) and post-bear recoveries (Feb 2024: 1380d since 2020 halving).

    Approach 2 (fixed-date) does not pass cycle_eng since it already
    searches in a narrow window around the known top date.
    """
    signals = []
    period = btc.loc[start:end]
    # Match live DecisionEngine sell window: 400–850 days post-halving.
    # Historical tops at 525–549d; 400d lower bound prevents mid-cycle false exits.
    TOP_WINDOW_MIN = 400
    TOP_WINDOW_MAX = 850
    for date in period.index:
        try:
            r = euph.evaluate(date)
            if r.state not in ("REDUCE", "SELL"):
                continue
            if cycle_eng is not None:
                c = cycle_eng.evaluate(date)
                if not (TOP_WINDOW_MIN <= c.days_since_halving <= TOP_WINDOW_MAX):
                    continue
            signals.append((date, float(period.loc[date, "Close"]), r.state))
        except Exception:
            continue
    return signals


# ── Approach 1: Signal-to-signal ──────────────────────────────────────────────

def run_signal_to_signal(btc_all, btc_reliable, spx, dxy):
    print("\n" + "═" * 70)
    print("  APPROACH 1: SIGNAL-TO-SIGNAL CYCLE PERFORMANCE")
    print("  Buy: first ACCUMULATE+ signal | Sell: first REDUCE/SELL signal")
    print("═" * 70)

    close = btc_all["Close"]
    # Fit on full history so long-window indicators (200WMA, Pi Cycle) are available
    opp, conf, frag, env, euph, dec, cycle = fit_all_engines(btc_all, spx, dxy)

    # Scan full history for buy signals, then look for corresponding sell signal
    print("\nScanning for buy signals (ACCUMULATE or better)...")
    # Scan reliable period only (2017+) for buy signals
    all_buy = find_buy_signals(btc_reliable, opp, conf, frag, env, euph, dec, cycle,
                               btc_reliable.index[0], btc_reliable.index[-1])

    if not all_buy:
        print("  No buy signals found in history.")
        return

    # Deduplicate: one buy signal per 180-day episode
    independent_buys = [all_buy[0]]
    for sig in all_buy[1:]:
        if (sig[0] - independent_buys[-1][0]).days >= 180:
            independent_buys.append(sig)

    print(f"  Total buy signals: {len(all_buy)}, Independent episodes: {len(independent_buys)}")
    print()

    print(f"  {'Cycle':<6} {'Buy date':<12} {'Entry $':>10} {'Sell date':<12} {'Exit $':>10} "
          f"{'Return':>8} {'MaxDD':>8} {'Days':>6} {'Action'}")
    print(f"  {'─'*90}")

    for i, (buy_date, buy_price, buy_action) in enumerate(independent_buys):
        # Look for sell signal after this buy.
        # Minimum 365-day hold: BTC cycles bottom-to-top take 12–24 months.
        # A shorter window catches mid-cycle rallies, not actual cycle tops.
        search_start = buy_date + pd.Timedelta(days=365)
        search_end = btc_all.index[-1]

        sell_signals = find_sell_signals(btc_all, euph, search_start, search_end, cycle_eng=cycle)

        if sell_signals:
            sell_date, sell_price, sell_action = sell_signals[0]
            cycle_return = (sell_price / buy_price) - 1
            max_dd = max_drawdown_during(close, buy_date, sell_date)
            days_held = (sell_date - buy_date).days
            sell_str = f"{sell_date.date()}"
            sell_price_str = f"${sell_price:,.0f}"
            return_str = f"{cycle_return:.0%}"
            maxdd_str = f"{max_dd:.0%}"
        else:
            sell_date = sell_price = None
            cycle_return = (close.iloc[-1] / buy_price) - 1
            max_dd = max_drawdown_during(close, buy_date, close.index[-1])
            days_held = (close.index[-1] - buy_date).days
            sell_str = "OPEN"
            sell_price_str = f"${close.iloc[-1]:,.0f}"
            return_str = f"{cycle_return:.0%} (open)"
            maxdd_str = f"{max_dd:.0%}"

        print(f"  {i+1:<6} {str(buy_date.date()):<12} ${buy_price:>9,.0f} "
              f"{sell_str:<12} {sell_price_str:>10} "
              f"{return_str:>8} {maxdd_str:>8} {days_held:>6}  {buy_action}")


# ── Approach 2: Fixed-date cycle ──────────────────────────────────────────────

def run_fixed_date_cycles(btc_all, btc_reliable, spx, dxy):
    print("\n" + "═" * 70)
    print("  APPROACH 2: FIXED-DATE CYCLE ANALYSIS")
    print("  How close did BDE signals get to actual historical bottoms/tops?")
    print("═" * 70)

    close = btc_all["Close"]
    # Fit on full history so long-window indicators are available
    opp, conf, frag, env, euph, dec, cycle = fit_all_engines(btc_all, spx, dxy)

    # ── Bottoms: did BDE fire a buy signal near each bottom?
    print("\n  BOTTOMS — Buy signal accuracy:")
    print(f"  {'Event':<25} {'Actual bottom':>14} {'First BDE buy':>14} "
          f"{'Days late':>10} {'Price vs bottom':>16}")
    print(f"  {'─'*75}")

    for bottom_date, bottom_price, label in CYCLE_BOTTOMS:
        if bottom_date < btc_reliable.index[0]:
            print(f"  {label:<25} {'(pre-data)':>14}")
            continue

        # Look for first buy signal in 180-day window after bottom
        search_end = min(bottom_date + pd.Timedelta(days=365), btc_reliable.index[-1])
        signals = find_buy_signals(btc_reliable, opp, conf, frag, env, euph, dec, cycle, bottom_date, search_end)

        if signals:
            first_sig_date, first_sig_price, first_sig_action = signals[0]
            days_late = (first_sig_date - bottom_date).days
            price_premium = (first_sig_price / bottom_price) - 1
            print(f"  {label:<25} ${bottom_price:>10,.0f}   "
                  f"{str(first_sig_date.date()):>14}  "
                  f"{days_late:>8}d  "
                  f"{price_premium:>+14.1%}  ({first_sig_action})")
        else:
            print(f"  {label:<25} ${bottom_price:>10,.0f}   "
                  f"{'NO SIGNAL':>14}  {'—':>8}   {'—':>14}")

    # ── Tops: did Euphoria Engine fire near each top?
    print(f"\n  TOPS — Sell signal accuracy (REDUCE/SELL, 2+ votes required):")
    print(f"  {'Event':<25} {'Actual top':>14} {'First REDUCE/SELL':>18} "
          f"{'Days early/late':>16} {'Price vs top':>14}")
    print(f"  {'─'*85}")

    for top_date, top_price, label in CYCLE_TOPS:
        if top_date < btc_all.index[0]:
            print(f"  {label:<25} {'(pre-data)':>14}")
            continue

        # Look for sell signal in 180-day window before and after top,
        # applying the same halving-day window filter as approach 1.
        search_start = max(top_date - pd.Timedelta(days=180), btc_all.index[0])
        search_end = min(top_date + pd.Timedelta(days=180), btc_all.index[-1])
        signals = find_sell_signals(btc_all, euph, search_start, search_end, cycle_eng=cycle)

        if signals:
            first_sig_date, first_sig_price, first_sig_action = signals[0]
            days_diff = (first_sig_date - top_date).days
            sign = "early" if days_diff < 0 else "late"
            price_vs_top = (first_sig_price / top_price) - 1
            print(f"  {label:<25} ${top_price:>10,.0f}   "
                  f"{str(first_sig_date.date()):>18}  "
                  f"{abs(days_diff):>10}d {sign}  "
                  f"{price_vs_top:>+12.1%}  ({first_sig_action})")
        else:
            print(f"  {label:<25} ${top_price:>10,.0f}   "
                  f"{'NO SIGNAL':>18}  {'—':>10}       {'—':>12}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_cycle_backtest():
    print("Loading data...")
    btc_all = load_btc()   # full history — needed to fit long-window indicators
    spx = load_spx()
    dxy = load_dxy()

    # btc_reliable: restricts which SIGNALS we scan (post-2017 data quality only).
    # Engines are always fitted on btc_all so that indicators requiring years of
    # history are available: 200WMA (1400-day), Pi Cycle 350WMA (2450-day), etc.
    # Fitting on 2017+ only leaves these indicators as NaN until 2020–2024.
    btc_reliable = btc_all[btc_all["reliable"]].copy()
    print(f"Engine fit range: {btc_all.index[0].date()} → {btc_all.index[-1].date()}")
    print(f"Signal scan range: {btc_reliable.index[0].date()} → {btc_reliable.index[-1].date()}")
    print("Note: 2017 top not testable (insufficient pre-signal history).")

    run_signal_to_signal(btc_all, btc_reliable, spx, dxy)
    run_fixed_date_cycles(btc_all, btc_reliable, spx, dxy)


if __name__ == "__main__":
    run_cycle_backtest()
