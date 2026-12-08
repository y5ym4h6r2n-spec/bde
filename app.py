"""
BDE — Bitcoin Decision Engine
==============================
Entry point. Runs all engines and prints today's decision.

Usage:
    python app.py                   # today's decision
    python app.py --date 2022-11-01 # decision on a specific date
    python app.py --backtest        # run historical bear market scan
    python app.py --research        # run confirmation backtest research
    python app.py --cycle           # run full cycle backtest (signal-to-signal + fixed-date)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import pandas as pd

from utils.data_loader import load_btc, load_spx, load_dxy
from engines.opportunity import OpportunityEngine
from engines.confirmation import ConfirmationEngine
from engines.fragility import FragilityEngine
from engines.environment import EnvironmentEngine
from engines.decision import DecisionEngine
from engines.capital_allocation import CapitalAllocationEngine
from engines.euphoria import EuphoriaEngine
from engines.cycle import CycleEngine
from engines.signal_history import load_signal_history


# ── Bear market episodes for historical validation ────────────────────────────
BEAR_MARKETS = {
    "2018 bear": ("2018-01-01", "2019-04-01"),
    "2020 crash": ("2020-02-01", "2020-07-01"),
    "2022 bear": ("2022-01-01", "2023-04-01"),
}


# ── Engine setup ──────────────────────────────────────────────────────────────

def load_and_fit() -> tuple:
    """Download data and fit all engines."""
    print("Loading market data...")
    btc = load_btc()
    spx = load_spx()
    dxy = load_dxy()

    print("Fitting engines...")
    opp_engine   = OpportunityEngine().fit(btc)
    conf_engine  = ConfirmationEngine().fit(btc)
    frag_engine  = FragilityEngine().fit(btc, spx, dxy)
    env_engine   = EnvironmentEngine().fit(btc, spx, dxy)
    euph_engine  = EuphoriaEngine().fit(btc)
    dec_engine   = DecisionEngine()
    alloc_engine = CapitalAllocationEngine()
    cycle_engine = CycleEngine().fit(btc)   # fit() enables walk-forward top/bottom detection

    return (btc, spx, dxy,
            opp_engine, conf_engine, frag_engine, env_engine,
            euph_engine, dec_engine, alloc_engine, cycle_engine)


def evaluate_date(date, opp_e, conf_e, frag_e, env_e, euph_e, dec_e, alloc_e, cycle_e,
                  btc=None, spx=None, dxy=None):
    """Evaluate and print full decision for a specific date.

    Position is derived from signal_history — the walk-forward simulation
    is the single source of truth. No position file is read or written.
    """
    try:
        opp  = opp_e.evaluate(date)
        conf = conf_e.evaluate(date)
        frag = frag_e.evaluate(date)
        env  = env_e.evaluate(date)
        euph = euph_e.evaluate(date)
        cyc  = cycle_e.evaluate(date)
    except KeyError:
        print(f"  No data available for {date.date()}")
        return

    # Derive current position from walk-forward signal history.
    if btc is not None and spx is not None and dxy is not None:
        history  = load_signal_history(btc, spx, dxy)
        position = history["current_position"]["state"]
        entry_dt = history["current_position"].get("entry_date")
    else:
        position = "FLAT"
        entry_dt = None

    decision   = dec_e.decide(opp, conf, frag, env, euph, cyc, position=position,
                              entry_date=entry_dt)
    allocation = alloc_e.allocate(decision)

    print(decision)
    print(allocation)
    print()

    # stale_top_warning always returns None (tops are algorithmic in v3) — removed.


# ── Historical scan ───────────────────────────────────────────────────────────

def run_historical_scan(opp_e, conf_e, frag_e, env_e, euph_e, dec_e, alloc_e, cycle_e, btc):
    print("\n" + "═" * 60)
    print("  HISTORICAL BEAR MARKET SCAN")
    print("  Showing: BUY signals only")
    print("═" * 60)

    for label, (start_str, end_str) in BEAR_MARKETS.items():
        start  = pd.Timestamp(start_str)
        end    = pd.Timestamp(end_str)
        period = btc.loc[start:end]

        print(f"\n── {label.upper()} ({start.date()} → {end.date()}) ──")

        actionable_count = 0
        position = "FLAT"
        for date in period.index:
            try:
                opp  = opp_e.evaluate(date)
                conf = conf_e.evaluate(date)
                frag = frag_e.evaluate(date)
                env  = env_e.evaluate(date)
                euph = euph_e.evaluate(date)
                cyc  = cycle_e.evaluate(date)
            except Exception:
                continue

            decision = dec_e.decide(opp, conf, frag, env, euph, cyc, position=position)
            if decision.action == "BUY":
                position = "LONG"
            elif decision.action == "SELL":
                position = "FLAT"

            if decision.is_actionable:
                alloc = alloc_e.allocate(decision)
                print(
                    f"  {date.date()}  ${opp.close:>9,.0f}  "
                    f"ATH dd: {opp.ath_drawdown_pct:.1%}  "
                    f"Days below 200DMA: {opp.days_below_200dma}  "
                    f"Action: {decision.action:<12}  "
                    f"Deploy: {alloc.recommended_allocation:.0%}"
                )
                actionable_count += 1

        if actionable_count == 0:
            print("  No actionable signals in this period.")
        else:
            print(f"  Total actionable signals: {actionable_count}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Bitcoin Decision Engine")
    parser.add_argument("--date",     type=str,        default=None, help="Evaluate specific date (YYYY-MM-DD)")
    parser.add_argument("--backtest", action="store_true",           help="Run historical bear market scan")
    parser.add_argument("--research", action="store_true",           help="Run confirmation backtest research")
    parser.add_argument("--cycle",    action="store_true",           help="Run full cycle backtest")
    parser.add_argument("--fulltest", action="store_true",           help="Run full backtest suite")
    parser.add_argument("--tops",        action="store_true",        help="Print all algorithmically confirmed tops and bottoms")
    parser.add_argument("--walkforward", action="store_true",        help="Run clean walk-forward backtest")
    args = parser.parse_args()

    if args.research:
        from backtests.confirmation_backtest import run_backtest, run_ath_threshold_research
        run_backtest(reliable_only=True)
        run_ath_threshold_research(reliable_only=True)
        return

    if args.cycle:
        from backtests.cycle_backtest import run_cycle_backtest
        run_cycle_backtest()
        return

    if args.fulltest:
        from backtests.full_backtest import run_full_backtest
        run_full_backtest()
        return

    if args.walkforward:
        from backtests.walkforward_backtest import run_walkforward_backtest
        run_walkforward_backtest()
        return

    if args.tops:
        (btc, spx, dxy,
         opp_e, conf_e, frag_e, env_e,
         euph_e, dec_e, alloc_e, cycle_e) = load_and_fit()
        cycle_e.print_all_tops_and_bottoms()
        return

    (btc, spx, dxy,
     opp_e, conf_e, frag_e, env_e,
     euph_e, dec_e, alloc_e, cycle_e) = load_and_fit()

    if args.backtest:
        run_historical_scan(opp_e, conf_e, frag_e, env_e, euph_e, dec_e, alloc_e, cycle_e, btc)

    # Always print today's full picture
    print("\n" + "═" * 60)
    print("  TODAY'S DECISION")
    print("═" * 60)

    target_date = pd.Timestamp(args.date) if args.date else btc.index[-1]
    # Pass btc/spx/dxy only for live evaluation so signal history is updated.
    # Historical --date queries use FLAT as a safe default (backtest context).
    live = args.date is None
    evaluate_date(target_date, opp_e, conf_e, frag_e, env_e, euph_e, dec_e, alloc_e, cycle_e,
                  btc=btc if live else None,
                  spx=spx if live else None,
                  dxy=dxy if live else None)


if __name__ == "__main__":
    main()
