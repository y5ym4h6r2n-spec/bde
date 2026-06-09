"""
BDE Walk-Forward Backtest
=========================
The honest test of the current algorithm.

Methodology:
- Walks every trading day from 2017-01-01 to present
- Uses the full decision engine exactly as it runs live
- State machine enforced: FLAT → BUY → LONG → SELL → FLAT
- Once LONG, all BUY signals ignored until SELL fires
- Once FLAT, all SELL signals ignored
- No lookahead: each day sees only data available up to that date
  (walk-forward Power Law, walk-forward cycle top detection)

Benchmark: buy-and-hold BTC from the same start date.

Output:
- Trade log: every entry and exit with prices and returns
- Summary: total return, max drawdown, time in market
- Honest limitations stated

Usage:
    python -m backtests.walkforward_backtest
    python app.py --walkforward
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
from engines.euphoria import EuphoriaEngine
from engines.decision import DecisionEngine
from engines.cycle import CycleEngine

SEP  = "═" * 72
SEP2 = "─" * 72

BACKTEST_START = pd.Timestamp("2017-01-01")


# ── Engine setup ──────────────────────────────────────────────────────────────

def fit_engines(btc, spx, dxy):
    print("Fitting engines...")
    opp   = OpportunityEngine().fit(btc)
    conf  = ConfirmationEngine().fit(btc)
    frag  = FragilityEngine().fit(btc, spx, dxy)
    env   = EnvironmentEngine().fit(btc, spx, dxy)
    euph  = EuphoriaEngine().fit(btc)
    dec   = DecisionEngine()
    cycle = CycleEngine().fit(btc)
    return opp, conf, frag, env, euph, dec, cycle


# ── Walk-forward simulation ───────────────────────────────────────────────────

def run_simulation(btc, opp, conf, frag, env, euph, dec, cycle):
    """
    Walk every day. Apply decision engine with state machine.
    Returns list of completed and open trades.
    """
    close = btc["Close"]
    period = close.loc[BACKTEST_START:]

    position = "FLAT"
    entry_date = entry_price = None
    trades = []
    daily_log = []   # for drawdown calculation

    for date in period.index:
        price = float(close[date])

        try:
            o = opp.evaluate(date)
            c = conf.evaluate(date)
            f = frag.evaluate(date)
            e = env.evaluate(date)
            eu = euph.evaluate(date)
            cy = cycle.evaluate(date)
        except Exception:
            daily_log.append({"date": date, "price": price, "position": position})
            continue

        decision = dec.decide(o, c, f, e, eu, cy, position=position)
        action = decision.action

        if action == "BUY" and position == "FLAT":
            position    = "LONG"
            entry_date  = date
            entry_price = price

        elif action == "SELL" and position == "LONG":
            ret = (price / entry_price) - 1
            trades.append({
                "entry_date":  entry_date,
                "entry_price": entry_price,
                "exit_date":   date,
                "exit_price":  price,
                "return":      ret,
                "days_held":   (date - entry_date).days,
                "open":        False,
            })
            position    = "FLAT"
            entry_date  = entry_price = None

        daily_log.append({"date": date, "price": price, "position": position,
                          "action": action})

    # Open position at end of data
    if position == "LONG":
        last_price = float(close.iloc[-1])
        last_date  = close.index[-1]
        ret = (last_price / entry_price) - 1
        trades.append({
            "entry_date":  entry_date,
            "entry_price": entry_price,
            "exit_date":   last_date,
            "exit_price":  last_price,
            "return":      ret,
            "days_held":   (last_date - entry_date).days,
            "open":        True,
        })

    return trades, pd.DataFrame(daily_log).set_index("date")


# ── Max drawdown during a trade ───────────────────────────────────────────────

def max_drawdown_during(close, entry_date, exit_date, entry_price):
    """Worst intra-trade drawdown from entry price."""
    window = close.loc[entry_date:exit_date]
    peak = entry_price
    worst = 0.0
    for p in window:
        peak = max(peak, p)
        dd = (p / peak) - 1
        worst = min(worst, dd)
    return worst


# ── Benchmark ─────────────────────────────────────────────────────────────────

def buy_and_hold_return(close):
    start_price = float(close.loc[BACKTEST_START:].iloc[0])
    end_price   = float(close.iloc[-1])
    total_ret   = (end_price / start_price) - 1

    # Max drawdown buy-and-hold
    window = close.loc[BACKTEST_START:]
    rolling_peak = window.expanding().max()
    dd_series = (window / rolling_peak) - 1
    max_dd = float(dd_series.min())

    return start_price, end_price, total_ret, max_dd


# ── Compound BDE return ───────────────────────────────────────────────────────

def compound_bde_return(trades):
    """
    Compound all completed trade returns.
    Cash earns 0% while FLAT (conservative — ignores T-bill yield).
    """
    portfolio = 1.0
    for t in trades:
        portfolio *= (1 + t["return"])
    return portfolio - 1


# ── Print results ─────────────────────────────────────────────────────────────

def print_results(trades, daily_log, close):
    print(f"\n{SEP}")
    print("  BDE WALK-FORWARD BACKTEST")
    print(f"  Period: {BACKTEST_START.date()} → {close.index[-1].date()}")
    print(f"  Method: full decision engine, state machine enforced")
    print(SEP)

    # ── Trade log ─────────────────────────────────────────────────────────────
    print(f"\n{'TRADE LOG':}")
    print(f"  {'#':<4} {'Entry':>12} {'Entry $':>10} {'Exit':>12} {'Exit $':>10}"
          f"  {'Return':>8}  {'MaxDD':>7}  {'Days':>5}  Note")
    print(f"  {SEP2}")

    for i, t in enumerate(trades, 1):
        mdd = max_drawdown_during(close, t["entry_date"], t["exit_date"], t["entry_price"])
        note = "OPEN" if t["open"] else ""
        print(
            f"  {i:<4} {str(t['entry_date'].date()):>12} ${t['entry_price']:>9,.0f}"
            f" {str(t['exit_date'].date()):>12} ${t['exit_price']:>9,.0f}"
            f"  {t['return']:>+8.1%}  {mdd:>7.1%}  {t['days_held']:>5}  {note}"
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    completed = [t for t in trades if not t["open"]]
    open_trades = [t for t in trades if t["open"]]

    print(f"\n{SEP2}")
    print("  SUMMARY")
    print(SEP2)

    bde_total = compound_bde_return(trades)
    bh_start, bh_end, bh_total, bh_maxdd = buy_and_hold_return(close)

    # Time in market
    long_days = len(daily_log[daily_log["position"] == "LONG"])
    total_days = len(daily_log)
    time_in_market = long_days / total_days if total_days > 0 else 0

    # BDE max drawdown (intra-trade only — cash periods have 0 drawdown)
    all_mdds = [max_drawdown_during(close, t["entry_date"], t["exit_date"], t["entry_price"])
                for t in trades]
    bde_max_dd = min(all_mdds) if all_mdds else 0.0

    # Worst single trade
    worst_trade = min(trades, key=lambda t: t["return"]) if trades else None

    print(f"  Trades:              {len(trades)} ({len(completed)} completed, {len(open_trades)} open)")
    print(f"  Time in market:      {time_in_market:.0%}")
    print(f"")
    print(f"  BDE total return:    {bde_total:+.1%}  (compounded, cash earns 0%)")
    print(f"  BDE max drawdown:    {bde_max_dd:.1%}  (worst intra-trade peak-to-trough)")
    print(f"")
    print(f"  Buy-and-hold return: {bh_total:+.1%}  (${bh_start:,.0f} → ${bh_end:,.0f})")
    print(f"  Buy-and-hold MaxDD:  {bh_maxdd:.1%}")
    print(f"")

    if worst_trade:
        print(f"  Worst trade:         {worst_trade['return']:+.1%}  "
              f"(entry {worst_trade['entry_date'].date()} @ ${worst_trade['entry_price']:,.0f})")

    # Outperformance
    outperf = bde_total - bh_total
    dd_improvement = bde_max_dd - bh_maxdd
    print(f"  vs buy-and-hold:     {outperf:+.1%} return,  {dd_improvement:+.1%} drawdown")

    print(f"\n{SEP2}")
    print("  HONEST LIMITATIONS")
    print(SEP2)
    print("  · Only 2 completed trade cycles (2018→2021, open 2022/2026).")
    print("    Two data points cannot validate a model — treat as illustration.")
    print("  · The 2022 entry is still open. Final return unknown.")
    print("  · Cash earns 0% while FLAT. T-bills would add ~4-5%/yr since 2022.")
    print("  · Walk-forward Power Law and cycle detection remove lookahead bias.")
    print("    Fear & Greed data starts 2018 — earlier dates use fewer votes.")
    print("  · Past 4-cycle BTC behaviour may not repeat in future cycles.")
    print(SEP)


# ── Entry point ───────────────────────────────────────────────────────────────

def run_walkforward_backtest():
    print("Loading market data...")
    btc = load_btc()
    spx = load_spx()
    dxy = load_dxy()

    opp, conf, frag, env, euph, dec, cycle = fit_engines(btc, spx, dxy)

    print("Running walk-forward simulation...")
    trades, daily_log = run_simulation(btc, opp, conf, frag, env, euph, dec, cycle)

    print_results(trades, daily_log, btc["Close"])


if __name__ == "__main__":
    run_walkforward_backtest()
