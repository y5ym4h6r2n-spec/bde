"""
BDE Research Backtester
=======================
Methodology:
- EVENT-BASED signals only (crosses, not states).
- Baseline comparison: random entry benchmark.
- Pre/post-2017 split: report separately.
- Forward returns at 30, 90, 180 days from signal date.
- Confidence intervals reported (not just means).

Honest accounting:
- If a signal fires within 180 days of a prior signal, it is a
  DEPENDENT signal — the events overlap. Flag these.
- ATH drawdown at signal time is reported to understand context.
- Signals within 6 months of each other should be treated as
  one episode, not independent observations.

Usage:
    python -m backtests.confirmation_backtest
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy import stats

from utils.data_loader import load_btc, RELIABLE_START
from utils.indicators import (
    calc_rsi,
    calc_200dma,
    calc_200wma,
    calc_ath_drawdown,
    detect_cross_above,
    detect_price_cross_above,
)


# ── Configuration ─────────────────────────────────────────────────────────────

FORWARD_WINDOWS = [30, 90, 180]
MIN_EPISODE_GAP_DAYS = 180      # signals within this window = same episode
RANDOM_BASELINE_SAMPLES = 1000  # number of random entry dates for baseline


# ── Signal definitions ────────────────────────────────────────────────────────

def build_signals(btc: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all event-based signals. Returns DataFrame with boolean columns.
    """
    close = btc["Close"]
    df = pd.DataFrame(index=btc.index)
    df["close"] = close
    df["reliable"] = btc.get("reliable", pd.Series(True, index=btc.index))

    rsi = calc_rsi(close, 14)
    dma = calc_200dma(close)
    wma = calc_200wma(close)

    df["rsi"] = rsi
    df["ath_drawdown"] = calc_ath_drawdown(close)

    # Event-based signals
    df["sig_rsi_cross_30"] = detect_cross_above(rsi, 30.0)
    df["sig_rsi_cross_50"] = detect_cross_above(rsi, 50.0)
    df["sig_rsi_cross_below_30"] = (rsi.shift(1) >= 30) & (rsi < 30)
    df["sig_200dma_recapture"] = detect_price_cross_above(close, dma)
    df["sig_200wma_recapture"] = detect_price_cross_above(close, wma)

    # Composite: RSI > 30 AND price above 200DMA (simultaneous recovery)
    df["sig_composite_recovery"] = df["sig_rsi_cross_30"] & (close > dma)

    return df


# ── Forward return calculation ────────────────────────────────────────────────

def compute_forward_returns(
    close: pd.Series,
    signal_dates: pd.DatetimeIndex,
    windows: list[int],
) -> pd.DataFrame:
    """
    For each signal date, compute forward returns at each window.
    Returns DataFrame indexed by signal_date with columns like 'fwd_30d'.
    """
    records = []
    for date in signal_dates:
        row = {"date": date, "entry_price": close.loc[date]}
        for w in windows:
            future_date = date + pd.Timedelta(days=w)
            # Find the nearest available date
            future_idx = close.index.searchsorted(future_date)
            if future_idx < len(close):
                future_price = close.iloc[future_idx]
                row[f"fwd_{w}d"] = (future_price / close.loc[date]) - 1
            else:
                row[f"fwd_{w}d"] = np.nan
        records.append(row)
    return pd.DataFrame(records).set_index("date")


# ── Episode deduplication ─────────────────────────────────────────────────────

def deduplicate_episodes(
    signal_dates: pd.DatetimeIndex,
    gap_days: int = MIN_EPISODE_GAP_DAYS,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """
    Separate signal dates into independent episodes and dependent ones.
    The first signal in a cluster is independent; subsequent ones within
    gap_days are dependent (same market episode).

    Returns: (independent_dates, dependent_dates)
    """
    if len(signal_dates) == 0:
        return pd.DatetimeIndex([]), pd.DatetimeIndex([])

    sorted_dates = signal_dates.sort_values()
    independent = [sorted_dates[0]]
    dependent = []

    for d in sorted_dates[1:]:
        if (d - independent[-1]).days >= gap_days:
            independent.append(d)
        else:
            dependent.append(d)

    return pd.DatetimeIndex(independent), pd.DatetimeIndex(dependent)


# ── Baseline ──────────────────────────────────────────────────────────────────

def compute_random_baseline(
    close: pd.Series,
    n_samples: int,
    windows: list[int],
    start: pd.Timestamp = RELIABLE_START,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Random entry benchmark: sample n_samples random dates from [start, end-180d],
    compute forward returns. This is the null hypothesis — what returns
    would you get by entering randomly?
    """
    rng = np.random.default_rng(seed)
    eligible = close.loc[start:].index
    # Exclude last 180 days (no forward return available)
    eligible = eligible[eligible <= eligible[-1] - pd.Timedelta(days=max(windows))]
    if len(eligible) == 0:
        return pd.DataFrame()

    sampled = pd.DatetimeIndex(rng.choice(eligible, size=min(n_samples, len(eligible)), replace=False))
    return compute_forward_returns(close, sampled, windows)


# ── Reporting ─────────────────────────────────────────────────────────────────

def summarise(
    returns_df: pd.DataFrame,
    label: str,
    windows: list[int],
    close: pd.Series,
    signal_dates: pd.DatetimeIndex,
) -> None:
    print(f"\n{'═'*60}")
    print(f"  {label}")
    print(f"  Total signals: {len(signal_dates)}")

    indep, dep = deduplicate_episodes(signal_dates)
    print(f"  Independent episodes: {len(indep)}")
    print(f"  Dependent (same episode, {MIN_EPISODE_GAP_DAYS}d gap): {len(dep)}")

    if len(indep) < 5:
        print("  ⚠ WARNING: fewer than 5 independent episodes.")
        print("    Statistics are not reliable. Treat as illustrative.")

    # Context: ATH drawdown at signal time
    if len(signal_dates) > 0:
        from utils.indicators import calc_ath_drawdown
        dd = calc_ath_drawdown(close)
        dd_at_signal = dd.reindex(signal_dates, method="nearest")
        print(f"  ATH drawdown at signal: median {dd_at_signal.median():.1%}, "
              f"min {dd_at_signal.min():.1%}, max {dd_at_signal.max():.1%}")

    print(f"\n  {'Window':<10} {'Mean':>8} {'Median':>8} {'Std':>8} {'Win%':>8} {'N':>5} {'95% CI'}")
    print(f"  {'─'*60}")

    for w in windows:
        col = f"fwd_{w}d"
        # Use only independent signals for statistics
        indep_returns = returns_df.loc[returns_df.index.isin(indep), col].dropna()

        if len(indep_returns) < 3:
            print(f"  {w}d{'':<7} {'insufficient data':>40}")
            continue

        mean = indep_returns.mean()
        median = indep_returns.median()
        std = indep_returns.std()
        win_rate = (indep_returns > 0).mean()
        n = len(indep_returns)

        # 95% confidence interval on mean
        se = std / np.sqrt(n)
        ci_lo, ci_hi = stats.t.interval(0.95, df=n-1, loc=mean, scale=se)

        print(f"  {w}d{'':<7} {mean:>7.1%} {median:>7.1%} {std:>7.1%} {win_rate:>7.1%} {n:>5}  "
              f"[{ci_lo:.1%}, {ci_hi:.1%}]")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_backtest(reliable_only: bool = True):
    print("Loading BTC data...")
    btc = load_btc()
    close = btc["Close"]

    if reliable_only:
        btc_bt = btc[btc["reliable"]].copy()
        close_bt = btc_bt["Close"]
        print(f"Using reliable data only: {btc_bt.index[0].date()} – {btc_bt.index[-1].date()}")
        print(f"Pre-2017 data excluded (unreliable Yahoo Finance quality)")
    else:
        btc_bt = btc.copy()
        close_bt = close
        print(f"Using all data: {btc_bt.index[0].date()} – {btc_bt.index[-1].date()}")
        print("⚠ WARNING: Pre-2017 data included. Results may be unreliable.")

    signals_df = build_signals(btc_bt)

    # ── Random baseline ───────────────────────────────────────────────────────
    print("\nComputing random entry baseline...")
    baseline_df = compute_random_baseline(close_bt, RANDOM_BASELINE_SAMPLES, FORWARD_WINDOWS)
    if not baseline_df.empty:
        summarise(
            baseline_df,
            f"RANDOM ENTRY BASELINE (n={RANDOM_BASELINE_SAMPLES})",
            FORWARD_WINDOWS,
            close_bt,
            baseline_df.index,
        )

    # ── Individual signals ────────────────────────────────────────────────────
    signal_cols = [c for c in signals_df.columns if c.startswith("sig_")]

    for sig_col in signal_cols:
        sig_dates = signals_df.index[signals_df[sig_col]]
        if len(sig_dates) == 0:
            continue

        fwd = compute_forward_returns(close_bt, sig_dates, FORWARD_WINDOWS)
        label = sig_col.replace("sig_", "").replace("_", " ").upper()
        summarise(fwd, label, FORWARD_WINDOWS, close_bt, sig_dates)

    # ── Episode-level detail for composite ───────────────────────────────────
    composite_dates = signals_df.index[signals_df["sig_composite_recovery"]]
    if len(composite_dates) > 0:
        indep, _ = deduplicate_episodes(composite_dates)
        print(f"\n{'═'*60}")
        print("  COMPOSITE RECOVERY — INDEPENDENT EPISODES DETAIL")
        print(f"{'═'*60}")
        for d in indep:
            price = close_bt.loc[d]
            dd = calc_ath_drawdown(close_bt).loc[d]
            rsi_val = signals_df.loc[d, "rsi"]
            print(f"  {d.date()}  ${price:>10,.0f}  ATH drawdown: {dd:.1%}  RSI: {rsi_val:.1f}")


def run_ath_threshold_research(reliable_only: bool = True):
    """
    Research question: is -50% or -40% the better ATH drawdown threshold?
    Tests multiple thresholds and compares forward returns.
    Uses independent episodes only.
    """
    print("\n" + "═" * 60)
    print("  ATH DRAWDOWN THRESHOLD RESEARCH")
    print("  Question: which threshold best predicts forward returns?")
    print("═" * 60)

    btc = load_btc()
    if reliable_only:
        btc = btc[btc["reliable"]].copy()

    close = btc["Close"]
    ath_dd = calc_ath_drawdown(close)
    thresholds = [-0.30, -0.35, -0.40, -0.45, -0.50, -0.55, -0.60]

    print(f"\n  {'Threshold':<12} {'Episodes':>9} {'30d mean':>9} {'90d mean':>9} {'180d mean':>9} {'180d win%':>10}")
    print(f"  {'─'*62}")

    for thr in thresholds:
        # Event: first day crossing below threshold (state change)
        is_below = ath_dd < thr
        cross_below = (~is_below.shift(1).fillna(False)) & is_below
        sig_dates = close.index[cross_below]

        if len(sig_dates) == 0:
            print(f"  {thr:.0%}{'':<8} {'0':>9}")
            continue

        indep, dep = deduplicate_episodes(sig_dates)

        if len(indep) < 3:
            print(f"  {thr:.0%}{'':<8} {len(indep):>9}  (insufficient)")
            continue

        fwd = compute_forward_returns(close, indep, FORWARD_WINDOWS)

        m30  = fwd["fwd_30d"].mean()
        m90  = fwd["fwd_90d"].mean()
        m180 = fwd["fwd_180d"].mean()
        w180 = (fwd["fwd_180d"] > 0).mean()

        print(f"  {thr:.0%}{'':<8} {len(indep):>9} {m30:>9.1%} {m90:>9.1%} {m180:>9.1%} {w180:>10.1%}")

    print(f"\n  Note: use the threshold with highest 180d win% and mean,")
    print(f"  not the one that happens to fire today. Simplicity principle applies.")


if __name__ == "__main__":
    run_backtest(reliable_only=True)
    run_ath_threshold_research(reliable_only=True)
