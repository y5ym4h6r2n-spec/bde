"""
BDE Confirmation Engine
=======================
Purpose: Determine whether recovery is actually underway.
Question: "Has the market recovered enough to justify action?"

Design philosophy:
- Most signals are EVENT-BASED (crosses), not state-based (is RSI < 30 today).
- State-based signals generate clusters of identical signals in the same event.
- Event-based signals give one signal per episode, enabling honest backtesting.
- Timeframe coherence check: daily and weekly views must agree.

NOTE on state-based signals (v3 documentation fix):
  above_sth_proxy, above_200dma, and above_200wma are STATE-based — they are
  True as long as price remains above those levels. This is intentional for
  those specific signals (a regime shift, not a crossing event), but it
  contradicts the stated "event-based" design principle. The cross-based
  equivalents (dma_recapture_event, wma_recapture_event) are also computed
  internally but not exposed as separate votes. Callers should be aware that
  CONFIRMED state can persist for weeks or months once price recaptures these
  moving averages.

Signals (each True = confirms recovery):
1. RSI cross above 30     — panic subsiding (persists 60 days)
2. RSI recovery zone      — RSI 30-55 after being below 30 within 90 days
3. RSI cross above 50     — momentum restored (persists 60 days)
4. Above STH proxy        — price above 90-day SMA (state-based)
5. Above 200DMA           — trend recovered daily (state-based)
6. Above 200WMA           — trend recovered long-run (state-based)
7. Higher Low             — structure improving

Higher High is computed but excluded from the signal count — it fires too
broadly in bear rallies.

RSI signal hierarchy (3 levels, not 2):
    RSI cross >30       = panic over, earliest signal
    RSI recovery zone   = emerged from oversold, holding above 30
    RSI cross >50       = momentum restored, strongest RSI signal

Signal hierarchy:
    RSI > 30  →  weakest (early warning)
    RSI > 50  →  moderate (momentum shift)
    200DMA    →  moderate (trend shift)
    HH + HL   →  strong (structure confirmed)
    200WMA    →  strongest (long-run regime shift)

The engine does NOT fire CONFIRMED unless:
  1. A minimum number of signals agree (default 3/7).
  2. Timeframe coherence passes.
  3. At least ONE non-RSI (price/structure) signal is active.
     This prevents CONFIRMED from firing on a pure RSI recovery without
     any price structure evidence. (v3 fix: in v2, three RSI signals could
     satisfy the 3/7 threshold alone, allowing confirmation without
     above_200dma, above_sth_proxy, or higher_low.)

Timeframe coherence (v3 update):
    Coherence fails when daily RSI ≥ 45 but weekly RSI < 45.
    Original check used daily RSI > 50 as the trigger, missing the 45-50
    zone where cross-persistence signals can be active (rsi_cross_50 persists
    60 days after the crossing event, so daily RSI can be 47 while the signal
    still counts). Lowering to ≥ 45 closes this blind spot.
"""

from __future__ import annotations
import pandas as pd
from dataclasses import dataclass, field
from utils.indicators import (
    calc_200dma,
    calc_200wma,
    calc_rsi,
    calc_sth_realized_price_proxy,
    calc_higher_high,
    calc_higher_low,
    detect_cross_above,
    detect_price_cross_above,
)


# ── Configuration ─────────────────────────────────────────────────────────────

# Minimum number of confirmation signals required to issue a CONFIRMED state.
MIN_SIGNALS_FOR_CONFIRMATION = 3

# Timeframe coherence: weekly RSI must be at least this level when daily RSI ≥ 45.
# v3 change: threshold trigger lowered from >50 to ≥45 to close the blind spot
# where rsi_cross_50 persistence keeps the signal active at RSI 45-50.
WEEKLY_RSI_COHERENCE_MIN = 45.0

# Higher High / Higher Low lookback window in days.
HH_HL_LOOKBACK = 60


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class ConfirmationResult:
    date: pd.Timestamp
    close: float

    # Individual signal states
    rsi_cross_30: bool      # RSI crossed above 30 within persistence window
    rsi_recovery_zone: bool # RSI 30-55 after being oversold within 90 days
    rsi_cross_50: bool      # RSI crossed above 50 within persistence window
    above_sth_proxy: bool   # Price recaptured 90-day SMA (STH cost basis) [state-based]
    above_200dma: bool      # Price recaptured 200DMA (sustained) [state-based]
    above_200wma: bool      # Price recaptured 200WMA (sustained) [state-based]
    higher_high: bool       # Recent HH detected (context only — not counted)
    higher_low: bool        # Recent HL detected
    sth_proxy: float        # raw 90-day SMA value

    # Timeframe coherence
    weekly_rsi: float
    coherent: bool          # Weekly and daily RSI agree

    # Raw values
    rsi_daily: float
    dma_200: float
    wma_200: float

    # Configuration used
    min_signals: int = MIN_SIGNALS_FOR_CONFIRMATION

    @property
    def signals_active(self) -> list[str]:
        # Higher High excluded from count — fires too broadly in bear rallies.
        # Still computed and displayed for context.
        mapping = {
            "rsi_cross_30":      self.rsi_cross_30,
            "rsi_recovery_zone": self.rsi_recovery_zone,
            "rsi_cross_50":      self.rsi_cross_50,
            "above_sth_proxy":   self.above_sth_proxy,
            "above_200dma":      self.above_200dma,
            "above_200wma":      self.above_200wma,
            "higher_low":        self.higher_low,
        }
        return [k for k, v in mapping.items() if v]

    @property
    def signal_count(self) -> int:
        return len(self.signals_active)

    @property
    def has_price_structure_signal(self) -> bool:
        """
        True if at least one non-RSI (price/structure) signal is active.

        Required for CONFIRMED state — prevents RSI-only confirmation.
        In v2, three RSI signals (rsi_cross_30 + rsi_recovery_zone +
        rsi_cross_50) could fire simultaneously during a single RSI recovery,
        satisfying the 3/7 threshold without any evidence of price structure
        recovery. This gate closes that path.

        Non-RSI signals: above_sth_proxy, above_200dma, above_200wma, higher_low.
        """
        return any([self.above_sth_proxy, self.above_200dma,
                    self.above_200wma, self.higher_low])

    @property
    def confirmed(self) -> bool:
        """
        True only if:
        1. Minimum signal count is met.
        2. Timeframe coherence check passes.
        3. At least one non-RSI price/structure signal is active.
        """
        return (self.signal_count >= self.min_signals
                and self.coherent
                and self.has_price_structure_signal)

    @property
    def state(self) -> str:
        if self.confirmed:
            return "CONFIRMED"
        elif self.signal_count >= 2:
            return "DEVELOPING"
        elif self.signal_count >= 1:
            return "EARLY"
        else:
            return "NO_SIGNAL"

    def __str__(self) -> str:
        price_struct = "✓" if self.has_price_structure_signal else "✗ (RSI-only — max DEVELOPING)"
        lines = [
            f"Confirmation Engine [{self.date.date()}]",
            f"  State:            {self.state} ({self.signal_count}/{self.min_signals} required)",
            f"  Coherent:         {'✓' if self.coherent else '✗'} (weekly RSI: {self.weekly_rsi:.1f})",
            f"  Price structure:  {price_struct}",
            f"  RSI(14) daily:    {self.rsi_daily:.1f}",
            f"  RSI cross >30:    {'✓' if self.rsi_cross_30 else '·'}  (60d window)",
            f"  RSI recovery zone:{'✓' if self.rsi_recovery_zone else '·'}  (30-55 after oversold)",
            f"  RSI cross >50:    {'✓' if self.rsi_cross_50 else '·'}  (60d window)",
            f"  Above STH proxy:  {'✓' if self.above_sth_proxy else '·'}  (90d SMA: ${self.sth_proxy:,.0f})",
            f"  Above 200DMA:     {'✓' if self.above_200dma else '·'}  (DMA: ${self.dma_200:,.0f})",
            f"  Above 200WMA:     {'✓' if self.above_200wma else '·'}  (WMA: ${self.wma_200:,.0f})",
            f"  Higher High:      {'✓' if self.higher_high else '·'}  (context only)",
            f"  Higher Low:       {'✓' if self.higher_low else '·'}",
        ]
        return "\n".join(lines)


# ── Engine ────────────────────────────────────────────────────────────────────

class ConfirmationEngine:
    """
    Usage:
        engine = ConfirmationEngine()
        engine.fit(btc_df)
        result = engine.evaluate()
        result = engine.evaluate(date=pd.Timestamp("2023-01-15"))
    """

    # Cross signals persist for this many days after the crossing event.
    CROSS_PERSISTENCE_DAYS = 60

    # RSI recovery zone lookback: how far back to look for a prior oversold episode.
    RSI_RECOVERY_LOOKBACK = 90

    def __init__(self, min_signals: int = MIN_SIGNALS_FOR_CONFIRMATION):
        self.min_signals = min_signals
        self._df: pd.DataFrame | None = None

    def fit(self, btc: pd.DataFrame) -> "ConfirmationEngine":
        """Precompute all confirmation indicators."""
        close = btc["Close"]
        df = pd.DataFrame(index=btc.index)
        df["close"] = close

        # ── Moving averages
        df["sth_proxy"] = calc_sth_realized_price_proxy(close, window=90)
        df["dma_200"] = calc_200dma(close)
        df["wma_200"] = calc_200wma(close)

        # ── RSI (daily)
        df["rsi"] = calc_rsi(close, period=14)

        # ── Weekly RSI: resample to weekly close, compute RSI, reindex back
        weekly_close = close.resample("W").last()
        weekly_rsi = calc_rsi(weekly_close, period=14)
        df["weekly_rsi"] = weekly_rsi.reindex(df.index, method="ffill")

        # ── Cross events (True on exact crossing day)
        df["rsi_cross_30_event"] = detect_cross_above(df["rsi"], 30.0)
        df["rsi_cross_50_event"] = detect_cross_above(df["rsi"], 50.0)
        df["dma_recapture_event"] = detect_price_cross_above(close, df["dma_200"])
        df["wma_recapture_event"] = detect_price_cross_above(close, df["wma_200"])

        # ── Persist cross signals for CROSS_PERSISTENCE_DAYS (60 days)
        p = self.CROSS_PERSISTENCE_DAYS
        df["rsi_cross_30"] = df["rsi_cross_30_event"].rolling(p, min_periods=1).max().astype(bool)
        df["rsi_cross_50"] = df["rsi_cross_50_event"].rolling(p, min_periods=1).max().astype(bool)

        # ── RSI recovery zone
        lb = self.RSI_RECOVERY_LOOKBACK
        was_oversold = (df["rsi"] < 30).rolling(lb, min_periods=1).max().astype(bool)
        in_recovery_range = (df["rsi"] >= 30) & (df["rsi"] <= 55)
        df["rsi_recovery_zone"] = was_oversold & in_recovery_range

        # Sustained price-above-MA states (state-based — see docstring note)
        df["above_sth_proxy"] = close > df["sth_proxy"]
        df["above_200dma"] = close > df["dma_200"]
        df["above_200wma"] = close > df["wma_200"]

        # ── Market structure
        df["higher_high"] = calc_higher_high(close, lookback=HH_HL_LOOKBACK)
        df["higher_low"] = calc_higher_low(close, lookback=HH_HL_LOOKBACK)

        self._df = df
        return self

    def evaluate(self, date: pd.Timestamp | None = None) -> ConfirmationResult:
        if self._df is None:
            raise RuntimeError("Call fit() before evaluate().")

        df = self._df
        if date is None:
            row = df.iloc[-1]
            date = df.index[-1]
        else:
            row = df.loc[date]

        close = float(row["close"])
        rsi = float(row["rsi"])
        w_rsi = float(row["weekly_rsi"]) if not pd.isna(row["weekly_rsi"]) else 0.0
        sth = float(row["sth_proxy"]) if not pd.isna(row["sth_proxy"]) else float("nan")
        dma = float(row["dma_200"]) if not pd.isna(row["dma_200"]) else float("nan")
        wma = float(row["wma_200"]) if not pd.isna(row["wma_200"]) else float("nan")

        # Coherence check v3: fails when daily RSI >= 45 but weekly RSI < 45.
        # v2 used rsi > 50 as the trigger, missing the 45-50 zone where the
        # rsi_cross_50 persistence window (60 days) keeps signals active even
        # after daily RSI has fallen back below 50.
        coherent = not (rsi >= 45 and w_rsi < WEEKLY_RSI_COHERENCE_MIN)

        return ConfirmationResult(
            date=date,
            close=close,
            rsi_cross_30=bool(row["rsi_cross_30"]),
            rsi_recovery_zone=bool(row["rsi_recovery_zone"]),
            rsi_cross_50=bool(row["rsi_cross_50"]),
            above_sth_proxy=bool(row["above_sth_proxy"]) if not pd.isna(sth) else False,
            above_200dma=bool(row["above_200dma"]) if not pd.isna(dma) else False,
            above_200wma=bool(row["above_200wma"]) if not pd.isna(wma) else False,
            higher_high=bool(row["higher_high"]),
            higher_low=bool(row["higher_low"]),
            weekly_rsi=w_rsi,
            coherent=coherent,
            rsi_daily=rsi,
            sth_proxy=sth if not pd.isna(sth) else 0.0,
            dma_200=dma if not pd.isna(dma) else 0.0,
            wma_200=wma if not pd.isna(wma) else 0.0,
            min_signals=self.min_signals,
        )

    def evaluate_range(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        df = self._df.loc[start:end]
        records = []
        for date in df.index:
            r = self.evaluate(date)
            records.append({
                "date": date,
                "state": r.state,
                "confirmed": r.confirmed,
                "signal_count": r.signal_count,
                "coherent": r.coherent,
                "has_price_structure": r.has_price_structure_signal,
                "rsi_daily": r.rsi_daily,
                "weekly_rsi": r.weekly_rsi,
                "rsi_cross_30": r.rsi_cross_30,
                "rsi_recovery_zone": r.rsi_recovery_zone,
                "rsi_cross_50": r.rsi_cross_50,
                "above_sth_proxy": r.above_sth_proxy,
                "above_200dma": r.above_200dma,
                "above_200wma": r.above_200wma,
                "higher_high": r.higher_high,
                "higher_low": r.higher_low,
                "close": r.close,
            })
        return pd.DataFrame(records).set_index("date")
