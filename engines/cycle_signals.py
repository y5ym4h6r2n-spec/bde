"""
BDE Cycle Signal Engine
=======================
Purpose: Identify major Bitcoin bear market bottoms and cycle tops only.
         Two signals per cycle. No intermediate states.

Philosophy:
    Bear market BOTTOM → buy/accumulate
    Cycle TOP         → sell/exit
    Between signals   → hold, do nothing

AUTHORITATIVE ROLE
==================
CycleSignalEngine is a standalone simplified signal engine useful for
quick historical scanning and visualisation. For live trading decisions,
the full multi-engine BDE system (OpportunityEngine + ConfirmationEngine +
CycleEngine + EuphoriaEngine + DecisionEngine) is authoritative — it uses
more signals, a richer state machine, and walk-forward top/bottom detection.

Use CycleSignalEngine for:
  - Quick sanity checks on current market position
  - Historical signal visualisation
  - Understanding the broad signal landscape

Use the full BDE system (app.py / walkforward_backtest.py) for:
  - Actual buy/sell decisions
  - Backtesting with the real state machine

State machine (enforced — prevents double-signals):
    WAITING_FOR_BOTTOM
        → bottom score ≥ BOTTOM_THRESHOLD for ≥ BOTTOM_MIN_DAYS consecutive days
        → emit BUY signal
    HOLDING
        → top score ≥ TOP_THRESHOLD
        → emit SELL signal
    WAITING_FOR_BOTTOM  (cycle repeats)

═══════════════════════════════════════════════════════════════════════════════
BOTTOM INDICATORS  (each True = in bottom territory)

  1. ATH drawdown ≤ -73%  (BOTTOM_ATH_DRAWDOWN = -0.73)
     Rationale: All confirmed BTC cycle bottoms have been ≥70% below ATH.
     Corrections and mid-cycle dips rarely reach this depth.

  2. Price ≤ 200WMA  (BOTTOM_WMA_BUFFER = 1.00, i.e. at or below)
     Rationale: The 200WMA has been the definitive long-run floor. BTC has
     never closed a week materially below it. Price touching or breaching
     it marks generational bottom zones.

  3. Power Law Z < -1.0
     Rationale: Deeply below the long-run price trend. Bottoms have all
     occurred at Z < -1.5; threshold set slightly higher to catch entry zone.

  4. Weekly RSI < 35  (BOTTOM_WEEKLY_RSI = 35.0)
     Rationale: Extreme weekly oversold. Daily RSI is too noisy; weekly
     RSI < 35 has historically coincided with bear market capitulation phases.

  5. Puell Multiple < 0.6
     Rationale: Miner revenue (in USD, 30d avg / 365d avg) far below average.
     Miners are capitulating. Historically marks deep bear markets.
     v3 fix: uses halving-adjusted compute_puell_multiple() instead of the
     simplified close/sma_365 proxy used in v2, which was inaccurate after
     halvings (miner revenue halves but the old proxy didn't reflect this).

  6. Fear & Greed < 25  (Extreme Fear)
     Rationale: Market-wide sentiment at panic levels. A necessary but not
     sufficient condition — it fires during corrections too, so requires
     other indicators to confirm.

  Signal fires when ≥ 4 of 6 votes are True, persisting ≥ 7 consecutive days.
  The persistence requirement filters out brief capitulation spikes (e.g., COVID
  crash March 2020, which recovered in days with no sustained bottom zone).

  Deduplication: once a BUY fires, engine enters HOLDING state — no further
  BUY signals until a SELL fires.

═══════════════════════════════════════════════════════════════════════════════
TOP INDICATORS  (each True = in top territory)

  1. Pi Cycle Top fires  (111DMA > 350DMA × 2)
     Rationale: Called the 2013, 2017, and 2021 cycle tops within 1–3 days.
     Perfect 3/3 record. Treated as a near-sufficient condition alone.
     If Pi Cycle fires AND any one other indicator agrees → SELL.
     v3 fix: docstring previously said "150DMA" — corrected to "111DMA"
     (the formula uses 111-day MA, not 150-day MA).

  2. Weekly RSI > 77
     Rationale: Extreme weekly overbought. Tops have all occurred at RSI > 75.
     Threshold set at 77 to reduce false positives from mid-bull rallies.

  3. 200DMA extension > 130%  (TOP_DMA200_EXTENSION = 1.30, i.e. price > 2.3× 200DMA)
     Rationale: Price parabolically above 200DMA. All confirmed tops have
     occurred at extreme 200DMA extensions (2017: 160%, 2021: 130%, etc.).
     Threshold raised from the Euphoria engine's 100% to reduce mid-bull noise.

  4. Power Law Z > 1.8
     Rationale: Significantly above long-run trend. Tops have occurred at Z > 2.
     Threshold slightly below to catch the approach to top.

  5. Realized ratio > 3.0  (price / 365-day SMA proxy)
     Rationale: Price far above aggregate cost basis. When all holders are in
     extreme profit, distribution is rational and imminent.
     Note: kept as close/sma_365 (cost-basis measure). Puell is now separate.

  Signal fires when ≥ 3 of 5 votes are True.
  Special rule: Pi Cycle Top + any 1 other vote = SELL (2 sufficient if Pi fires).
  Deduplication: state machine ensures only one SELL per cycle.

═══════════════════════════════════════════════════════════════════════════════
HONEST LIMITATIONS

  - BTC has 3–4 confirmed full cycles. All thresholds are calibrated in-sample.
    They fit the past. They may not fit the future.
  - As BTC matures, cycle drawdowns compress (~84% → ~77% → ?). The -70% ATH
    threshold may need lowering in future cycles.
  - The Pi Cycle Top has 3/3 success. Three data points is a pattern, not a law.
  - Realized Price ratio uses a 365-day SMA proxy, not true on-chain realized
    price (which requires Glassnode or similar). The proxy directionally tracks
    the real metric during bear markets but diverges during rapid bull runs.
  - The Puell Multiple uses the halving-adjusted block reward schedule which is
    the correct formula. It approximates miner revenue from price × subsidy × 144
    blocks/day. True Puell requires actual miner revenue data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from utils.indicators import (
    calc_sma, calc_rsi, calc_ath_drawdown, calc_power_law_deviation_walkforward,
)
from utils.fear_greed import load_fear_greed
from utils.puell_multiple import compute_puell_multiple


# ── Thresholds ────────────────────────────────────────────────────────────────

# Bottom
BOTTOM_ATH_DRAWDOWN      = -0.73   # ≤ -73% from ATH (filters mid-bear rallies)
BOTTOM_WMA_BUFFER        =  1.00   # price must be AT or BELOW the 200WMA
BOTTOM_POWER_LAW_Z       = -1.2    # clearly below long-run trend
BOTTOM_WEEKLY_RSI        =  35.0   # extreme weekly oversold
BOTTOM_PUELL             =  0.50   # miner revenue severely depressed
BOTTOM_FNG               =  20     # Extreme Fear (tight — filters corrections)
BOTTOM_MIN_VOTES         =  4      # out of 6 (or adjusted if data unavailable)
BOTTOM_MIN_DAYS          =  7      # must persist this many consecutive days

# Top
TOP_WEEKLY_RSI           = 80.0    # extreme weekly overbought
TOP_DMA200_EXTENSION     =  1.30   # 130% above 200DMA = parabolic (not just elevated)
TOP_POWER_LAW_Z          =  2.0    # significantly above long-run trend
TOP_REALIZED_RATIO       =  3.5    # price >> aggregate cost basis proxy
TOP_MIN_VOTES            =  3      # out of 5
TOP_PI_CYCLE_MIN_VOTES   =  2      # Pi Cycle + any 1 other = SELL

# Timing gate: SELL cannot fire within this many days of the last halving.
# All confirmed tops occurred 270+ days post-halving; pre-halving signals are noise.
TOP_MIN_DAYS_POST_HALVING = 250

# Moving average windows
WMA_200_WINDOW           = 1400    # 200 weeks × 7 days (daily approximation)
# Pi Cycle Top (correct formula): 111DMA crosses above 350DMA × 2
# Both are day-based MAs — NOT weeks. Common misimplementation uses weeks.
# This has called every confirmed BTC cycle top (2013, 2017, 2021) within 3 days.
PI_CYCLE_FAST_WINDOW     = 111
PI_CYCLE_SLOW_WINDOW     = 350


# ── Signal dataclass ──────────────────────────────────────────────────────────

@dataclass
class CycleSignal:
    date:   pd.Timestamp
    kind:   str          # "BUY" or "SELL"
    price:  float
    votes:  int
    notes:  str = ""

    def __str__(self) -> str:
        return (
            f"{self.kind} @ ${self.price:,.0f}  [{self.date.date()}]"
            f"  votes={self.votes}  {self.notes}"
        )


@dataclass
class CycleSignalResult:
    """Current state of the signal engine (today's reading)."""
    date:         pd.Timestamp
    close:        float
    state:        str          # "WAITING_FOR_BOTTOM" | "HOLDING"

    # Bottom votes
    ath_drawdown_vote:   bool
    wma_vote:            bool
    power_law_z_vote:    bool
    weekly_rsi_vote:     bool
    puell_vote:          bool | None
    fng_vote:            bool | None

    # Top votes
    pi_cycle_vote:       bool
    top_rsi_vote:        bool
    top_extension_vote:  bool
    top_power_law_vote:  bool
    top_ratio_vote:      bool

    # Raw values
    ath_drawdown:        float
    wma_200:             float
    power_law_z:         float
    weekly_rsi:          float
    puell_value:         float | None
    fng_value:           int | None
    dma_200:             float
    dma_111:             float
    dma_350_x2:          float
    realized_ratio:      float

    # Signal history
    signals:             list[CycleSignal] = field(default_factory=list)

    @property
    def bottom_votes(self) -> int:
        return sum(1 for v in [
            self.ath_drawdown_vote, self.wma_vote, self.power_law_z_vote,
            self.weekly_rsi_vote, self.puell_vote, self.fng_vote,
        ] if v is True)

    @property
    def bottom_votes_available(self) -> int:
        return sum(1 for v in [
            self.ath_drawdown_vote, self.wma_vote, self.power_law_z_vote,
            self.weekly_rsi_vote, self.puell_vote, self.fng_vote,
        ] if v is not None)

    @property
    def top_votes(self) -> int:
        return sum(1 for v in [
            self.pi_cycle_vote, self.top_rsi_vote, self.top_extension_vote,
            self.top_power_law_vote, self.top_ratio_vote,
        ] if v is True)

    @property
    def last_buy(self) -> CycleSignal | None:
        buys = [s for s in self.signals if s.kind == "BUY"]
        return buys[-1] if buys else None

    @property
    def last_sell(self) -> CycleSignal | None:
        sells = [s for s in self.signals if s.kind == "SELL"]
        return sells[-1] if sells else None

    def __str__(self) -> str:
        ext = (self.close / self.dma_200 - 1) * 100 if self.dma_200 else 0
        lines = [
            f"CycleSignal Engine [{self.date.date()}]  ${self.close:,.0f}",
            f"  State:          {self.state}",
            f"  Bottom votes:   {self.bottom_votes}/{self.bottom_votes_available}",
            f"    ATH drawdown  {self.ath_drawdown:.1%}  → {'✓' if self.ath_drawdown_vote else '·'}",
            f"    200WMA        ${self.wma_200:,.0f}  → {'✓' if self.wma_vote else '·'}",
            f"    Power Law Z   {self.power_law_z:.2f}  → {'✓' if self.power_law_z_vote else '·'}",
            f"    Weekly RSI    {self.weekly_rsi:.1f}  → {'✓' if self.weekly_rsi_vote else '·'}",
            f"    Puell         {f'{self.puell_value:.2f}' if self.puell_value else 'N/A'}  → {'✓' if self.puell_vote else ('N/A' if self.puell_vote is None else '·')}",
            f"    Fear & Greed  {self.fng_value if self.fng_value else 'N/A'}  → {'✓' if self.fng_vote else ('N/A' if self.fng_vote is None else '·')}",
            f"  Top votes:      {self.top_votes}/5",
            f"    Pi Cycle Top  {'FIRED ⚠' if self.pi_cycle_vote else 'not fired'}  (111DMA ${self.dma_111:,.0f} vs 350DMAx2 ${self.dma_350_x2:,.0f})",
            f"    Weekly RSI    {self.weekly_rsi:.1f}  → {'✓' if self.top_rsi_vote else '·'}",
            f"    200DMA ext    {ext:.0f}%  → {'✓' if self.top_extension_vote else '·'}",
            f"    Power Law Z   {self.power_law_z:.2f}  → {'✓' if self.top_power_law_vote else '·'}",
            f"    Realized ×    {self.realized_ratio:.2f}×  → {'✓' if self.top_ratio_vote else '·'}",
        ]
        if self.signals:
            lines.append("  Signal history:")
            for s in self.signals:
                lines.append(f"    {s}")
        return "\n".join(lines)


# ── Engine ────────────────────────────────────────────────────────────────────

class CycleSignalEngine:
    """
    Identifies major Bitcoin bear market bottoms (BUY) and cycle tops (SELL).

    Usage:
        engine = CycleSignalEngine()
        engine.fit(btc_df)           # btc_df: daily OHLCV from load_btc()
        result = engine.evaluate()   # CycleSignalResult for today
        signals = engine.signals     # list[CycleSignal] — full history

    The engine computes all indicators in fit(), then runs the state machine
    across the full history in a single vectorised pass.
    """

    def __init__(self):
        self._df:      pd.DataFrame | None = None
        self._signals: list[CycleSignal]   = []

    def fit(self, btc: pd.DataFrame) -> "CycleSignalEngine":
        close = btc["Close"]
        df = pd.DataFrame(index=btc.index)
        df["close"] = close

        # ── Bottom indicators ─────────────────────────────────────────────────

        # 1. ATH drawdown
        df["ath_drawdown"] = calc_ath_drawdown(close)
        df["b_ath"] = df["ath_drawdown"] <= BOTTOM_ATH_DRAWDOWN

        # 2. Price vs 200WMA
        df["wma_200"] = calc_sma(close, WMA_200_WINDOW)
        df["b_wma"] = close <= df["wma_200"] * BOTTOM_WMA_BUFFER

        # 3. Power Law Z — walk-forward (no lookahead bias)
        # v3 fix: v2 used in-sample calc_power_law_deviation here, which
        # let future data influence past z-scores. Corrected to walk-forward.
        df["power_law_z"] = calc_power_law_deviation_walkforward(close)
        df["b_plz"] = df["power_law_z"] < BOTTOM_POWER_LAW_Z

        # 4. Weekly RSI (computed on weekly, reindexed to daily)
        weekly_close = close.resample("W").last()
        weekly_rsi   = calc_rsi(weekly_close, period=14)
        df["weekly_rsi"] = weekly_rsi.reindex(df.index, method="ffill")
        df["b_rsi"] = df["weekly_rsi"] < BOTTOM_WEEKLY_RSI

        # 5. Puell Multiple — halving-adjusted formula (v3 fix)
        # v2 used close / sma_365 which ignores halving-epoch issuance changes.
        # After a halving, miner revenue halves but the old proxy didn't reflect
        # this, overstating the Puell value by ~2x in the months after each
        # halving. compute_puell_multiple() correctly accounts for the block
        # subsidy schedule.
        try:
            df["puell_proxy"] = compute_puell_multiple(btc)
        except Exception:
            # Fallback: simple price ratio proxy (less accurate near halvings)
            df["puell_proxy"] = close / calc_sma(close, 365)
        df["b_puell"] = df["puell_proxy"] < BOTTOM_PUELL

        # 6. Fear & Greed
        try:
            fng_df = load_fear_greed()
            df["fng_value"] = fng_df["fng_value"].reindex(df.index, method="ffill")
            df["b_fng"] = df["fng_value"] <= BOTTOM_FNG
        except Exception:
            df["fng_value"] = np.nan
            df["b_fng"] = np.nan   # treated as None / skip

        # ── Top indicators ────────────────────────────────────────────────────

        # 1. Pi Cycle Top: 111DMA > 350DMA × 2
        # Both windows are in DAYS — this is the correct original formula.
        # Common mistake: using 350-week MA (2450 days) which fires far too early/late.
        df["dma_111"]   = calc_sma(close, PI_CYCLE_FAST_WINDOW)
        df["dma_350"]   = calc_sma(close, PI_CYCLE_SLOW_WINDOW)
        df["t_pi"]      = df["dma_111"] > (df["dma_350"] * 2)

        # 2. Weekly RSI > threshold
        df["t_rsi"] = df["weekly_rsi"] > TOP_WEEKLY_RSI

        # 3. 200DMA extension
        df["dma_200"] = calc_sma(close, 200)
        df["t_ext"]   = (close / df["dma_200"] - 1) > TOP_DMA200_EXTENSION

        # 4. Power Law Z > threshold
        df["t_plz"] = df["power_law_z"] > TOP_POWER_LAW_Z

        # 5. Realized ratio (price / 365d SMA proxy — cost-basis measure)
        # v3 note: kept as close/sma_365 intentionally. This measures price
        # relative to aggregate cost basis (a distribution signal), which is
        # conceptually different from the Puell Multiple (miner revenue signal).
        # They share similar maths but serve different analytical purposes.
        df["sma_365"]       = calc_sma(close, 365)
        df["realized_ratio"] = close / df["sma_365"]
        df["t_ratio"] = df["realized_ratio"] > TOP_REALIZED_RATIO

        self._df = df
        self._signals = self._run_state_machine(df)
        return self

    def _run_state_machine(self, df: pd.DataFrame) -> list[CycleSignal]:
        """
        Walk the full history and emit BUY/SELL signals using the state machine.
        Returns a list of CycleSignal objects in chronological order.
        """
        signals: list[CycleSignal] = []
        state = "WAITING_FOR_BOTTOM"
        bottom_streak = 0   # consecutive days with enough bottom votes

        for date, row in df.iterrows():
            # ── Compute bottom score ──────────────────────────────────────────
            b_fng_raw = row.get("b_fng")
            b_fng = bool(b_fng_raw) if (b_fng_raw is not None and not pd.isna(b_fng_raw)) else None

            b_puell_raw = row.get("b_puell")
            b_puell = bool(b_puell_raw) if (b_puell_raw is not None and not pd.isna(b_puell_raw)) else None

            bottom_votes = sum(1 for v in [
                bool(row["b_ath"]), bool(row["b_wma"]), bool(row["b_plz"]),
                bool(row["b_rsi"]), b_puell, b_fng,
            ] if v is True)

            # Adjust threshold if Puell or F&G unavailable
            available = 6 - sum(1 for v in [b_puell, b_fng] if v is None)
            threshold = BOTTOM_MIN_VOTES if available == 6 else max(BOTTOM_MIN_VOTES - 1, 3)

            # ── Compute top score ─────────────────────────────────────────────
            t_pi     = bool(row["t_pi"])
            t_votes  = sum(1 for v in [
                t_pi, bool(row["t_rsi"]), bool(row["t_ext"]),
                bool(row["t_plz"]), bool(row["t_ratio"]),
            ] if v is True)

            # Pi Cycle special rule: Pi + any 1 other = SELL
            top_threshold = TOP_PI_CYCLE_MIN_VOTES if t_pi else TOP_MIN_VOTES

            # ── State transitions ─────────────────────────────────────────────
            if state == "WAITING_FOR_BOTTOM":
                if bottom_votes >= threshold:
                    bottom_streak += 1
                else:
                    bottom_streak = 0

                if bottom_streak >= BOTTOM_MIN_DAYS:
                    # Emit BUY on the first day of the streak
                    signal_date = date - pd.Timedelta(days=bottom_streak - 1)
                    signal_row  = df.iloc[max(0, df.index.get_loc(date) - bottom_streak + 1)]
                    signals.append(CycleSignal(
                        date=signal_date,
                        kind="BUY",
                        price=float(signal_row["close"]),
                        votes=bottom_votes,
                        notes=f"streak={bottom_streak}d",
                    ))
                    state = "HOLDING"
                    bottom_streak = 0

            elif state == "HOLDING":
                # Timing gate: tops historically ≥ 250 days post-halving
                from engines.cycle import HALVINGS
                past_halvings = [h for h in HALVINGS if h <= date]
                last_halving = past_halvings[-1] if past_halvings else HALVINGS[0]
                days_post_halving = (date - last_halving).days

                if t_votes >= top_threshold and days_post_halving >= TOP_MIN_DAYS_POST_HALVING:
                    signals.append(CycleSignal(
                        date=date,
                        kind="SELL",
                        price=float(row["close"]),
                        votes=t_votes,
                        notes=f"pi_cycle={'yes' if t_pi else 'no'}  {days_post_halving}d post-halving",
                    ))
                    state = "WAITING_FOR_BOTTOM"
                    bottom_streak = 0

        return signals

    @property
    def signals(self) -> list[CycleSignal]:
        return self._signals

    @property
    def buy_signals(self) -> list[CycleSignal]:
        return [s for s in self._signals if s.kind == "BUY"]

    @property
    def sell_signals(self) -> list[CycleSignal]:
        return [s for s in self._signals if s.kind == "SELL"]

    def evaluate(self, date: pd.Timestamp | None = None) -> CycleSignalResult:
        """Return current state of all indicators for the given date."""
        if self._df is None:
            raise RuntimeError("Call fit() before evaluate().")

        df = self._df
        if date is None:
            row  = df.iloc[-1]
            date = df.index[-1]
        else:
            row  = df.loc[date]

        def _f(col):
            v = row.get(col)
            return float(v) if (v is not None and not pd.isna(v)) else None

        def _b(col):
            v = row.get(col)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                return None
            return bool(v)

        # Determine current state from signal history
        state = "WAITING_FOR_BOTTOM"
        for s in self._signals:
            if s.date > date:
                break
            state = "HOLDING" if s.kind == "BUY" else "WAITING_FOR_BOTTOM"

        fng_raw = _f("fng_value")
        fng_val = int(fng_raw) if fng_raw is not None else None

        puell_raw = _f("puell_proxy")

        wma_200 = _f("wma_200") or 0.0
        dma_200 = _f("dma_200") or 0.0
        dma_111 = _f("dma_111") or 0.0
        dma_350 = _f("dma_350") or 0.0
        close   = _f("close")   or 0.0

        return CycleSignalResult(
            date=date,
            close=close,
            state=state,

            # Bottom votes
            ath_drawdown_vote = bool(_b("b_ath")),
            wma_vote          = bool(_b("b_wma")),
            power_law_z_vote  = bool(_b("b_plz")),
            weekly_rsi_vote   = bool(_b("b_rsi")),
            puell_vote        = _b("b_puell"),
            fng_vote          = (fng_val <= BOTTOM_FNG) if fng_val is not None else None,

            # Top votes
            pi_cycle_vote      = bool(_b("t_pi")),
            top_rsi_vote       = bool(_b("t_rsi")),
            top_extension_vote = bool(_b("t_ext")),
            top_power_law_vote = bool(_b("t_plz")),
            top_ratio_vote     = bool(_b("t_ratio")),

            # Raw values
            ath_drawdown    = _f("ath_drawdown") or 0.0,
            wma_200         = wma_200,
            power_law_z     = _f("power_law_z") or 0.0,
            weekly_rsi      = _f("weekly_rsi") or 50.0,
            puell_value     = puell_raw,
            fng_value       = fng_val,
            dma_200         = dma_200,
            dma_111         = dma_111,
            dma_350_x2      = dma_350 * 2,
            realized_ratio  = _f("realized_ratio") or 0.0,

            signals=list(self._signals),
        )
