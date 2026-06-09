"""
BDE Fragility Engine
====================
Purpose: Prevent large mistakes.
Question: "Even if the opportunity looks attractive, is the thesis fragile?"

This is the most important engine for false-positive suppression.
It implements the Asymmetric Error Philosophy directly:
if conditions are hostile, suppress the signal regardless of how
attractive the Opportunity Engine says BTC is.

Design: 3 independent fragility checks.
If 2 or more are hostile → FRAGILE → suppress signal.

Checks:
1. Recent BTC crash velocity
   Is BTC down more than 20% in the last 30 days?
   Rationale: A violent recent decline suggests the move is not yet exhausted.
   Entering during a waterfall decline is a classic false-positive trap.

2. Dollar strength trend
   Is the DXY in a 50-day uptrend (close above its 50DMA)?
   Rationale: Rising USD is historically hostile to risk assets including BTC.
   It doesn't prevent recovery but raises the bar.

3. Equity market stress
   Is SPX down more than 15% from its 90-day high?
   Rationale: Broad market drawdowns increase correlation with BTC.
   During systemic risk-off events, crypto correlations spike to 1.

Limitations:
- DXY and SPX data from Yahoo Finance. Quality is good post-2010.
- These are macro filters, not entry triggers. They suppress, not initiate.
- The 2/3 threshold is conservative by design (Asymmetric Error Philosophy).
  It means we need two bad macro conditions to suppress — one alone won't do it.

Future improvements:
- Add credit spread (HYG vs IEF ratio) as a fourth check.
- Add funding rates (when on-chain/exchange data is integrated).
"""

from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from utils.indicators import calc_sma, calc_drawdown_from_peak


# ── Thresholds ────────────────────────────────────────────────────────────────

BTC_CRASH_WINDOW = 30           # days
BTC_CRASH_THRESHOLD = -0.20     # -20% in 30 days = deep bear condition

# DXY removed from Fragility — it was duplicated identically in EnvironmentEngine.
# Double-counting DXY gave it disproportionate weight in the decision pipeline.
# DXY now lives only in EnvironmentEngine.

SPX_DRAWDOWN_WINDOW = 90        # days
SPX_DRAWDOWN_THRESHOLD = -0.15  # -15% from 90-day high = systemic stress

# 200DMA slope: falling trend confirms we're in a bear market.
DMA_SLOPE_WINDOW = 30

# Fragility is now INFORMATIONAL ONLY — not a hard suppressor.
# Hostile conditions at bear market bottoms (crash velocity, falling DMA)
# are expected and actually SUPPORT buy signals rather than blocking them.
# The Decision Engine no longer gates on fragility state.
FRAGILE_THRESHOLD = 2  # kept for display: 2/3 hostile = FRAGILE label


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class FragilityResult:
    date: pd.Timestamp

    # Individual check results (True = hostile / deep bear condition)
    btc_crash_hostile:   bool   # BTC down >20% in 30d — crash underway
    spx_hostile:         bool   # SPX down >15% from 90d high — systemic stress
    dma_slope_hostile:   bool   # 200DMA falling — long-run trend still down

    # Raw values
    btc_30d_return:      float
    spx_drawdown_90d:    float
    dma_200_now:         float
    dma_200_30d_ago:     float

    # Note: DXY removed — was duplicated in EnvironmentEngine (double-counting).

    @property
    def hostile_count(self) -> int:
        return sum([self.btc_crash_hostile, self.spx_hostile, self.dma_slope_hostile])

    @property
    def fragile(self) -> bool:
        return self.hostile_count >= FRAGILE_THRESHOLD

    @property
    def state(self) -> str:
        if self.hostile_count == 0: return "STABLE"
        elif self.fragile:          return "FRAGILE"
        else:                       return "CAUTIOUS"

    def __str__(self) -> str:
        slope_pct = ((self.dma_200_now / self.dma_200_30d_ago) - 1) if self.dma_200_30d_ago else 0
        return "\n".join([
            f"Fragility Engine [{self.date.date()}]  (informational only)",
            f"  State:               {self.state} ({self.hostile_count}/3 hostile)",
            f"  BTC 30d return:      {self.btc_30d_return:.1%} → {'HOSTILE' if self.btc_crash_hostile else 'ok'}",
            f"  SPX 90d drawdown:    {self.spx_drawdown_90d:.1%} → {'HOSTILE' if self.spx_hostile else 'ok'}",
            f"  200DMA slope (30d):  {slope_pct:+.2%} → {'HOSTILE (falling)' if self.dma_slope_hostile else 'ok'}",
        ])


# ── Engine ────────────────────────────────────────────────────────────────────

class FragilityEngine:
    """
    Usage:
        engine = FragilityEngine()
        engine.fit(btc_df, spx_df, dxy_df)
        result = engine.evaluate()
    """

    def __init__(self):
        self._df: pd.DataFrame | None = None

    def fit(
        self,
        btc: pd.DataFrame,
        spx: pd.DataFrame,
        dxy: pd.DataFrame = None,   # kept in signature for backwards compat; ignored
    ) -> "FragilityEngine":
        idx = btc.index
        spx_close = spx["Close"].reindex(idx, method="ffill")
        btc_close = btc["Close"]

        df = pd.DataFrame(index=idx)
        df["btc_close"] = btc_close

        # Check 1: BTC crash velocity
        btc_30d_ago = btc_close.shift(BTC_CRASH_WINDOW)
        df["btc_30d_return"] = (btc_close / btc_30d_ago) - 1
        df["btc_crash_hostile"] = df["btc_30d_return"] < BTC_CRASH_THRESHOLD

        # Check 2: SPX drawdown (systemic stress)
        df["spx_drawdown_90d"] = calc_drawdown_from_peak(spx_close, SPX_DRAWDOWN_WINDOW)
        df["spx_hostile"] = df["spx_drawdown_90d"] < SPX_DRAWDOWN_THRESHOLD

        # Check 3: 200DMA slope — long-run trend still falling
        dma_200 = calc_sma(btc_close, 200)
        df["dma_200_now"]     = dma_200
        df["dma_200_30d_ago"] = dma_200.shift(DMA_SLOPE_WINDOW)
        df["dma_slope_hostile"] = dma_200 < df["dma_200_30d_ago"]

        self._df = df
        return self

    def evaluate(self, date: pd.Timestamp | None = None) -> FragilityResult:
        if self._df is None:
            raise RuntimeError("Call fit() before evaluate().")

        df = self._df
        if date is None:
            row = df.iloc[-1]
            date = df.index[-1]
        else:
            row = df.loc[date]

        def _f(col): return float(row[col]) if not pd.isna(row[col]) else 0.0
        return FragilityResult(
            date=date,
            btc_crash_hostile  = bool(row["btc_crash_hostile"]),
            spx_hostile        = bool(row["spx_hostile"]),
            dma_slope_hostile  = bool(row["dma_slope_hostile"]),
            btc_30d_return     = _f("btc_30d_return"),
            spx_drawdown_90d   = _f("spx_drawdown_90d"),
            dma_200_now        = _f("dma_200_now"),
            dma_200_30d_ago    = _f("dma_200_30d_ago"),
        )

    def evaluate_range(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        df = self._df.loc[start:end]
        records = []
        for date in df.index:
            r = self.evaluate(date)
            records.append({
                "date": date,
                "state": r.state,
                "fragile": r.fragile,
                "hostile_count": r.hostile_count,
                "btc_crash_hostile": r.btc_crash_hostile,
                "spx_hostile": r.spx_hostile,
                "dma_slope_hostile": r.dma_slope_hostile,
                "btc_30d_return": r.btc_30d_return,
                "spx_drawdown_90d": r.spx_drawdown_90d,
            })
        return pd.DataFrame(records).set_index("date")
