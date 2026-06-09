"""
BDE Environment Engine
======================
Purpose: Determine the macro regime BTC is operating in.
Question: "What environment are we in?"

Regime affects how aggressively we act on signals:
- In Liquidity Expansion: trust confirmed signals more
- In Risk-Off / Panic: require higher bar before acting

Regime States (ordered from best to worst for BTC):
    LIQUIDITY_EXPANSION  — risk-on, broad market trending up, USD weak
    STABLE_EXPANSION     — risk-on but not euphoric, normal conditions
    RISK_OFF             — equity market weakening, USD strengthening
    PANIC_DISLOCATION    — severe market stress, extreme correlations

Inputs:
1. SPX trend (50DMA vs 200DMA — "golden cross" / "death cross")
2. DXY trend (50DMA direction)
3. BTC realized volatility (30-day)
4. BTC dominance proxy (not available from Yahoo Finance — skipped for now)

This is intentionally simple. A more complete version would use:
- Credit spreads (HYG/LQD vs IEF)
- Fed funds futures
- VIX level
- M2 money supply growth

Those require additional data sources. We build the minimal viable
version first and extend when data is integrated.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from utils.indicators import calc_sma


# ── Thresholds ────────────────────────────────────────────────────────────────

# BTC 30-day realized volatility annualized.
# Above this level = elevated stress / panic territory.
BTC_HIGH_VOL_THRESHOLD = 1.20   # 120% annualized vol

# SPX: 50DMA above 200DMA = bullish trend (golden cross)
SPX_TREND_FAST = 50
SPX_TREND_SLOW = 200

# DXY: 50DMA direction. Rising USD = hostile.
DXY_TREND_WINDOW = 50


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class EnvironmentResult:
    date: pd.Timestamp

    # Component states
    spx_golden_cross: bool      # SPX 50DMA > 200DMA
    dxy_rising: bool            # DXY above its 50DMA (same as fragility check)
    btc_high_vol: bool          # BTC realized vol > threshold

    # Raw values
    btc_realized_vol: float     # annualized
    spx_50dma: float
    spx_200dma: float
    dxy_close: float
    dxy_50dma: float

    @property
    def regime(self) -> str:
        """
        Regime classification logic.

        Priority ordering (worst overrides best):
        1. PANIC_DISLOCATION  — extreme BTC vol AND equity trend broken
        2. RISK_OFF           — equity trend broken (regardless of USD)
        3. STABLE_EXPANSION   — equity trend intact BUT USD rising
        4. LIQUIDITY_EXPANSION — equity trend intact AND USD falling (ideal)

        The key distinction between STABLE_EXPANSION and LIQUIDITY_EXPANSION:
        - USD falling (dxy not hostile) = full tailwind → LIQUIDITY_EXPANSION (score=3)
        - USD rising despite good equities = partial headwind → STABLE_EXPANSION (score=2)
        This allows AGGRESSIVE signals in STABLE_EXPANSION while reserving
        MAXIMUM for the genuinely ideal LIQUIDITY_EXPANSION environment.
        """
        equity_bullish = self.spx_golden_cross
        usd_hostile = self.dxy_rising
        vol_extreme = self.btc_high_vol

        if vol_extreme and not equity_bullish:
            return "PANIC_DISLOCATION"
        elif not equity_bullish:
            return "RISK_OFF"
        elif usd_hostile:
            return "STABLE_EXPANSION"
        else:
            return "LIQUIDITY_EXPANSION"

    @property
    def regime_score(self) -> int:
        """
        Numeric score for regime favorability.
        Used by Decision Engine to modulate signal aggressiveness.
        Higher = better for BTC.
        """
        return {
            "LIQUIDITY_EXPANSION": 3,
            "STABLE_EXPANSION": 2,
            "RISK_OFF": 1,
            "PANIC_DISLOCATION": 0,
        }[self.regime]

    def __str__(self) -> str:
        lines = [
            f"Environment Engine [{self.date.date()}]",
            f"  Regime:          {self.regime} (score: {self.regime_score}/3)",
            f"  SPX trend:       {'GOLDEN CROSS ✓' if self.spx_golden_cross else 'DEATH CROSS ✗'}",
            f"  DXY:             {self.dxy_close:.2f} vs 50DMA {self.dxy_50dma:.2f} → {'rising ✗' if self.dxy_rising else 'falling ✓'}",
            f"  BTC realized vol:{self.btc_realized_vol:.0%} annualized → {'HIGH ✗' if self.btc_high_vol else 'normal ✓'}",
        ]
        return "\n".join(lines)


# ── Engine ────────────────────────────────────────────────────────────────────

class EnvironmentEngine:
    """
    Usage:
        engine = EnvironmentEngine()
        engine.fit(btc_df, spx_df, dxy_df)
        result = engine.evaluate()
    """

    def __init__(self):
        self._df: pd.DataFrame | None = None

    def fit(
        self,
        btc: pd.DataFrame,
        spx: pd.DataFrame,
        dxy: pd.DataFrame,
    ) -> "EnvironmentEngine":
        idx = btc.index
        btc_close = btc["Close"]
        spx_close = spx["Close"].reindex(idx, method="ffill")
        dxy_close = dxy["Close"].reindex(idx, method="ffill")

        df = pd.DataFrame(index=idx)

        # SPX trend
        df["spx_50dma"] = calc_sma(spx_close, SPX_TREND_FAST)
        df["spx_200dma"] = calc_sma(spx_close, SPX_TREND_SLOW)
        df["spx_golden_cross"] = df["spx_50dma"] > df["spx_200dma"]

        # DXY trend
        # NOTE: DXY was removed from FragilityEngine (v3) to avoid double-counting.
        # It remains here as one of the three EnvironmentEngine regime checks.
        df["dxy_close"] = dxy_close
        df["dxy_50dma"] = calc_sma(dxy_close, DXY_TREND_WINDOW)
        df["dxy_rising"] = dxy_close > df["dxy_50dma"]

        # BTC realized volatility (30-day, annualized)
        log_returns = np.log(btc_close / btc_close.shift(1))
        df["btc_realized_vol"] = log_returns.rolling(30).std() * np.sqrt(365)
        df["btc_high_vol"] = df["btc_realized_vol"] > BTC_HIGH_VOL_THRESHOLD

        self._df = df
        return self

    def evaluate(self, date: pd.Timestamp | None = None) -> EnvironmentResult:
        if self._df is None:
            raise RuntimeError("Call fit() before evaluate().")

        df = self._df
        if date is None:
            row = df.iloc[-1]
            date = df.index[-1]
        else:
            row = df.loc[date]

        def _f(v):
            return float(v) if not pd.isna(v) else 0.0

        return EnvironmentResult(
            date=date,
            spx_golden_cross=bool(row["spx_golden_cross"]),
            dxy_rising=bool(row["dxy_rising"]),
            btc_high_vol=bool(row["btc_high_vol"]),
            btc_realized_vol=_f(row["btc_realized_vol"]),
            spx_50dma=_f(row["spx_50dma"]),
            spx_200dma=_f(row["spx_200dma"]),
            dxy_close=_f(row["dxy_close"]),
            dxy_50dma=_f(row["dxy_50dma"]),
        )

    def evaluate_range(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        df = self._df.loc[start:end]
        records = []
        for date in df.index:
            r = self.evaluate(date)
            records.append({
                "date": date,
                "regime": r.regime,
                "regime_score": r.regime_score,
                "spx_golden_cross": r.spx_golden_cross,
                "dxy_rising": r.dxy_rising,
                "btc_high_vol": r.btc_high_vol,
                "btc_realized_vol": r.btc_realized_vol,
            })
        return pd.DataFrame(records).set_index("date")
