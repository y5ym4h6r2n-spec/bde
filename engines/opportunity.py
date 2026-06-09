"""
BDE Opportunity Engine
======================
Purpose: Determine whether Bitcoin is attractively valued.
Question: "How cheap is Bitcoin today?"

Binary vote model — each indicator votes yes/no independently.
Votes surface disagreement rather than hiding it in a composite score.

Indicators (True = cheap / attractive):
1. Power Law Z        — price below long-run trend (z-score < -1.0)
2. Realized Duration  — below 365-day SMA for >180 consecutive days (sustained bear)
3. 200WMA proximity   — price at/near 200WMA (historic bottom zone)
4. Puell Multiple     — miner revenue <0.5x avg (capitulation)
5. Fear & Greed       — extreme fear <20 (sentiment, independent of price)

ATH Drawdown removed (future-proofing):
    Previously voted when price was >60% below ATH. Removed because the -60%
    threshold is calibrated on cycles 1-3 where bottoms were -77 to -85% from ATH.
    Cycle 4 bottom is already ~-42% — if future cycles continue shallowing, this
    vote will never fire and silently degrade accuracy. All remaining signals are
    trend-relative or time-based, which scale naturally with cycle amplitude.
    ATH drawdown is retained as a context display only.

Realized Price consolidation:
    Previously three votes: price-below-RP, depth-below-RP, duration-below-RP.
    Keeping only duration (180+ consecutive days below RP) — the most meaningful
    of the three. Depth and level shown as context only.

MVRV excluded: requires paid on-chain data.
Hash Ribbons excluded: data source unreliable.
"""

from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from utils.indicators import (
    calc_ath_drawdown,
    calc_sth_realized_price_proxy,
    calc_realized_price_proxy,
    calc_power_law_deviation_walkforward,
    calc_200dma,
    calc_200wma,
)
from utils.fear_greed import load_fear_greed
from utils.puell_multiple import compute_puell_multiple
from config import (
    POWER_LAW_Z_CHEAP,
    REALIZED_DURATION_DAYS,
    WMA_200_BUFFER,
    FNG_EXTREME_FEAR,
    PUELL_BUY_THRESHOLD,
)

# ── Thresholds (imported from config.py) ─────────────────────────────────────
PUELL_CHEAP      = PUELL_BUY_THRESHOLD
FNG_EXTREME_FEAR = FNG_EXTREME_FEAR


# ── Result ────────────────────────────────────────────────────────────────────

@dataclass
class OpportunityResult:
    date: pd.Timestamp
    close: float

    # Votes (True = cheap, None = data unavailable)
    power_law_vote:        bool
    realized_duration_vote: bool
    wma_200_vote:          bool | None   # None when 200WMA needs >200 weeks of data
    puell_vote:            bool | None
    fng_vote:              bool | None

    # Raw values
    power_law_z:           float
    ath_drawdown_pct:      float   # context only — no longer votes
    realized_price:        float        # context only (no longer votes)
    realized_depth_pct:    float        # context only
    realized_duration_days: int
    wma_200:               float
    puell_value:           float | None
    fng_value:             int | None
    fng_label:             str | None
    sth_proxy:             float        # context only
    days_below_200dma:     int          # context only
    high_90d:              float        # 90-day high — used by sell confirmation

    @property
    def votes_available(self) -> int:
        return sum(1 for v in [
            self.power_law_vote, self.realized_duration_vote,
            self.wma_200_vote, self.puell_vote, self.fng_vote,
        ] if v is not None)

    @property
    def votes_yes(self) -> int:
        return sum(1 for v in [
            self.power_law_vote, self.realized_duration_vote,
            self.wma_200_vote, self.puell_vote, self.fng_vote,
        ] if v is True)

    @property
    def opportunity_level(self) -> str:
        """Ratio-based label — stable regardless of how many votes are available."""
        if self.votes_available == 0:
            return "NONE"
        ratio = self.votes_yes / self.votes_available
        if ratio == 0:      return "NONE"
        elif ratio < 0.30:  return "WEAK"
        elif ratio < 0.50:  return "MODERATE"
        elif ratio < 0.75:  return "STRONG"
        else:               return "EXCEPTIONAL"

    def __str__(self) -> str:
        def v(x): return '✓' if x is True else ('N/A' if x is None else '✗')
        fng  = f"{self.fng_value} ({self.fng_label})" if self.fng_value is not None else "N/A"
        puel = f"{self.puell_value:.2f}" if self.puell_value is not None else "N/A"
        dma_ctx = f"{self.days_below_200dma}d below 200DMA" if self.days_below_200dma > 0 else "above 200DMA"
        return "\n".join([
            f"Opportunity Engine [{self.date.date()}]",
            f"  Close:              ${self.close:,.0f}",
            f"  Level:              {self.opportunity_level} ({self.votes_yes}/{self.votes_available} votes)",
            f"  ── Valuation ───────────────────────────",
            f"  Power Law Z:        {self.power_law_z:.2f} → {v(self.power_law_vote)}",
            f"  ATH Drawdown:       {self.ath_drawdown_pct:.1%} (context)",
            f"  ── Realized Price (365d SMA) ────────────",
            f"  RP level:           ${self.realized_price:,.0f} (context)",
            f"  RP depth:           {self.realized_depth_pct:.1%} (context)",
            f"  RP duration:        {self.realized_duration_days}d → {v(self.realized_duration_vote)}",
            f"  ── On-chain / Sentiment ────────────────",
            f"  200WMA proximity:   ${self.wma_200:,.0f} → {v(self.wma_200_vote)}",
            f"  Puell Multiple:     {puel} → {v(self.puell_vote)}",
            f"  Fear & Greed:       {fng} → {v(self.fng_vote)}",
            f"  ── Context ─────────────────────────────",
            f"  STH proxy (90d):    ${self.sth_proxy:,.0f}",
            f"  200DMA:             {dma_ctx}",
        ])


# ── Engine ────────────────────────────────────────────────────────────────────

class OpportunityEngine:

    def __init__(self):
        self._df: pd.DataFrame | None = None

    def fit(self, btc: pd.DataFrame) -> "OpportunityEngine":
        close = btc["Close"]
        df = pd.DataFrame(index=btc.index)
        df["close"]          = close
        df["ath_drawdown"]   = calc_ath_drawdown(close)
        df["sth_proxy"]      = calc_sth_realized_price_proxy(close, window=90)
        df["realized_price"] = calc_realized_price_proxy(close, window=365)
        df["power_law_z"]    = calc_power_law_deviation_walkforward(close)
        df["dma_200"]        = calc_200dma(close)
        df["wma_200"]        = calc_200wma(close)

        # Realized depth (context only) and duration (votes)
        df["high_90d"]       = close.rolling(90, min_periods=1).max()
        df["realized_depth"] = (close / df["realized_price"]) - 1
        below_rp = (close < df["realized_price"]).astype(int)
        cs = below_rp.cumsum()
        df["realized_duration"] = (cs - cs.where(~below_rp.astype(bool)).ffill().fillna(0)).astype(int)

        # Days below 200DMA (context)
        below_dma = (close < df["dma_200"]).astype(int)
        cs2 = below_dma.cumsum()
        df["days_below_200dma"] = (cs2 - cs2.where(~below_dma.astype(bool)).ffill().fillna(0)).astype(int)

        # Puell Multiple
        try:
            df["puell"] = compute_puell_multiple(btc)
        except Exception:
            df["puell"] = None

        # Fear & Greed
        try:
            fng_df = load_fear_greed()
            df["fng_value"] = fng_df["fng_value"].reindex(df.index, method="ffill")
            df["fng_label"] = fng_df["fng_label"].reindex(df.index, method="ffill")
        except Exception as e:
            print(f"  [Opportunity] Fear & Greed unavailable: {e}")
            df["fng_value"] = None
            df["fng_label"] = None

        self._df = df
        return self

    def evaluate(self, date: pd.Timestamp | None = None) -> OpportunityResult:
        if self._df is None:
            raise RuntimeError("Call fit() before evaluate().")
        df  = self._df
        row = df.iloc[-1] if date is None else df.loc[date]
        if date is None:
            date = df.index[-1]

        def _f(col): return float(row[col]) if not pd.isna(row[col]) else float("nan")

        close      = _f("close")
        power_z    = _f("power_law_z")
        ath_dd     = _f("ath_drawdown")
        real_px    = _f("realized_price")
        real_depth = _f("realized_depth")
        real_dur   = int(row["realized_duration"]) if not pd.isna(row["realized_duration"]) else 0
        wma_200    = _f("wma_200")
        sth_px     = _f("sth_proxy")
        days_dma   = int(row["days_below_200dma"]) if not pd.isna(row["days_below_200dma"]) else 0

        puell_raw  = row.get("puell")
        puell_val  = float(puell_raw) if puell_raw is not None and not pd.isna(puell_raw) else None

        fng_raw    = row.get("fng_value")
        fng_val    = int(fng_raw) if fng_raw is not None and not pd.isna(fng_raw) else None
        fng_vote   = (fng_val <= FNG_EXTREME_FEAR) if fng_val is not None else None
        raw_label  = row.get("fng_label")
        fng_label  = str(raw_label) if raw_label is not None and not pd.isna(raw_label) else None

        wma_vote   = (close <= wma_200 * (1 + WMA_200_BUFFER)) if not pd.isna(wma_200) else None

        return OpportunityResult(
            date=date, close=close,
            power_law_vote         = power_z < POWER_LAW_Z_CHEAP,
            realized_duration_vote = real_dur >= REALIZED_DURATION_DAYS,
            wma_200_vote           = wma_vote,
            puell_vote             = (puell_val < PUELL_CHEAP) if puell_val is not None else None,
            fng_vote               = fng_vote,
            power_law_z            = power_z,
            ath_drawdown_pct       = ath_dd,
            realized_price         = real_px,
            realized_depth_pct     = real_depth,
            realized_duration_days = real_dur,
            wma_200                = wma_200 if not pd.isna(wma_200) else 0.0,
            puell_value            = puell_val,
            fng_value              = fng_val,
            fng_label              = fng_label,
            sth_proxy              = sth_px if not pd.isna(sth_px) else 0.0,
            days_below_200dma      = days_dma,
            high_90d               = float(row["high_90d"]) if not pd.isna(row["high_90d"]) else close,
        )

    def evaluate_range(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        records = []
        for date in self._df.loc[start:end].index:
            r = self.evaluate(date)
            records.append({
                "date": date, "close": r.close,
                "level": r.opportunity_level,
                "votes_yes": r.votes_yes, "votes_available": r.votes_available,
                "power_law_vote": r.power_law_vote,
                "realized_duration_vote": r.realized_duration_vote,
                "wma_200_vote": r.wma_200_vote,
                "puell_vote": r.puell_vote,
                "fng_vote": r.fng_vote,
            })
        return pd.DataFrame(records).set_index("date")
