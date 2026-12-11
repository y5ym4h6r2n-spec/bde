"""
BDE Opportunity Engine — v6
============================
Purpose: Determine whether Bitcoin is attractively valued.
Question: "How cheap is Bitcoin today?"

Binary vote model — each indicator votes yes/no independently.
Votes surface disagreement rather than hiding it in a composite score.

Indicators (True = cheap / attractive):
1. Power Law Z          — price below long-run trend (z-score < -1.0), absolute
2. Realized Duration    — sustained time below 365-day SMA proxy (v6: rolling
                           %-of-window measure, see below — not a hard streak)
3. 200WMA proximity     — price at/near 200WMA (historic bottom zone)
4. Puell Multiple       — miner revenue <0.5x avg (capitulation), absolute,
                           now fee-inclusive (see utils/puell_multiple.py)
5. Fear & Greed         — extreme fear <20 (sentiment, independent of price)
6. Power Law Z (cycle-relative)  — v6 NEW, see below
7. Puell (cycle-relative)        — v6 NEW, see below
8. Funding rate                  — v6 NEW, see below
9. ETH/BTC relative strength      — v6 NEW, see below

v6 changes — why, in order:
--------------------------------------------------------------------------
(a) REALIZED DURATION SOFTENED (was a hard consecutive-day streak).
    v4/v5 counted CONSECUTIVE days below the realized-price proxy, resetting
    to zero on any single day price closed back above it. In a choppier,
    shallower bear — which is what cycle 5 already looks like, BTC has spent
    two months oscillating around its own 200WMA — that's fragile: one green
    day resets months of accumulated "sustained bear" evidence. v6 instead
    measures the fraction of the trailing REALIZED_BELOW_PCT_WINDOW days
    spent below the realized-price proxy, and votes when that fraction
    clears REALIZED_BELOW_PCT_THRESHOLD. A handful of brief whipsaw days no
    longer wipes the counter.

(b) CYCLE-RELATIVE VALUATION VOTES (Power Law Z, Puell) — v6 NEW.
    The absolute thresholds (-1.0, <0.5) were calibrated on cycles with much
    bigger drawdowns (bottom-to-top multiples have gone 92.6x -> 20.9x ->
    7.9x across the last three completed cycles — each cycle shallower than
    the last). If cycle 5 stays shallower still, these absolute bars may
    simply never clear, and the whole EXCEPTIONAL gate could go quiet for an
    entire bear market. v6 adds a SECOND, self-normalizing version of each:
    walk-forward, per-halving-cycle, track the rolling minimum this cycle
    has actually printed so far (same pattern EuphoriaEngine already uses
    for its cycle-divergence vote, just tracking troughs instead of peaks).
    Vote fires when the current reading is within a small buffer of this
    cycle's own realized low — i.e. "as capitulated as THIS cycle has ever
    gotten," regardless of whether that number would have counted as
    capitulation in 2018 or 2022. This is additive, not a replacement — the
    original absolute votes are unchanged and still count separately, so a
    genuinely deep cycle still gets full credit on both.

(c) FUNDING RATE — v6 NEW, informational-when-unavailable.
    Persistent negative perpetual funding during a bear (shorts paying
    longs to stay short) has historically coincided with real capitulation
    independent of how far spot price fell — it measures leveraged
    positioning, not price level, so it doesn't inherit the "shrinking
    amplitude" problem the price-based votes have. Real, stated limitation:
    no free source has reliable multi-year funding history reaching back to
    2018 or cleanly through 2021/22 (see utils/funding_rate.py) — this vote
    could not be walk-forward validated against those two cycles for that
    reason, and it degrades to None (not counted, not penalized) whenever
    data is unavailable, exactly like Puell/FNG already do.

(d) ETH/BTC RELATIVE STRENGTH — v6 NEW, dominance proxy.
    Substitute for true BTC dominance (see utils/relative_strength.py for
    why — the free historical dominance API this was meant to use turned
    out to require a paid plan). BTC outperforming ETH over a trailing
    window is read as capital concentrating in BTC specifically —
    directionally the same signal the June 2026 report was after, at
    smaller scope (one asset, not the whole market).

ATH Drawdown removed (unchanged from v5 — future-proofing):
    Previously voted when price was >60% below ATH. Removed because that
    threshold is calibrated on cycles 1-3 where bottoms were -77% to -85%
    from ATH. Retained as context display only.

MVRV excluded: requires paid on-chain data.
Hash Ribbons excluded: data source unreliable.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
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
from utils.funding_rate import load_funding_rate, FUNDING_PERSIST_DAYS
from utils.relative_strength import load_eth, calc_eth_btc_relative_strength
from config import (
    REALIZED_DEPTH_VOTE,
    POWER_LAW_Z_CHEAP,
    REALIZED_DURATION_DAYS,
    WMA_200_BUFFER,
    FNG_EXTREME_FEAR,
    PUELL_BUY_THRESHOLD,
    REALIZED_BELOW_PCT_WINDOW,
    REALIZED_BELOW_PCT_THRESHOLD,
    CYCLE_RELATIVE_PL_Z_BUFFER,
    CYCLE_RELATIVE_PUELL_BUFFER,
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
    power_law_vote:          bool
    realized_duration_vote:  bool
    wma_200_vote:            bool | None
    puell_vote:              bool | None
    fng_vote:                bool | None
    power_law_relative_vote: bool | None   # v6
    puell_relative_vote:     bool | None   # v6
    funding_rate_vote:       bool | None   # v6
    dominance_vote:          bool | None   # v6

    # Raw values
    power_law_z:            float
    ath_drawdown_pct:       float
    realized_price:         float
    realized_depth_pct:     float
    realized_duration_days: int          # legacy context (consecutive-day count, display only in v6)
    realized_below_pct:     float        # v6: fraction of trailing window below RP — what actually votes now
    wma_200:                float
    puell_value:             float | None
    fng_value:                int | None
    fng_label:                str | None
    sth_proxy:               float
    days_below_200dma:       int
    high_90d:                 float
    cycle_min_power_law_z:   float | None   # v6 context
    cycle_min_puell:          float | None   # v6 context
    funding_rate_avg_14d:     float | None   # v6 context
    eth_btc_ratio:             float | None   # v6 context
    eth_btc_change_45d:        float | None   # v6 context

    @property
    def _votes(self) -> list:
        # v6.1: the level is scored from the 7 VALUATION votes only.
        # funding_rate_vote and dominance_vote are still computed and shown as
        # context but no longer vote. Reasons (see reports/BDE_v6.1_changes.md):
        #   - they diluted EXCEPTIONAL (7/9 needed) and rarely fired at bottoms;
        #   - dominance flipped on ETH/BTC noise and downgraded STRONG->MODERATE
        #     on 2026-11-21 while Power Law Z hit a record low;
        #   - funding history depends on Binance being reachable, so results
        #     differed by network.
        # 2018/2022 trades unchanged by this.
        # v6.2: the ABSOLUTE Power Law vote (Z < -1.0) is context only. The power
        # law over-predicts as Bitcoin's growth slows, so each cycle's bottoms sit
        # lower on it (-0.78, -1.14, -1.74 on a full-history fit) and the vote
        # says "cheap" ever earlier. The cycle-relative Power Law vote stays.
        # Every historical signal is identical without it.
        return [
            self.realized_duration_vote,
            self.wma_200_vote, self.puell_vote, self.fng_vote,
            self.power_law_relative_vote, self.puell_relative_vote,
        ]

    @property
    def context_votes(self) -> dict:
        """Positioning signals shown for context only (not scored, v6.1)."""
        return {"power_law_below_minus1": self.power_law_vote,
                "funding_negative_14d": self.funding_rate_vote,
                "btc_dominance_rising": self.dominance_vote}

    @property
    def votes_available(self) -> int:
        return sum(1 for v in self._votes if v is not None)

    @property
    def votes_yes(self) -> int:
        return sum(1 for v in self._votes if v is True)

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
        fund = f"{self.funding_rate_avg_14d:.4%}/8h" if self.funding_rate_avg_14d is not None else "N/A"
        ethb = f"{self.eth_btc_change_45d:+.1%} (45d)" if self.eth_btc_change_45d is not None else "N/A"
        return "\n".join([
            f"Opportunity Engine [{self.date.date()}]",
            f"  Close:              ${self.close:,.0f}",
            f"  Level:              {self.opportunity_level} ({self.votes_yes}/{self.votes_available} votes)",
            f"  ── Valuation (absolute) ─────────────────",
            f"  Power Law Z:        {self.power_law_z:.2f} → {v(self.power_law_vote)}",
            f"  ATH Drawdown:       {self.ath_drawdown_pct:.1%} (context)",
            f"  ── Valuation (cycle-relative, v6) ───────",
            f"  Power Law Z rel.:   cycle low {self._fmt(self.cycle_min_power_law_z)} → {v(self.power_law_relative_vote)}",
            f"  Puell rel.:         cycle low {self._fmt(self.cycle_min_puell)} → {v(self.puell_relative_vote)}",
            f"  ── Realized Price (365d SMA) ────────────",
            f"  RP level:           ${self.realized_price:,.0f} (context)",
            f"  RP depth:           {self.realized_depth_pct:.1%} (context)",
            f"  RP time-below:      {self.realized_below_pct:.0%} of trailing {REALIZED_BELOW_PCT_WINDOW}d → {v(self.realized_duration_vote)}",
            f"  ── On-chain / Sentiment ────────────────",
            f"  200WMA proximity:   ${self.wma_200:,.0f} → {v(self.wma_200_vote)}",
            f"  Puell Multiple:     {puel} → {v(self.puell_vote)}",
            f"  Fear & Greed:       {fng} → {v(self.fng_vote)}",
            f"  ── Positioning / rotation (v6) ──────────",
            f"  Funding rate 14d:   {fund} → {v(self.funding_rate_vote)}",
            f"  ETH/BTC rel:        {ethb} → {v(self.dominance_vote)}",
            f"  ── Context ─────────────────────────────",
            f"  STH proxy (90d):    ${self.sth_proxy:,.0f}",
            f"  200DMA:             {dma_ctx}",
        ])

    @staticmethod
    def _fmt(x):
        return f"{x:.2f}" if x is not None else "N/A"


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

        # Realized depth (context) and legacy consecutive-streak (context only in v6)
        df["high_90d"]       = close.rolling(90, min_periods=1).max()
        df["realized_depth"] = (close / df["realized_price"]) - 1
        below_rp = (close < df["realized_price"]).astype(int)
        cs = below_rp.cumsum()
        df["realized_duration"] = (cs - cs.where(~below_rp.astype(bool)).ffill().fillna(0)).astype(int)

        # v6: rolling %-of-window below RP — this is what actually votes now.
        df["realized_below_pct"] = below_rp.rolling(
            REALIZED_BELOW_PCT_WINDOW, min_periods=REALIZED_BELOW_PCT_WINDOW
        ).mean()

        # Days below 200DMA (context)
        below_dma = (close < df["dma_200"]).astype(int)
        cs2 = below_dma.cumsum()
        df["days_below_200dma"] = (cs2 - cs2.where(~below_dma.astype(bool)).ffill().fillna(0)).astype(int)

        # Puell Multiple (fee-inclusive, v6)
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

        # ── v6: cycle-relative rolling minimum tracking (per halving cycle) ───
        # Same walk-forward pattern EuphoriaEngine uses for cycle_peak_* (rolling
        # MAX per halving) — here tracking the rolling MIN of power_law_z and
        # puell since the start of the current halving cycle.
        from engines.cycle import HALVINGS
        cmin_z: dict = {}
        cmin_puell: dict = {}
        cycle_min_z_col = np.full(len(df), np.nan)
        cycle_min_puell_col = np.full(len(df), np.nan)

        puell_series = df["puell"] if df["puell"] is not None else pd.Series(index=df.index, dtype=float)

        for i, date_i in enumerate(df.index):
            past = [h for h in HALVINGS if h <= date_i]
            if not past:
                continue
            h = past[-1]
            z_val = df["power_law_z"].iloc[i]
            if not pd.isna(z_val):
                cmin_z[h] = min(cmin_z.get(h, float("inf")), float(z_val))
            p_val = puell_series.iloc[i] if i < len(puell_series) else None
            if p_val is not None and not pd.isna(p_val):
                cmin_puell[h] = min(cmin_puell.get(h, float("inf")), float(p_val))

            if h in cmin_z:
                cycle_min_z_col[i] = cmin_z[h]
            if h in cmin_puell:
                cycle_min_puell_col[i] = cmin_puell[h]

        df["cycle_min_power_law_z"] = cycle_min_z_col
        df["cycle_min_puell"] = cycle_min_puell_col

        # ── v6: funding rate ────────────────────────────────────────────────
        try:
            fr = load_funding_rate()
            if not fr.empty:
                fr_daily = fr["funding_rate"].reindex(df.index, method=None)
                df["funding_rate_avg_14d"] = fr_daily.rolling(
                    FUNDING_PERSIST_DAYS, min_periods=FUNDING_PERSIST_DAYS
                ).mean()
            else:
                df["funding_rate_avg_14d"] = np.nan
        except Exception as e:
            print(f"  [Opportunity] Funding rate unavailable: {e}")
            df["funding_rate_avg_14d"] = np.nan

        # ── v6: ETH/BTC relative strength ──────────────────────────────────
        try:
            eth = load_eth()
            rs = calc_eth_btc_relative_strength(close, eth["Close"])
            df["eth_btc_ratio"] = rs["eth_btc_ratio"].reindex(df.index)
            df["eth_btc_change_45d"] = rs["rs_change_45d"].reindex(df.index)
            df["dominance_rising"] = rs["dominance_rising"].reindex(df.index)
        except Exception as e:
            print(f"  [Opportunity] ETH/BTC relative strength unavailable: {e}")
            df["eth_btc_ratio"] = np.nan
            df["eth_btc_change_45d"] = np.nan
            df["dominance_rising"] = None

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
        def _opt(col):
            val = row.get(col)
            return float(val) if val is not None and not pd.isna(val) else None

        close      = _f("close")
        power_z    = _f("power_law_z")
        ath_dd     = _f("ath_drawdown")
        real_px    = _f("realized_price")
        real_depth = _f("realized_depth")
        real_dur   = int(row["realized_duration"]) if not pd.isna(row["realized_duration"]) else 0
        real_below_pct = _opt("realized_below_pct")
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

        # v6 votes
        cmin_z     = _opt("cycle_min_power_law_z")
        cmin_puell = _opt("cycle_min_puell")
        pl_rel_vote = (power_z <= cmin_z + CYCLE_RELATIVE_PL_Z_BUFFER) if cmin_z is not None and not pd.isna(power_z) else None
        puell_rel_vote = (
            (puell_val <= cmin_puell * (1 + CYCLE_RELATIVE_PUELL_BUFFER))
            if cmin_puell is not None and puell_val is not None else None
        )

        funding_avg = _opt("funding_rate_avg_14d")
        funding_vote = (funding_avg < 0) if funding_avg is not None else None

        eth_ratio  = _opt("eth_btc_ratio")
        eth_change = _opt("eth_btc_change_45d")
        dom_raw = row.get("dominance_rising")
        dominance_vote = bool(dom_raw) if dom_raw is not None and not pd.isna(dom_raw) else None

        # Realized-duration vote: v6 uses the %-of-window measure, not the streak.
        # v6.1: also fires on depth below RP (REALIZED_DEPTH_VOTE).
        realized_duration_vote = bool(
            (real_below_pct is not None and real_below_pct >= REALIZED_BELOW_PCT_THRESHOLD)
            or (not pd.isna(real_depth) and real_depth <= REALIZED_DEPTH_VOTE)
        )

        return OpportunityResult(
            date=date, close=close,
            power_law_vote          = power_z < POWER_LAW_Z_CHEAP,
            realized_duration_vote  = realized_duration_vote,
            wma_200_vote            = wma_vote,
            puell_vote              = (puell_val < PUELL_CHEAP) if puell_val is not None else None,
            fng_vote                = fng_vote,
            power_law_relative_vote = pl_rel_vote,
            puell_relative_vote     = puell_rel_vote,
            funding_rate_vote       = funding_vote,
            dominance_vote          = dominance_vote,
            power_law_z             = power_z,
            ath_drawdown_pct        = ath_dd,
            realized_price          = real_px,
            realized_depth_pct      = real_depth,
            realized_duration_days  = real_dur,
            realized_below_pct      = real_below_pct if real_below_pct is not None else 0.0,
            wma_200                 = wma_200 if not pd.isna(wma_200) else 0.0,
            puell_value              = puell_val,
            fng_value                 = fng_val,
            fng_label                 = fng_label,
            sth_proxy                 = sth_px if not pd.isna(sth_px) else 0.0,
            days_below_200dma         = days_dma,
            high_90d                  = float(row["high_90d"]) if not pd.isna(row["high_90d"]) else close,
            cycle_min_power_law_z    = cmin_z,
            cycle_min_puell           = cmin_puell,
            funding_rate_avg_14d      = funding_avg,
            eth_btc_ratio              = eth_ratio,
            eth_btc_change_45d          = eth_change,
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
                "power_law_relative_vote": r.power_law_relative_vote,
                "puell_relative_vote": r.puell_relative_vote,
                "funding_rate_vote": r.funding_rate_vote,
                "dominance_vote": r.dominance_vote,
            })
        return pd.DataFrame(records).set_index("date")
