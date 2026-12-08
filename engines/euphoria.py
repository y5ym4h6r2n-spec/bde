"""
BDE Euphoria Engine — v6
===================
Purpose: Detect when Bitcoin is approaching cycle top territory.
Question: "Is BTC dangerously overvalued? Should we be distributing?"

This is the sell-side mirror of the Opportunity Engine.
Where the Opportunity Engine looks for cheap, the Euphoria Engine
looks for expensive. Same binary vote philosophy — each indicator
votes independently, no fake weighted composites.

Indicators (each True = expensive / distribute signal):
1. Power Law Z high       — price far above long-run trend
2. Price vs 200DMA        — extreme extension above moving average
3. Weekly RSI overbought  — weekly RSI > 80 (not daily — daily is too noisy)
4. Realized Price ratio   — price massively above cost basis proxy
5. Pi Cycle Top           — 111DMA crosses above 350DMA × 2
                            This has called every major BTC top within days.
                            It is the single most reliable top indicator we have.
6. Fear & Greed           — extreme greed ≥ 70
7. Funding rate           — v6 NEW, mirrors the buy-side addition. Persistent
                            strongly positive funding (over-levered longs
                            paying to stay long) for 14+ days. Same honest
                            caveat as the buy side: no free source has deep
                            history reaching 2018 or cleanly through
                            2021/22 — see utils/funding_rate.py. Degrades to
                            None (uncounted) when data is unavailable.
8. ETH/BTC alt season     — v6 NEW. Sharp ETH outperformance vs BTC over a
                            trailing window — the mirror of the buy-side
                            dominance-proxy vote. Capital rotating hard into
                            the largest alt has historically been a late-bull
                            tell ("alt season"). Substitute for true altcoin-
                            season breadth data — see utils/relative_strength.py
                            for why (the intended free dominance API now
                            requires a paid plan).

v6 note on REDUCE/SELL thresholds: EUPHORIA_REDUCE_THRESHOLD (2) and
EUPHORIA_SELL_THRESHOLD (4) are absolute vote counts, not ratios like the
Opportunity side. Adding two more possible votes (7 -> 9) does not change
those counts, so it now takes a slightly smaller share of available votes to
reach the same absolute bar. Left unchanged deliberately, on the same logic
as the buy-side additions: if a future top is "quieter" than 2021/2025 on
the original absolute-magnitude signals, funding rate and ETH/BTC give two
more independent paths to the same tested SELL threshold rather than
depending on a bigger, more precisely-calibrated vote pool to compensate.

Pi Cycle Top explanation:
    When the 111-day moving average crosses above twice the 350-day
    moving average, it has historically marked the exact cycle top
    (within 1-3 days) in 2013, 2017, and 2021.
    Both windows are in DAYS (not weeks). Common mistake uses 350 weeks.
    Limitation: only 3 confirmed data points. Treat as strong signal,
    not certainty. It is possible the 2025 cycle top did not trigger it.

Output states:
    HOLD        — not yet in distribution territory
    REDUCE      — 2-3 signals firing, start taking profits
    SELL        — 4-5 signals firing, aggressive distribution

Exit philosophy:
    - Do not wait for all signals to fire simultaneously.
    - Distribution is a process, not an event.
    - REDUCE at 2 signals, SELL at 4.
    - Spot BTC core position: never zero unless SELL fires with Pi Cycle Top.
    - Keep 20% minimum in BTC regardless (you might be wrong about the top).

Honest limitations:
    - We have 3-4 confirmed cycle tops to validate against.
    - The Pi Cycle Top has a perfect record across 3 cycles.
    - Weekly RSI > 80 and extreme 200DMA extension are well-documented
      in bull market peaks but don't pinpoint the exact day.
    - The Realized Price ratio (using 365-day SMA proxy) is a rough
      approximation. True MVRV requires on-chain data.

v3 changes:
    - Power Law Z now uses walk-forward fitting (no lookahead bias in backtests).
      In v2, the in-sample fit used future data to calibrate past z-scores,
      creating asymmetric bias vs the buy side (which already used walk-forward).
    - EuphoriaResult.dma_150 field renamed to dma_111 to match the actual
      111-day MA used. The old name was a documentation error.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from utils.indicators import calc_sma, calc_rsi, calc_power_law_deviation_walkforward
from utils.fear_greed import load_fear_greed
from utils.funding_rate import load_funding_rate, FUNDING_PERSIST_DAYS, FUNDING_EXTREME_POSITIVE
from utils.relative_strength import load_eth, calc_eth_btc_relative_strength
from config import (
    POWER_LAW_Z_EXPENSIVE,
    PRICE_200DMA_EXTENSION_THRESHOLD,
    WEEKLY_RSI_OVERBOUGHT,
    REALIZED_PRICE_RATIO_EXPENSIVE,
    PI_CYCLE_FAST,
    PI_CYCLE_SLOW as PI_CYCLE_SLOW_DAYS,
    FNG_EXTREME_GREED,
    CYCLE_DIVERGENCE_INDICATOR_THRESHOLD,
    CYCLE_DIVERGENCE_MIN_COUNT,
    CYCLE_DIVERGENCE_ATH_BUFFER,
    EUPHORIA_REDUCE_THRESHOLD,
    EUPHORIA_SELL_THRESHOLD,
)

# Thresholds imported from config.py — edit config.py to tune


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class EuphoriaResult:
    date: pd.Timestamp
    close: float

    # Individual votes (True = expensive / distribute)
    power_law_vote: bool
    extension_200dma_vote: bool
    weekly_rsi_vote: bool
    realized_ratio_vote: bool
    pi_cycle_vote: bool
    fng_vote: bool | None           # None if data unavailable
    cycle_divergence_vote: bool     # price near cycle ATH, indicators cooling from cycle peak
    funding_rate_vote: bool | None       # v6 NEW — None if data unavailable
    alt_season_vote: bool | None         # v6 NEW — None if data unavailable

    # Raw values
    power_law_z: float
    extension_200dma_pct: float     # e.g. 1.5 = 150% above 200DMA
    weekly_rsi: float
    realized_price_proxy: float
    realized_ratio: float           # close / realized_price_proxy
    dma_111: float                  # 111-day MA (used in Pi Cycle numerator)
    funding_rate_avg_14d: float | None   # v6 NEW — 14-day rolling avg funding rate
    eth_btc_change_45d: float | None     # v6 NEW — ETH/BTC ratio % change over 45d

    # Cycle-divergence context
    cycle_ath: float                # rolling ATH since current halving
    cycle_divergence_count: int     # how many of 4 indicators are 30%+ below cycle peak
    price_near_cycle_ath: bool      # price within 10% of cycle ATH
    # Cycle peak values (for dashboard display)
    cycle_peak_z: float
    cycle_peak_ext: float
    cycle_peak_rsi: float
    cycle_peak_ratio: float
    wma_350_approx: float
    days_since_halving: int         # used for time-based distribution rule

    @property
    def votes_available(self) -> int:
        """Total countable votes — excludes None (data unavailable)."""
        return sum(1 for v in [
            self.power_law_vote, self.extension_200dma_vote,
            self.weekly_rsi_vote, self.realized_ratio_vote,
            self.pi_cycle_vote, self.fng_vote,
            self.cycle_divergence_vote,
            self.funding_rate_vote, self.alt_season_vote,
        ] if v is not None)

    @property
    def votes_yes(self) -> int:
        return sum(1 for v in [
            self.power_law_vote, self.extension_200dma_vote,
            self.weekly_rsi_vote, self.realized_ratio_vote,
            self.pi_cycle_vote, self.fng_vote,
            self.cycle_divergence_vote,
            self.funding_rate_vote, self.alt_season_vote,
        ] if v is True)

    @property
    def time_based_warning(self) -> bool:
        """
        After 18 months (540 days) post-halving, the cycle is historically
        in top-formation territory. Lower the REDUCE threshold from 2 to 1.
        Tops in 2017, 2021, 2025 all occurred between 12-18 months post-halving.
        """
        return self.days_since_halving >= 540

    @property
    def state(self) -> str:
        """
        HOLD:   0-1 signals (not enough evidence)
        REDUCE: 2-3 signals (distribution territory — reduce position size)
        SELL:   4+ signals (clear cycle top — exit significant position)

        time_based_warning is intentionally NOT a threshold modifier here.
        Allowing 1 vote + time warning to trigger REDUCE caused false exits
        during mid-cycle rallies (e.g., the 2019 recovery bounce) — far too
        early relative to the actual cycle top. REDUCE requires genuine
        multi-indicator agreement (2+ votes), always.

        time_based_warning remains as a displayed context flag only.
        """
        if self.votes_yes >= EUPHORIA_SELL_THRESHOLD:
            return "SELL"
        elif self.votes_yes >= EUPHORIA_REDUCE_THRESHOLD:
            return "REDUCE"
        else:
            return "HOLD"

    @property
    def pi_cycle_warning(self) -> bool:
        return self.pi_cycle_vote

    def __str__(self) -> str:
        ext_pct = self.extension_200dma_pct * 100
        fng_str = f"{'✓ EXTREME GREED' if self.fng_vote else '· ok'}" if self.fng_vote is not None else "N/A"
        funding_str = (
            f"{self.funding_rate_avg_14d*100:.3f}%/8h avg → {'✓ OVERLEVERED LONGS' if self.funding_rate_vote else '· ok'}"
            if self.funding_rate_vote is not None else "N/A (no data)"
        )
        alt_season_str = (
            f"{self.eth_btc_change_45d*100:+.1f}% ETH/BTC 45d → {'✓ ALT SEASON' if self.alt_season_vote else '· ok'}"
            if self.alt_season_vote is not None else "N/A (no data)"
        )
        lines = [
            f"Euphoria Engine [{self.date.date()}]",
            f"  State:              {self.state} ({self.votes_yes}/{self.votes_available} signals)",
            f"  Close:              ${self.close:,.0f}",
            f"  Time-based rule:    {'⚠ ACTIVE (>540d post-halving)' if self.time_based_warning else f'inactive ({self.days_since_halving}d since halving)'}",
            f"  Power Law Z:        {self.power_law_z:.2f} (cycle peak {self.cycle_peak_z:.2f}) → {'✓ EXPENSIVE' if self.power_law_vote else '· ok'}",
            f"  200DMA extension:   {ext_pct:.0f}% above (peak {self.cycle_peak_ext*100:.0f}%) → {'✓ PARABOLIC' if self.extension_200dma_vote else '· ok'}",
            f"  Weekly RSI:         {self.weekly_rsi:.1f} (peak {self.cycle_peak_rsi:.0f}) → {'✓ OVERBOUGHT' if self.weekly_rsi_vote else '· ok'}",
            f"  Realized ratio:     {self.realized_ratio:.1f}× (peak {self.cycle_peak_ratio:.1f}×) → {'✓ EXTREME' if self.realized_ratio_vote else '· ok'}",
            f"  Fear & Greed:       {fng_str}",
            f"  Pi Cycle Top:       {'✓ FIRED ⚠' if self.pi_cycle_vote else '· not fired'}",
            f"  Pi Cycle:           111DMA ${self.dma_111:,.0f} vs 350DMA×2 ${self.wma_350_approx*2:,.0f}",
            f"  Cycle divergence:   {self.cycle_divergence_count}/4 indicators cooling  "
            f"price {'within' if self.price_near_cycle_ath else 'below'} 10% of cycle ATH ${self.cycle_ath:,.0f}"
            f"  → {'✓ DISTRIBUTION PATTERN' if self.cycle_divergence_vote else '· ok'}",
            f"  Funding rate (v6):  {funding_str}",
            f"  ETH/BTC alt (v6):   {alt_season_str}",
        ]
        return "\n".join(lines)


# ── Engine ────────────────────────────────────────────────────────────────────

class EuphoriaEngine:
    """
    Usage:
        engine = EuphoriaEngine()
        engine.fit(btc_df)
        result = engine.evaluate()
        result = engine.evaluate(date=pd.Timestamp("2021-11-10"))
    """

    def __init__(self):
        self._df: pd.DataFrame | None = None

    def fit(self, btc: pd.DataFrame) -> "EuphoriaEngine":
        close = btc["Close"]
        df = pd.DataFrame(index=btc.index)
        df["close"] = close

        # Power Law deviation — walk-forward (no lookahead bias)
        # v3 fix: v2 used in-sample calc_power_law_deviation here while the
        # buy side (OpportunityEngine) correctly used walk-forward. This asymmetry
        # caused sell-side backtests to benefit from future data. Fixed in v3.
        df["power_law_z"] = calc_power_law_deviation_walkforward(close)

        # 200DMA extension
        dma_200 = calc_sma(close, 200)
        df["dma_200"] = dma_200
        df["extension_200dma"] = (close / dma_200) - 1   # 0.0 = at DMA, 1.0 = 100% above

        # Weekly RSI
        weekly_close = close.resample("W").last()
        weekly_rsi_series = calc_rsi(weekly_close, period=14)
        df["weekly_rsi"] = weekly_rsi_series.reindex(df.index, method="ffill")

        # Realized Price proxy (365-day SMA) and ratio
        df["realized_price"] = calc_sma(close, 365)
        df["realized_ratio"] = close / df["realized_price"]

        # Pi Cycle Top: 111DMA > 350DMA × 2
        df["dma_111"] = calc_sma(close, PI_CYCLE_FAST)
        df["dma_350"] = calc_sma(close, PI_CYCLE_SLOW_DAYS)
        df["pi_cycle_fired"] = df["dma_111"] > (df["dma_350"] * 2)

        # Fear & Greed — extreme greed = sell signal
        try:
            fng_df = load_fear_greed()
            df["fng_value"] = fng_df["fng_value"].reindex(df.index, method="ffill")
        except Exception:
            df["fng_value"] = None

        # ── v6: Funding rate (persistent strongly-positive = overleveraged longs) ──
        try:
            funding_df = load_funding_rate()
            if funding_df is not None and not funding_df.empty:
                funding_daily = funding_df["funding_rate"].reindex(df.index, method="ffill")
                df["funding_rate_avg_14d"] = funding_daily.rolling(
                    FUNDING_PERSIST_DAYS, min_periods=FUNDING_PERSIST_DAYS
                ).mean()
            else:
                df["funding_rate_avg_14d"] = np.nan
        except Exception as e:
            print(f"[BDE euphoria] Funding rate unavailable ({e}) — funding_rate_vote will be None.")
            df["funding_rate_avg_14d"] = np.nan

        # ── v6: ETH/BTC alt season (mirror of the buy-side dominance proxy) ────────
        try:
            eth_df = load_eth()
            rs_df = calc_eth_btc_relative_strength(close, eth_df["Close"])
            df["eth_btc_ratio"] = rs_df["eth_btc_ratio"].reindex(df.index)
            df["eth_btc_change_45d"] = rs_df["rs_change_45d"].reindex(df.index)
            df["alt_season"] = rs_df["alt_season"].reindex(df.index)
        except Exception as e:
            print(f"[BDE euphoria] ETH/BTC relative strength unavailable ({e}) — alt_season_vote will be None.")
            df["eth_btc_ratio"] = np.nan
            df["eth_btc_change_45d"] = np.nan
            df["alt_season"] = None

        # ── Cycle-relative peak tracking (walk-forward, per halving cycle) ────
        # For each date, track the rolling maximum of price and each euphoria
        # indicator since the start of the current halving cycle. Resets on each
        # new halving. Enables the cycle-divergence vote (modern double-top pattern).
        from engines.cycle import HALVINGS
        cp_ath   = {}   # halving → rolling max price
        cp_z     = {}   # halving → rolling max power_law_z
        cp_ext   = {}   # halving → rolling max extension_200dma
        cp_rsi   = {}   # halving → rolling max weekly_rsi
        cp_ratio = {}   # halving → rolling max realized_ratio

        cycle_ath_col   = np.full(len(df), np.nan)
        cycle_peak_z    = np.full(len(df), np.nan)
        cycle_peak_ext  = np.full(len(df), np.nan)
        cycle_peak_rsi  = np.full(len(df), np.nan)
        cycle_peak_ratio= np.full(len(df), np.nan)

        for i, date_i in enumerate(df.index):
            past = [h for h in HALVINGS if h <= date_i]
            if not past:
                continue
            h = past[-1]
            price = float(df["close"].iloc[i])
            z     = float(df["power_law_z"].iloc[i]) if not pd.isna(df["power_law_z"].iloc[i]) else 0.0
            ext_v = float(df["extension_200dma"].iloc[i])
            rsi_v = float(df["weekly_rsi"].iloc[i])
            rat_v = float(df["realized_ratio"].iloc[i])

            cp_ath[h]   = max(cp_ath.get(h, 0.0),   price)
            cp_z[h]     = max(cp_z.get(h, -99.0),    z)
            cp_ext[h]   = max(cp_ext.get(h, 0.0),    ext_v)
            cp_rsi[h]   = max(cp_rsi.get(h, 0.0),    rsi_v)
            cp_ratio[h] = max(cp_ratio.get(h, 0.0),  rat_v)

            cycle_ath_col[i]    = cp_ath[h]
            cycle_peak_z[i]     = cp_z[h]
            cycle_peak_ext[i]   = cp_ext[h]
            cycle_peak_rsi[i]   = cp_rsi[h]
            cycle_peak_ratio[i] = cp_ratio[h]

        df["cycle_ath"]        = cycle_ath_col
        df["cycle_peak_z"]     = cycle_peak_z
        df["cycle_peak_ext"]   = cycle_peak_ext
        df["cycle_peak_rsi"]   = cycle_peak_rsi
        df["cycle_peak_ratio"] = cycle_peak_ratio

        # ── Hysteresis: smooth the price_near_cycle_ath condition ─────────────
        # A 5-day rolling max on the raw proximity boolean prevents the signal
        # from toggling on/off as price oscillates around the 10% ATH buffer.
        # Once price is within 10% of cycle ATH on any of the last 5 days,
        # the proximity condition remains True — eliminating the 6x flicker
        # observed in the Oct 2021 sell window.
        price_near_raw = (df["close"] / df["cycle_ath"]) >= (1 - CYCLE_DIVERGENCE_ATH_BUFFER)
        df["price_near_cycle_ath_smooth"] = (
            price_near_raw
            .rolling(5, min_periods=1)
            .max()
            .astype(bool)
        )

        self._df = df
        return self

    def evaluate(self, date: pd.Timestamp | None = None) -> EuphoriaResult:
        if self._df is None:
            raise RuntimeError("Call fit() before evaluate().")

        df = self._df
        if date is None:
            row = df.iloc[-1]
            date = df.index[-1]
        else:
            row = df.loc[date]

        def _f(v): return float(v) if not pd.isna(v) else 0.0

        close = _f(row["close"])
        power_z = _f(row["power_law_z"])
        ext = _f(row["extension_200dma"])
        w_rsi = _f(row["weekly_rsi"])
        real_px = _f(row["realized_price"])
        real_ratio = _f(row["realized_ratio"])
        dma_111 = _f(row["dma_111"])    # v3: renamed from dma_150 (was incorrectly named)
        wma_350 = _f(row["dma_350"])
        pi = bool(row["pi_cycle_fired"]) if not pd.isna(row["pi_cycle_fired"]) else False

        fng_raw = row.get("fng_value")
        fng_val = int(fng_raw) if fng_raw is not None and not pd.isna(fng_raw) else None
        fng_vote = (fng_val >= FNG_EXTREME_GREED) if fng_val is not None else None

        # ── v6: Funding rate vote — sustained strongly-positive funding ────────
        funding_raw = row.get("funding_rate_avg_14d")
        funding_avg = float(funding_raw) if funding_raw is not None and not pd.isna(funding_raw) else None
        funding_vote = (funding_avg > FUNDING_EXTREME_POSITIVE) if funding_avg is not None else None

        # ── v6: ETH/BTC alt-season vote ─────────────────────────────────────────
        alt_raw = row.get("eth_btc_change_45d")
        eth_btc_chg = float(alt_raw) if alt_raw is not None and not pd.isna(alt_raw) else None
        alt_season_raw = row.get("alt_season")
        alt_season_vote = bool(alt_season_raw) if alt_season_raw is not None and not pd.isna(alt_season_raw) else None

        # Days since most recent halving
        from engines.cycle import HALVINGS
        past = [h for h in HALVINGS if h <= date]
        last_halving = past[-1] if past else HALVINGS[0]
        days_since_halving = (date - last_halving).days

        # ── Cycle-divergence vote ─────────────────────────────────────────────
        c_ath   = _f(row.get("cycle_ath",   close))
        c_pk_z  = _f(row.get("cycle_peak_z",    max(power_z, 0.01)))
        c_pk_ext= _f(row.get("cycle_peak_ext",   max(ext, 0.01)))
        c_pk_rsi= _f(row.get("cycle_peak_rsi",   max(w_rsi, 1.0)))
        c_pk_rat= _f(row.get("cycle_peak_ratio",  max(real_ratio, 0.01)))

        # Use 5-day smoothed proximity (hysteresis) — prevents daily flickering
        # when price oscillates around the ATH buffer boundary.
        smooth_col = row.get("price_near_cycle_ath_smooth")
        if smooth_col is not None and not pd.isna(smooth_col):
            price_near_cycle_ath = bool(smooth_col)
        else:
            price_near_cycle_ath = (close >= c_ath * (1 - CYCLE_DIVERGENCE_ATH_BUFFER))

        D = CYCLE_DIVERGENCE_INDICATOR_THRESHOLD
        below_count = sum([
            c_pk_z   > 0.3  and power_z   < c_pk_z   * (1 - D),
            c_pk_ext > 0.1  and ext        < c_pk_ext * (1 - D),
            c_pk_rsi > 50.0 and w_rsi      < c_pk_rsi * (1 - D),
            c_pk_rat > 1.2  and real_ratio < c_pk_rat * (1 - D),
        ])
        cycle_divergence_vote = price_near_cycle_ath and below_count >= CYCLE_DIVERGENCE_MIN_COUNT

        return EuphoriaResult(
            date=date,
            close=close,
            power_law_vote=power_z > POWER_LAW_Z_EXPENSIVE,
            extension_200dma_vote=ext > PRICE_200DMA_EXTENSION_THRESHOLD,
            weekly_rsi_vote=w_rsi > WEEKLY_RSI_OVERBOUGHT,
            realized_ratio_vote=real_ratio > REALIZED_PRICE_RATIO_EXPENSIVE,
            pi_cycle_vote=pi,
            fng_vote=fng_vote,
            cycle_divergence_vote=cycle_divergence_vote,
            funding_rate_vote=funding_vote,
            alt_season_vote=alt_season_vote,
            days_since_halving=days_since_halving,
            power_law_z=power_z,
            extension_200dma_pct=ext,
            weekly_rsi=w_rsi,
            realized_price_proxy=real_px,
            realized_ratio=real_ratio,
            dma_111=dma_111,
            funding_rate_avg_14d=funding_avg,
            eth_btc_change_45d=eth_btc_chg,
            wma_350_approx=wma_350,
            cycle_ath=c_ath,
            cycle_divergence_count=below_count,
            price_near_cycle_ath=price_near_cycle_ath,
            cycle_peak_z=c_pk_z,
            cycle_peak_ext=c_pk_ext,
            cycle_peak_rsi=c_pk_rsi,
            cycle_peak_ratio=c_pk_rat,
        )

    def evaluate_range(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        df = self._df.loc[start:end]
        records = []
        for date in df.index:
            r = self.evaluate(date)
            records.append({
                "date": date,
                "state": r.state,
                "votes_yes": r.votes_yes,
                "power_law_vote": r.power_law_vote,
                "extension_vote": r.extension_200dma_vote,
                "weekly_rsi_vote": r.weekly_rsi_vote,
                "realized_ratio_vote": r.realized_ratio_vote,
                "pi_cycle_vote": r.pi_cycle_vote,
                "funding_rate_vote": r.funding_rate_vote,
                "alt_season_vote": r.alt_season_vote,
                "power_law_z": r.power_law_z,
                "weekly_rsi": r.weekly_rsi,
                "realized_ratio": r.realized_ratio,
                "close": r.close,
            })
        return pd.DataFrame(records).set_index("date")

    def find_historical_sell_signals(
        self, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
    ) -> pd.DataFrame:
        """
        Find all dates where state was REDUCE or SELL.
        Deduplicates to one signal per 180-day episode (same as buy side).
        Returns DataFrame of signal dates with context.
        """
        df = self._df
        if start:
            df = df[df.index >= start]
        if end:
            df = df[df.index <= end]

        results = self.evaluate_range(
            df.index[0], df.index[-1]
        )
        actionable = results[results["state"].isin(["REDUCE", "SELL"])]

        if len(actionable) == 0:
            return pd.DataFrame()

        # Deduplicate: keep first signal in each 180-day episode
        independent = [actionable.index[0]]
        for d in actionable.index[1:]:
            if (d - independent[-1]).days >= 180:
                independent.append(d)

        return results.loc[independent]
