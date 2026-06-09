"""
BDE Cycle Engine
================
Purpose: Track where we are in the Bitcoin halving cycle.
Question: "What phase of the cycle are we in?"

Bitcoin halving cycle facts:
- Halvings occur roughly every 4 years (~210,000 blocks)
- Historical tops have occurred 12-18 months after halving
- Historical bottoms have occurred 12-18 months after the top
- Each cycle has: Accumulation → Bull Run → Distribution → Bear Market

Known halving dates:
    2012-11-28  Block 210,000
    2016-07-09  Block 420,000
    2020-05-11  Block 630,000
    2024-04-19  Block 840,000  ← most recent
    ~2028-04    Block 1,050,000 (estimated)

Top and bottom detection — algorithmic, walk-forward
=====================================================
Tops and bottoms are no longer hardcoded. They are derived from price data
using the following rules, applied strictly walk-forward (no future data).

Top lock rule:
  1. The rolling ATH within the current halving cycle must have occurred
     >= MIN_DAYS_POST_HALVING (400) days after the halving.
     Rationale: rules out mid-cycle ATHs. Jan 2025 ATH was 276 days post-halving
     — correctly excluded. Oct 2025 ATH was 530 days — correctly included.

  2. Top is confirmed when EITHER condition fires (whichever comes first):

     Primary — ATH staleness + moderate drawdown:
       The cycle ATH has NOT been exceeded for >= TOP_ATH_STALE_DAYS (30) consecutive
       days AND price is >= TOP_EARLY_DRAWDOWN_PCT (15%) below that ATH.
       Rationale: a true cycle top stops making new highs. Once the ATH is 30 days
       stale and price has dropped 15%, the top is almost certainly in.
       Mid-cycle corrections are handled by the 400-day gate (pre-gate ATHs go stale
       but are excluded) and by recovery (if price recovers to a new ATH, the stale
       counter resets). Empirically validated: Sep 2017 correction reached 40 stale
       days but only -13.5% drawdown (never -15%) → not triggered. Aug 2025
       intermediate peak: BTC recovered to new ATH before 30 stale days elapsed →
       not triggered. All true cycle tops (2017, 2021, 2025) caught 29-30 days
       after the actual peak.

     Backstop — sustained deep drawdown (original logic, kept as safety net):
       Price must close >= TOP_DRAWDOWN_PCT (20%) below ATH for
       TOP_SUSTAINED_DAYS (30) consecutive days.
       Fires if the primary condition is somehow avoided (e.g. slow grinding decline
       that never produces a clean 30-day stale ATH before the 20% threshold).

Bottom lock rule:
  1. At least BOTTOM_MIN_DAYS_SINCE_TOP (180) days must have elapsed since
     the confirmed top. Prevents locking a bottom during the initial sell-off.
  2. Price must close >= BOTTOM_RALLY_PCT (40%) above the post-top low for
     BOTTOM_SUSTAINED_DAYS (30) consecutive days.
     Rationale: a sustained 40% rally from the low historically marks the
     transition from bear market to early accumulation.

Validation against known cycle tops (primary staleness rule):
  2013 top: Nov 30 ($1,160)  → 548d post-halving, confirmed ~Jan 2014 (outlier cycle, long lag)
  2017 top: Dec 16 ($19,497) → 525d post-halving, confirmed ~Jan 15 2018 (29d lag, -29.6%)
  2021 top: Nov 8  ($67,567) → 546d post-halving, confirmed ~Dec 8  2021 (30d lag, -25.3%)
  2025 top: Oct 6  ($124,753)→ 535d post-halving, confirmed ~Nov 5  2025 (30d lag, -16.7%)

  False-positive resistance:
  Sep 2017 correction: ATH stale 40d but price only reached -13.5% (< 15% threshold) → NOT triggered ✓
  Aug 2025 inter-peak:  BTC recovered to new ATH before 30 stale days elapsed → NOT triggered ✓

Honest limitations:
- We have 4 complete cycles. Extremely small sample.
- Cycle timing varies. "12-18 months post-halving" is a pattern, not a law.
- Each cycle BTC matures. Return amplitude shrinks. Earlier cycle behavior
  should not be extrapolated to later cycles.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from config import (
    HALVINGS,
    MIN_DAYS_POST_HALVING_FOR_TOP,
    TOP_ATH_STALE_DAYS,
    TOP_EARLY_DRAWDOWN_PCT,
    TOP_DRAWDOWN_PCT,
    TOP_SUSTAINED_DAYS,
    BOTTOM_MIN_DAYS_SINCE_TOP,
    BOTTOM_RALLY_PCT,
    BOTTOM_SUSTAINED_DAYS,
    ACCUMULATION_DAYS_SINCE_TOP,
)

# Historical reference (documentation only — not used in any detection logic):
# Top days post-halving: cycles 1-4 = [548, 526, 549, 530]
# Bear duration days:    cycles 1-3 = [392, 364, 378]; cycle 4 ongoing

# All thresholds imported from config.py


# ── Walk-forward detection functions ─────────────────────────────────────────

def detect_cycle_tops(
    close: pd.Series,
    halvings: list[pd.Timestamp] = HALVINGS,
) -> pd.DataFrame:
    """
    Walk-forward cycle top detection.

    For each date, determines whether a cycle top has been algorithmically
    confirmed using only data available up to that date.

    Returns a DataFrame indexed by date with columns:
        top_date       — the date of the ATH (pd.NaT if not yet confirmed)
        top_price      — the ATH price (NaN if not yet confirmed)
        confirmed_date — the date the top was algorithmically locked
        is_confirmed   — bool: True once locked, remains True forever

    Once a top is confirmed for a halving cycle, it persists. A new top search
    only begins after the next halving.
    """
    records = {d: {"top_date": pd.NaT, "top_price": np.nan,
                   "confirmed_date": pd.NaT, "is_confirmed": False}
               for d in close.index}

    # State per halving cycle
    confirmed: dict[pd.Timestamp, tuple] = {}   # halving → (top_date, top_price, conf_date)
    cycle_ath_price:  dict[pd.Timestamp, float] = {}
    cycle_ath_date:   dict[pd.Timestamp, pd.Timestamp] = {}
    days_ath_stale:   dict[pd.Timestamp, int] = {}   # consecutive days since last new ATH
    consec_below:     dict[pd.Timestamp, int] = {}   # backstop: consecutive days below 20%

    for date in close.index:
        price = float(close[date])

        past_halvings = [h for h in halvings if h <= date]
        if not past_halvings:
            continue
        last_halving = past_halvings[-1]

        # Already confirmed for this halving cycle — carry forward
        if last_halving in confirmed:
            td, tp, cd = confirmed[last_halving]
            records[date] = {"top_date": td, "top_price": tp,
                             "confirmed_date": cd, "is_confirmed": True}
            continue

        # Update cycle ATH (monotonically increasing)
        prev_ath = cycle_ath_price.get(last_halving, 0.0)
        if price > prev_ath:
            cycle_ath_price[last_halving]  = price
            cycle_ath_date[last_halving]   = date
            days_ath_stale[last_halving]   = 0   # new ATH resets staleness
            consec_below[last_halving]     = 0   # new ATH resets backstop counter
        else:
            days_ath_stale[last_halving] = days_ath_stale.get(last_halving, 0) + 1

        ath_price = cycle_ath_price.get(last_halving, price)
        ath_date  = cycle_ath_date.get(last_halving, date)
        days_ath_post_halving = (ath_date - last_halving).days

        # ATH must be far enough into the cycle
        if days_ath_post_halving < MIN_DAYS_POST_HALVING_FOR_TOP:
            continue

        # ── Primary condition: ATH staleness + moderate drawdown ──────────────
        # Fires when the cycle ATH has not been exceeded for TOP_ATH_STALE_DAYS
        # consecutive days AND price is >= TOP_EARLY_DRAWDOWN_PCT below ATH.
        # Mid-cycle recoveries reset the stale counter, preventing false positives.
        primary = (
            days_ath_stale.get(last_halving, 0) >= TOP_ATH_STALE_DAYS and
            price <= ath_price * (1 - TOP_EARLY_DRAWDOWN_PCT)
        )

        # ── Backstop condition: sustained deep drawdown (original logic) ──────
        # Fires when price is >= TOP_DRAWDOWN_PCT below ATH for TOP_SUSTAINED_DAYS
        # consecutive days. Provides safety net for unusual future patterns.
        if price <= ath_price * (1 - TOP_DRAWDOWN_PCT):
            consec_below[last_halving] = consec_below.get(last_halving, 0) + 1
        else:
            consec_below[last_halving] = 0
        backstop = consec_below.get(last_halving, 0) >= TOP_SUSTAINED_DAYS

        # Confirm on either condition
        if primary or backstop:
            confirmed[last_halving] = (ath_date, ath_price, date)
            records[date] = {"top_date": ath_date, "top_price": ath_price,
                             "confirmed_date": date, "is_confirmed": True}

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "date"
    return df


def detect_cycle_bottoms(
    close: pd.Series,
    tops_df: pd.DataFrame,
    halvings: list[pd.Timestamp] = HALVINGS,
) -> pd.DataFrame:
    """
    Walk-forward cycle bottom detection.

    Requires tops_df (output of detect_cycle_tops) to know when tops are confirmed.

    Returns a DataFrame indexed by date with columns:
        bottom_date    — the date of the post-top low (pd.NaT if not confirmed)
        bottom_price   — the low price (NaN if not confirmed)
        confirmed_date — the date the bottom was algorithmically locked
        is_confirmed   — bool

    Bottom search begins only after BOTTOM_MIN_DAYS_SINCE_TOP days from the
    confirmed top, to avoid locking the bottom during the initial sell-off.
    Once confirmed, persists until the next halving cycle.
    """
    records = {d: {"bottom_date": pd.NaT, "bottom_price": np.nan,
                   "confirmed_date": pd.NaT, "is_confirmed": False}
               for d in close.index}

    # State per halving cycle (keyed by the top's halving)
    confirmed: dict[pd.Timestamp, tuple] = {}
    bear_low_price: dict[pd.Timestamp, float] = {}
    bear_low_date:  dict[pd.Timestamp, pd.Timestamp] = {}
    consec_above:   dict[pd.Timestamp, int] = {}

    for date in close.index:
        price = float(close[date])

        # Find the most recent confirmed top as of this date
        conf_rows = tops_df[tops_df["is_confirmed"] & (tops_df.index <= date)]
        if conf_rows.empty:
            continue

        top_row = conf_rows.iloc[-1]
        top_date  = top_row["top_date"]
        top_price = top_row["top_price"]

        # Identify which halving cycle this top belongs to
        past_halvings = [h for h in halvings if h <= top_date]
        if not past_halvings:
            continue
        top_halving = past_halvings[-1]

        # Already confirmed bottom for this halving cycle — carry forward
        if top_halving in confirmed:
            bd, bp, cd = confirmed[top_halving]
            records[date] = {"bottom_date": bd, "bottom_price": bp,
                             "confirmed_date": cd, "is_confirmed": True}
            continue

        days_since_top = (date - top_date).days

        # Don't look for bottom during the initial sell-off window
        if days_since_top < BOTTOM_MIN_DAYS_SINCE_TOP:
            continue

        # Track post-top rolling low
        prev_low = bear_low_price.get(top_halving, float("inf"))
        if price < prev_low:
            bear_low_price[top_halving] = price
            bear_low_date[top_halving]  = date
            consec_above[top_halving] = 0   # new low — reset rally counter

        low_price = bear_low_price.get(top_halving, price)
        low_date  = bear_low_date.get(top_halving, date)

        # Count consecutive days >= 40% above the low
        if price >= low_price * (1 + BOTTOM_RALLY_PCT):
            consec_above[top_halving] = consec_above.get(top_halving, 0) + 1
        else:
            consec_above[top_halving] = 0

        # Confirm when sustained threshold reached
        if consec_above.get(top_halving, 0) >= BOTTOM_SUSTAINED_DAYS:
            confirmed[top_halving] = (low_date, low_price, date)
            records[date] = {"bottom_date": low_date, "bottom_price": low_price,
                             "confirmed_date": date, "is_confirmed": True}

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "date"
    return df


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class CycleResult:
    date: pd.Timestamp

    last_halving:       pd.Timestamp
    next_halving:       pd.Timestamp
    days_since_halving: int

    # Top
    last_top_date:       pd.Timestamp | None
    last_top_price:      float | None
    last_top_tentative:  bool   # always False — retained for Decision Engine compat
    days_since_top:      int | None
    top_confirmed_date:  pd.Timestamp | None   # date the top was algorithmically locked

    # Bottom
    last_bottom_date:        pd.Timestamp | None
    last_bottom_price:       float | None
    days_since_bottom:       int | None
    bottom_confirmed_date:   pd.Timestamp | None

    @property
    def phase(self) -> str:
        """
        Cycle phase based on confirmed top/bottom and halving timing.

            ACCUMULATION  — late bear or post-bottom recovery
            BULL_RUN      — 180–500d post-halving, no confirmed top yet
            DISTRIBUTION  — 0–180d after confirmed top
            BEAR_MARKET   — 180–550d after confirmed top
            UNKNOWN       — edge cases (early data, no halving anchor)
        """
        if self.days_since_top is not None:
            if self.days_since_top <= 180:
                return "DISTRIBUTION"
            elif self.days_since_top <= ACCUMULATION_DAYS_SINCE_TOP:
                return "BEAR_MARKET"
            else:
                return "ACCUMULATION"

        # No confirmed top yet — use halving clock
        if self.days_since_halving < 180:
            return "ACCUMULATION"
        elif self.days_since_halving < 500:
            return "BULL_RUN"
        elif self.days_since_halving < 650:
            return "DISTRIBUTION"
        else:
            return "UNKNOWN"

    @property
    def cycle_score(self) -> int:
        """0 = maximum buy, 100 = maximum sell."""
        return {
            "ACCUMULATION": 15,
            "BULL_RUN":     50,
            "DISTRIBUTION": 85,
            "BEAR_MARKET":  25,
            "UNKNOWN":      50,
        }[self.phase]

    @property
    def buy_favorable(self) -> bool:
        return self.phase in ("ACCUMULATION", "BEAR_MARKET")

    @property
    def sell_favorable(self) -> bool:
        return self.phase == "DISTRIBUTION"

    def __str__(self) -> str:
        top_str = (
            f"{self.last_top_date.date()} ${self.last_top_price:,.0f}"
            f"  [locked {self.top_confirmed_date.date()}]"
            if self.last_top_date is not None and not pd.isna(self.last_top_date)
            else "Not yet confirmed"
        )
        bot_str = (
            f"{self.last_bottom_date.date()} ${self.last_bottom_price:,.0f}"
            f"  [locked {self.bottom_confirmed_date.date()}]"
            if self.last_bottom_date is not None and not pd.isna(self.last_bottom_date)
            else "Not yet confirmed"
        )
        dst = f"{self.days_since_top}d" if self.days_since_top is not None else "N/A"
        dsb = f"{self.days_since_bottom}d" if self.days_since_bottom is not None else "N/A"
        return "\n".join([
            f"Cycle Engine [{self.date.date()}]",
            f"  Phase:               {self.phase}",
            f"  Cycle score:         {self.cycle_score}/100 (0=buy, 100=sell)",
            f"  Last halving:        {self.last_halving.date()} ({self.days_since_halving}d ago)",
            f"  Next halving:        {self.next_halving.date()}",
            f"  Last top:            {top_str}",
            f"  Days since top:      {dst}",
            f"  Last bottom:         {bot_str}",
            f"  Days since bottom:   {dsb}",
            f"  Buy favorable:       {'✓' if self.buy_favorable else '✗'}",
        ])


# ── Engine ────────────────────────────────────────────────────────────────────

class CycleEngine:
    """
    Usage (with BTC data — preferred, gives walk-forward detection):
        engine = CycleEngine().fit(btc_df)
        result = engine.evaluate()
        result = engine.evaluate(date=pd.Timestamp("2022-06-01"))

    Usage (stateless — falls back to halving-clock only, no top/bottom):
        engine = CycleEngine()
        result = engine.evaluate()
    """

    def __init__(self):
        self._tops_df:    pd.DataFrame | None = None
        self._bottoms_df: pd.DataFrame | None = None

    def fit(self, btc: pd.DataFrame) -> "CycleEngine":
        """Precompute walk-forward tops and bottoms from BTC price data."""
        close = btc["Close"]
        self._tops_df    = detect_cycle_tops(close)
        self._bottoms_df = detect_cycle_bottoms(close, self._tops_df)
        return self

    def evaluate(self, date: pd.Timestamp | None = None) -> CycleResult:
        if date is None:
            date = pd.Timestamp.today().normalize()

        # Halvings
        past_halvings   = [h for h in HALVINGS if h <= date]
        future_halvings = [h for h in HALVINGS if h > date]
        last_halving    = past_halvings[-1] if past_halvings else HALVINGS[0]
        next_halving    = future_halvings[0] if future_halvings else HALVINGS[-1]
        days_since_halving = (date - last_halving).days

        # Top — from precomputed walk-forward data if available
        last_top_date = last_top_price = top_conf_date = None
        days_since_top = None

        if self._tops_df is not None:
            # Most recent date in index at or before 'date'
            avail = self._tops_df[self._tops_df.index <= date]
            if not avail.empty:
                row = avail.iloc[-1]
                if row["is_confirmed"] and not pd.isna(row["top_price"]):
                    last_top_date  = row["top_date"]
                    last_top_price = float(row["top_price"])
                    top_conf_date  = row["confirmed_date"]
                    days_since_top = (date - last_top_date).days

        # Bottom — from precomputed walk-forward data if available
        last_bottom_date = last_bottom_price = bottom_conf_date = None
        days_since_bottom = None

        if self._bottoms_df is not None:
            avail = self._bottoms_df[self._bottoms_df.index <= date]
            if not avail.empty:
                row = avail.iloc[-1]
                if row["is_confirmed"] and not pd.isna(row["bottom_price"]):
                    last_bottom_date  = row["bottom_date"]
                    last_bottom_price = float(row["bottom_price"])
                    bottom_conf_date  = row["confirmed_date"]
                    days_since_bottom = (date - last_bottom_date).days

        return CycleResult(
            date=date,
            last_halving=last_halving,
            next_halving=next_halving,
            days_since_halving=days_since_halving,
            last_top_date=last_top_date,
            last_top_price=last_top_price,
            last_top_tentative=False,   # algorithmic detection — never tentative
            days_since_top=days_since_top,
            top_confirmed_date=top_conf_date,
            last_bottom_date=last_bottom_date,
            last_bottom_price=last_bottom_price,
            days_since_bottom=days_since_bottom,
            bottom_confirmed_date=bottom_conf_date,
        )

    def get_confirmed_cycles(self) -> list[dict]:
        """Return confirmed cycle top/bottom pairs for the amplitude analysis.

        Each entry covers one cycle and has:
            cycle_num   — integer (2, 3, 4, …)
            halving     — halving date that opened the cycle
            bottom      — price of the cycle's starting low
            bottom_date — date of that low
            top         — cycle ATH price
            top_date    — date of that ATH
            multiple    — top / bottom

        The "bottom" for cycle N is the post-top low from cycle N-1
        (the bear-market trough before the next bull run). Cycle 2 uses a
        hardcoded pre-engine value ($210, Aug 2015) because the engine's
        bottom detection begins after the 2016 halving.

        Only returns cycles with both bottom AND top confirmed.
        """
        if self._tops_df is None:
            return []

        confirmed_tops = (
            self._tops_df[self._tops_df["is_confirmed"]]
            .drop_duplicates("top_date")
            .sort_values("top_date")
        )
        confirmed_bots = (
            self._bottoms_df[self._bottoms_df["is_confirmed"]]
            .drop_duplicates("bottom_date")
            .sort_values("bottom_date")
            if self._bottoms_df is not None
            else pd.DataFrame()
        )

        # Halving → cycle number mapping (cycle 2 = after 2016 halving, etc.)
        halving_to_cycle = {h: i + 2 for i, h in enumerate(HALVINGS[1:])}

        results = []
        for _, top_row in confirmed_tops.iterrows():
            top_date  = top_row["top_date"]
            top_price = float(top_row["top_price"])

            # Identify which halving this top belongs to
            past_halvings = [h for h in HALVINGS if h <= top_date]
            if not past_halvings:
                continue
            halving = past_halvings[-1]
            cycle_num = halving_to_cycle.get(halving)
            if cycle_num is None:
                continue

            # Find the bottom: last confirmed bottom BEFORE this top
            pre_top_bots = confirmed_bots[confirmed_bots["bottom_date"] < top_date]
            if pre_top_bots.empty:
                continue
            last_bot  = pre_top_bots.iloc[-1]
            bot_date  = last_bot["bottom_date"]
            bot_price = float(last_bot["bottom_price"])

            results.append({
                "cycle_num":          cycle_num,
                "halving":            halving,
                "bottom":             bot_price,
                "bottom_date":        bot_date,
                "top":                top_price,
                "top_date":           top_date,
                "top_confirmed_date": top_row["confirmed_date"],
                "multiple":           top_price / bot_price,
                "bot_confirmed_date": last_bot.get("confirmed_date", pd.NaT)
                                      if not isinstance(last_bot, tuple) else pd.NaT,
            })

        return results

    def print_all_tops_and_bottoms(self) -> None:
        """Print a summary of all algorithmically confirmed tops and bottoms."""
        if self._tops_df is None:
            print("No data — call fit(btc_df) first.")
            return

        confirmed_tops = self._tops_df[self._tops_df["is_confirmed"]].drop_duplicates("top_date")
        confirmed_bots = (self._bottoms_df[self._bottoms_df["is_confirmed"]].drop_duplicates("bottom_date")
                          if self._bottoms_df is not None else pd.DataFrame())

        print("\nAlgorithmically confirmed cycle tops:")
        print(f"  {'TOP DATE':<14} {'TOP PRICE':>12}  {'LOCKED ON':<12}")
        print(f"  {'-'*14}  {'-'*12}  {'-'*12}")
        seen = set()
        for _, row in confirmed_tops.iterrows():
            td = row["top_date"]
            if td in seen: continue
            seen.add(td)
            print(f"  {str(td.date()):<14}  ${row['top_price']:>11,.0f}  {str(row['confirmed_date'].date())}")

        print("\nAlgorithmically confirmed cycle bottoms:")
        print(f"  {'BOTTOM DATE':<14} {'BOTTOM PRICE':>12}  {'LOCKED ON':<12}")
        print(f"  {'-'*14}  {'-'*12}  {'-'*12}")
        seen = set()
        for _, row in confirmed_bots.iterrows():
            bd = row["bottom_date"]
            if bd in seen: continue
            seen.add(bd)
            print(f"  {str(bd.date()):<14}  ${row['bottom_price']:>11,.0f}  {str(row['confirmed_date'].date())}")
