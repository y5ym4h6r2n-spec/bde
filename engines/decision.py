"""
BDE Decision Engine
===================
Purpose: Combine all engines into a single, auditable decision.
Question: "What should we do today?"

Output states (simplified):
    WAIT   — no signal, do nothing
    BUY    — deploy capital (bear market bottom confirmed)
    SELL   — exit position (cycle top confirmed)

State machine:
    FLAT  → BUY fires  → LONG
    LONG  → SELL fires → FLAT
    FLAT  → SELL fires → ignored (can't sell what you don't own)
    LONG  → BUY fires  → ignored (already in position)

Position state is passed in as a parameter — derived from signal_history.py,
which reconstructs it deterministically from the walk-forward simulation.

═══════════════════════════════════════════════════════════════
BUY logic

  Base: Opportunity STRONG+ AND Confirmation DEVELOPING+
  Cycle gates (prevent mid-cycle entries):
    BULL_RUN phase              → suppress (not a bottom)
    DISTRIBUTION phase (0–180d since ATH) → suppress
    BEAR_MARKET, <365d since ATH → suppress (too early)
      └─ Emergency override: if EXCEPTIONAL + RP_dur≥180 + PL_Z<-1.3
         + DEVELOPING+ + days≥270 → allow BUY_ALERT (informational only)
    BEAR_MARKET, ≥365d since ATH → require EXCEPTIONAL opp
    ACCUMULATION (>550d since ATH) → base BUY criteria apply
      (phase transitions from BEAR_MARKET to ACCUMULATION at 550d —
       the BEAR_MARKET gate no longer fires, simpler base criteria take over)

  Euphoria SELL (4+ overvaluation signals) → suppress BUY

═══════════════════════════════════════════════════════════════
SELL logic

  Euphoria state = SELL (4+ signals) AND cycle phase = DISTRIBUTION
  OR Euphoria REDUCE + Pi Cycle fired + cycle DISTRIBUTION

  The Fragility engine is NO LONGER a hard suppressor.
  Hostile macro conditions at bear market bottoms are expected and
  do not invalidate the opportunity — they often confirm it.
  Fragility is displayed for context only.

═══════════════════════════════════════════════════════════════
SELL WINDOW

  The sell evaluation is active for days 400–850 post-halving.
  If the window expires (>850 days) while position is LONG and no top
  has been confirmed, a sell_window_expired warning is set in the result.
  This prevents silent failure where the system simply stops watching
  for exits without telling the user. (v3 fix)

v3 changes:
  - Removed dead code: last_top_tentative is always False (algorithmic
    detection has no tentative path). The tentative branch in BUY logic
    was unreachable and has been removed to avoid confusion.
  - Added sell_window_expired flag and explicit warning when LONG position
    passes day 850 post-halving without a confirmed top.

v6 changes:
  - EXCEPTIONAL step-down: BEAR_MARKET (>=365d since top) now accepts a
    STRONG opportunity once BEAR_MARKET_STRONG_STEPDOWN_DAYS (450d) has
    passed, instead of requiring EXCEPTIONAL all the way to day 550
    (where ACCUMULATION phase's looser criteria take over anyway). Closes
    the day-365-to-550 EXCEPTIONAL-only cliff identified in the June 2026
    stress-test report.
  - Fragility-as-confirmation-booster: within BEAR_MARKET, a STRONG
    opportunity combined with a FRAGILE fragility read (2+/3 hostile macro
    conditions) is treated as EXCEPTIONAL-equivalent, independent of the
    step-down day count. Neither v6 change touches the emergency override's
    stricter Power Law Z<-1.3 condition — both are new paths into the
    *standard* BEAR_MARKET gate only.
"""

from __future__ import annotations
import pandas as pd
from dataclasses import dataclass, field
from engines.opportunity import OpportunityResult
from engines.confirmation import ConfirmationResult
from engines.fragility import FragilityResult
from engines.environment import EnvironmentResult
from engines.euphoria import EuphoriaResult
from engines.cycle import CycleResult
from config import (
    BUY_MIN_OPP_SCORE,
    BUY_MIN_CONF_SCORE,
    SELL_WINDOW_OPEN,
    SELL_WINDOW_CLOSE,
    SELL_COND_B_PRICE_BELOW_HIGH,
    SELL_COND_C_PRICE_NEAR_HIGH,
    EMERGENCY_MIN_DAYS_SINCE_TOP,
    EMERGENCY_MIN_RP_DURATION_DAYS,
    EMERGENCY_MAX_POWER_LAW_Z,
    BEAR_MARKET_BUY_MIN_DAYS,
    BEAR_MARKET_STRONG_STEPDOWN_DAYS,
)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class DecisionResult:
    date: pd.Timestamp
    close: float

    opportunity:  OpportunityResult
    confirmation: ConfirmationResult
    fragility:    FragilityResult
    environment:  EnvironmentResult
    euphoria:     EuphoriaResult | None = None
    cycle:        CycleResult   | None = None

    action:      str        = ""    # WAIT / BUY / BUY_ALERT / SELL
    suppressors: list[str]  = field(default_factory=list)
    position:    str        = "FLAT"   # FLAT / LONG

    # v3: True when LONG position is past day 850 post-halving without a
    # confirmed top. Surfaces a warning rather than failing silently.
    sell_window_expired: bool = False

    @property
    def is_actionable(self) -> bool:
        """True for position-changing actions only. BUY_ALERT is informational — not actionable."""
        return self.action in ("BUY", "SELL")

    def __str__(self) -> str:
        sep = "─" * 50
        lines = [
            sep,
            f"BDE DECISION [{self.date.date()}]  ${self.close:,.0f}",
            f"  Position: {self.position}",
            sep,
            f"  ACTION:  >>> {self.action} <<<",
        ]
        if self.sell_window_expired:
            lines.append("  ⚠ SELL WINDOW EXPIRED — manual review required")
        if self.suppressors:
            lines.append(f"  REASON: {' · '.join(self.suppressors)}")
        lines += ["", str(self.opportunity), "", str(self.confirmation),
                  "", str(self.fragility), "", str(self.environment)]
        if self.euphoria: lines += ["", str(self.euphoria)]
        if self.cycle:    lines += ["", str(self.cycle)]
        lines.append(sep)
        return "\n".join(lines)


# ── Engine ────────────────────────────────────────────────────────────────────

class DecisionEngine:

    def decide(
        self,
        opp:  OpportunityResult,
        conf: ConfirmationResult,
        frag: FragilityResult,
        env:  EnvironmentResult,
        euph: EuphoriaResult | None = None,
        cyc:  CycleResult   | None = None,
        position: str = "FLAT",   # "FLAT" or "LONG"
        entry_date: pd.Timestamp | None = None,   # v6.1: date the open LONG was entered
    ) -> DecisionResult:

        suppressors = []
        action = "WAIT"

        # ── Environment hard suppressor ───────────────────────────────────────
        if env.regime == "PANIC_DISLOCATION":
            suppressors.append("ENVIRONMENT=PANIC")
            return DecisionResult(
                date=opp.date, close=opp.close,
                opportunity=opp, confirmation=conf, fragility=frag,
                environment=env, euphoria=euph, cycle=cyc,
                action="WAIT", suppressors=suppressors, position=position,
            )

        # ── SELL evaluation (only when LONG) ──────────────────────────────────
        #
        # Three-condition sell — fires when in the timing window AND ANY of:
        #
        # Condition A — Algorithmically confirmed cycle top:
        #   The CycleEngine's walk-forward top detection has locked the top for
        #   this halving cycle. Immune to mid-cycle corrections because the
        #   400-day post-halving gate prevents dips at day 276 or 338 from
        #   ever being confirmed as cycle tops.
        #   Cost: fires 30 days after the actual top, ~15-25% below peak.
        #
        # Condition B — Euphoria SELL + price confirmation:
        #   Euphoria engine at SELL (4+ overvaluation signals) AND price ≥ 15%
        #   below the 90-day high. This catches sharp, euphoric tops early.
        #   Works for 2017-style single-top cycles. Calibrated on absolute thresholds
        #   that modern (2021+) maturing cycles no longer reach.
        #
        # Condition C — Cycle-indicator divergence (double-top detection):
        #   Price near cycle ATH (within 10%) while 3+ core euphoria indicators
        #   are 30%+ below their own cycle peak — the "quiet second top" pattern
        #   of maturing BTC cycles. Historically fires ~28 days BEFORE the actual
        #   top, ~10-15% below peak (better than conditions A and B).
        #   Empirical validation:
        #     2021: fired Oct 11 @ $57,485 (-14.9% vs top, 28d early) vs A: $50,505 (-25.3%)
        #     2025: fired Aug 27 @ $111,222 (-10.8% vs top, 40d early) vs A: $103,892 (-16.7%)
        #   Does NOT fire when FLAT (only evaluated when position == LONG).
        #
        # Timing window: 400-850 days post-halving.
        #   Lower bound 400: prevents firing during mid-cycle corrections.
        #     Tested 350 — caused a false SELL in Apr 2021 (local peak day 338,
        #     only 16d inside margin). Reverted. 400 is the empirically validated gate.
        #   Upper bound 850: extended buffer above the 526-549 day historical
        #     tops. If this window expires while LONG, sell_window_expired=True
        #     is set and a warning is displayed. (v3 fix: was silent in v2.)

        if position == "LONG":
            dsh = cyc.days_since_halving if cyc is not None else 0
            sell_phase = (SELL_WINDOW_OPEN <= dsh <= SELL_WINDOW_CLOSE)

            if sell_phase:
                high_90 = opp.high_90d
                pct_below_high = (opp.close / high_90 - 1) if high_90 > 0 else 0

                # Condition A: current cycle top algorithmically confirmed
                cond_a = False
                if cyc is not None and cyc.top_confirmed_date is not None:
                    if (cyc.last_top_date is not None and
                            cyc.last_top_date > cyc.last_halving and
                            # v6.1 fix: the confirmed top must come AFTER the
                            # entry. Without this, any BUY made inside the
                            # 400-850d sell window (e.g. an early bear entry)
                            # was sold the next day on the PREVIOUS cycle's top.
                            (entry_date is None or
                             cyc.last_top_date > pd.Timestamp(entry_date))):
                        cond_a = True

                # Condition B: Euphoria SELL + price confirmation (2017-style cycles)
                cond_b = (
                    euph is not None and
                    euph.state == "SELL" and
                    pct_below_high <= SELL_COND_B_PRICE_BELOW_HIGH
                )

                # Condition C: Cycle-indicator divergence (modern double-top)
                # Price near cycle ATH while 3+ indicators well below cycle peak.
                # Requires price still near recent high (not already in freefall).
                cond_c = (
                    euph is not None and
                    euph.cycle_divergence_vote and
                    pct_below_high >= SELL_COND_C_PRICE_NEAR_HIGH
                )

                if cond_a or cond_b or cond_c:
                    reason = []
                    if cond_a:
                        reason.append(
                            f"cycle top confirmed ({cyc.last_top_date.date()} "
                            f"${cyc.last_top_price:,.0f}, locked {cyc.top_confirmed_date.date()})"
                        )
                    if cond_b:
                        reason.append(
                            f"Euphoria=SELL + price {pct_below_high:.1%} below 90d high"
                        )
                    if cond_c:
                        reason.append(
                            f"cycle divergence: {euph.cycle_divergence_count}/4 indicators "
                            f"cooling from cycle peak, price {pct_below_high:.1%} of 90d high"
                        )
                    suppressors.append(
                        f"SELL: {dsh}d post-halving — {' & '.join(reason)}"
                    )
                    action = "SELL"
                else:
                    cond_a_str = (
                        f"top confirmed {cyc.top_confirmed_date.date()}" if cond_a
                        else "top not yet confirmed"
                    )
                    div_str = (
                        f"divergence {euph.cycle_divergence_count}/4 indicators"
                        if euph else "divergence N/A"
                    )
                    suppressors.append(
                        f"In sell window ({dsh}d) — waiting: {cond_a_str}; "
                        f"Euphoria={euph.state if euph else 'N/A'}; "
                        f"{div_str} ({pct_below_high:.1%} below 90d high)"
                    )
            else:
                # v3 fix: distinguish between "not yet in window" and "window expired"
                if dsh > SELL_WINDOW_CLOSE:
                    top_status = (
                        f"top confirmed {cyc.top_confirmed_date.date()}"
                        if (cyc is not None and cyc.top_confirmed_date is not None)
                        else "NO TOP CONFIRMED — review required"
                    )
                    suppressors.append(
                        f"⚠ SELL WINDOW EXPIRED ({dsh}d post-halving, window was {SELL_WINDOW_OPEN}-{SELL_WINDOW_CLOSE}d). "
                        f"{top_status}. Check whether this cycle has topped."
                    )
                    return DecisionResult(
                        date=opp.date, close=opp.close,
                        opportunity=opp, confirmation=conf, fragility=frag,
                        environment=env, euphoria=euph, cycle=cyc,
                        action="WAIT", suppressors=suppressors, position=position,
                        sell_window_expired=True,
                    )
                else:
                    suppressors.append(
                        f"LONG — outside sell window ({dsh}d post-halving, need {SELL_WINDOW_OPEN}-{SELL_WINDOW_CLOSE}d)"
                    )

            return DecisionResult(
                date=opp.date, close=opp.close,
                opportunity=opp, confirmation=conf, fragility=frag,
                environment=env, euphoria=euph, cycle=cyc,
                action=action, suppressors=suppressors, position=position,
            )

        # ── BUY evaluation (only when FLAT) ───────────────────────────────────

        # Euphoria SELL overrides buy intent
        if euph is not None and euph.state == "SELL":
            suppressors.append("EUPHORIA=SELL — market overvalued, no buy")
            return DecisionResult(
                date=opp.date, close=opp.close,
                opportunity=opp, confirmation=conf, fragility=frag,
                environment=env, euphoria=euph, cycle=cyc,
                action="WAIT", suppressors=suppressors, position=position,
            )

        # Cycle-phase gates
        if cyc is not None:
            phase = cyc.phase

            if phase == "BULL_RUN":
                suppressors.append("CYCLE=BULL_RUN — not bottom territory")
                return DecisionResult(
                    date=opp.date, close=opp.close,
                    opportunity=opp, confirmation=conf, fragility=frag,
                    environment=env, euphoria=euph, cycle=cyc,
                    action="WAIT", suppressors=suppressors, position=position,
                )

            if phase == "DISTRIBUTION":
                suppressors.append("CYCLE=DISTRIBUTION — too soon after top")
                return DecisionResult(
                    date=opp.date, close=opp.close,
                    opportunity=opp, confirmation=conf, fragility=frag,
                    environment=env, euphoria=euph, cycle=cyc,
                    action="WAIT", suppressors=suppressors, position=position,
                )

            if phase == "BEAR_MARKET":
                # v3: tentative-top branch removed (v2 dead code).
                # Algorithmic detection has no tentative path; only confirmed.
                if cyc.days_since_top is not None and cyc.days_since_top < BEAR_MARKET_BUY_MIN_DAYS:

                    # ── Emergency override ────────────────────────────────────
                    # Bypasses the 365-day gate when ALL of the following hold:
                    #   1. 270+ days since ATH (9+ months — past distribution)
                    #   2. EXCEPTIONAL opportunity (4+/5 votes)
                    #   3. Realized price duration >= 180 days (sustained bear, not a
                    #      flash crash — also rules out the missing vote being RP duration)
                    #   4. Power Law Z < -1.3 (well below the normal -1.0 cheap threshold)
                    #   5. Confirmation DEVELOPING+ (recovery beginning)
                    #
                    # Rationale: the 365-day rule is calibrated to historical cycles.
                    # If future cycles evolve (shallower bears, black swan events) the
                    # bottom may arrive before day 365. This override fires only when
                    # multiple independent signals converge at extreme levels for a
                    # sustained period — not a short-term panic.
                    #
                    # Backtested results (no false positives in prior cycles):
                    #   2018 bear: never reached EXCEPTIONAL in suppression window — did not fire ✓
                    #   2022 bear: would fire Oct 1 2022 @ ~$19,300 (day 327), 43 days
                    #              before the gate opened. Entry premium vs actual bottom: +25%.
                    #              Current system entry (post-gate): $16,353, +5.5% premium.
                    #   Honest tradeoff: earlier entry, higher price. Value is future-proofing
                    #   against cycles that bottom before day 365, not improving tested history.
                    dst = cyc.days_since_top
                    emergency = (
                        dst >= EMERGENCY_MIN_DAYS_SINCE_TOP and
                        opp.opportunity_level == "EXCEPTIONAL" and
                        opp.realized_duration_days >= EMERGENCY_MIN_RP_DURATION_DAYS and
                        opp.power_law_z < EMERGENCY_MAX_POWER_LAW_Z and
                        conf.state in ("DEVELOPING", "CONFIRMED")
                    )
                    if emergency:
                        suppressors.append(
                            f"EMERGENCY ALERT: {dst}d since top (<365d gate) — "
                            f"EXCEPTIONAL opp, RP_dur={opp.realized_duration_days}d, "
                            f"PL_Z={opp.power_law_z:.2f} — "
                            f"informational only, position unchanged, standard signal still active"
                        )
                        return DecisionResult(
                            date=opp.date, close=opp.close,
                            opportunity=opp, confirmation=conf, fragility=frag,
                            environment=env, euphoria=euph, cycle=cyc,
                            action="BUY_ALERT", suppressors=suppressors, position=position,
                        )
                    else:
                        top_date_str = cyc.last_top_date.strftime("%-d %b %Y") if cyc.last_top_date else "?"
                        suppressors.append(
                            f"CYCLE=BEAR_MARKET only {dst}d since ATH ({top_date_str}) — need {BEAR_MARKET_BUY_MIN_DAYS}d"
                        )
                        return DecisionResult(
                            date=opp.date, close=opp.close,
                            opportunity=opp, confirmation=conf, fragility=frag,
                            environment=env, euphoria=euph, cycle=cyc,
                            action="WAIT", suppressors=suppressors, position=position,
                        )
                if cyc.days_since_top is not None and opp.opportunity_level != "EXCEPTIONAL":
                    dst = cyc.days_since_top

                    # ── v6: Fragility-as-confirmation-booster ──────────────────
                    # STRONG opportunity + FRAGILE macro (2+/3 hostile
                    # conditions) is treated as EXCEPTIONAL-equivalent for this
                    # gate. Extreme macro hostility at a multi-month low has
                    # historically confirmed a bottom, not argued for waiting —
                    # the same reasoning that already demoted Fragility from a
                    # hard suppressor to informational-only elsewhere in this
                    # engine. See config.py for the full rationale. Does NOT
                    # touch the emergency override above (different gate,
                    # different, stricter Power Law Z condition).
                    fragility_boost = (
                        opp.opportunity_level == "STRONG" and
                        frag is not None and frag.fragile
                    )

                    # ── v6: EXCEPTIONAL step-down ───────────────────────────────
                    # Closes the day-365-to-550 cliff: after
                    # BEAR_MARKET_STRONG_STEPDOWN_DAYS since the confirmed top,
                    # STRONG alone clears this gate instead of requiring
                    # EXCEPTIONAL. See config.py for rationale and the day
                    # chosen (450, partway between the 365 and 550 gates).
                    stepdown_ok = (
                        dst >= BEAR_MARKET_STRONG_STEPDOWN_DAYS and
                        opp.opportunity_level == "STRONG"
                    )

                    if fragility_boost or stepdown_ok:
                        reason = []
                        if fragility_boost:
                            reason.append(
                                f"Fragility=FRAGILE ({frag.hostile_count}/3 hostile) "
                                f"boosts STRONG opp to EXCEPTIONAL-equivalent"
                            )
                        if stepdown_ok:
                            reason.append(
                                f"{dst}d since top (≥{BEAR_MARKET_STRONG_STEPDOWN_DAYS}d "
                                f"step-down) accepts STRONG opp"
                            )
                        suppressors.append(
                            f"CYCLE=BEAR_MARKET STRONG-gate override (v6) — {' & '.join(reason)}"
                        )
                        # Falls through to base BUY criteria below — do not
                        # return WAIT here.
                    else:
                        suppressors.append(
                            f"CYCLE=BEAR_MARKET ({dst}d since top, ≥{BEAR_MARKET_BUY_MIN_DAYS}d) — need EXCEPTIONAL opp, got {opp.opportunity_level}"
                        )
                        return DecisionResult(
                            date=opp.date, close=opp.close,
                            opportunity=opp, confirmation=conf, fragility=frag,
                            environment=env, euphoria=euph, cycle=cyc,
                            action="WAIT", suppressors=suppressors, position=position,
                        )

        # Base BUY criteria
        opp_score  = {"NONE": 0, "WEAK": 1, "MODERATE": 2, "STRONG": 3, "EXCEPTIONAL": 4}[opp.opportunity_level]
        conf_score = {"NO_SIGNAL": 0, "EARLY": 1, "DEVELOPING": 2, "CONFIRMED": 3}[conf.state]

        if opp_score >= BUY_MIN_OPP_SCORE and conf_score >= BUY_MIN_CONF_SCORE:
            action = "BUY"
            suppressors.append(f"Opp={opp.opportunity_level} Conf={conf.state}")
        elif opp_score >= 2 or conf_score >= 1:
            action = "WAIT"
            suppressors.append(f"Conditions improving — Opp={opp.opportunity_level} Conf={conf.state}")
        else:
            action = "WAIT"

        return DecisionResult(
            date=opp.date, close=opp.close,
            opportunity=opp, confirmation=conf, fragility=frag,
            environment=env, euphoria=euph, cycle=cyc,
            action=action, suppressors=suppressors, position=position,
        )
