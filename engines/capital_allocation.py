"""
BDE Capital Allocation Engine
==============================
Purpose: Given a decision, what is the instruction?
Question: "How much?"

Three states only — matching the Decision Engine output:
    WAIT  →   0%  (do nothing)
    BUY   → 100%  (deploy full intended BTC allocation)
    SELL  →   0%  (exit — full position)

Rationale for 100% on BUY:
The state machine (FLAT → LONG → FLAT) already handles whether you're
in or out. Once BUY fires, you're in — sizing complexity beyond "in/out"
adds false precision given the signal uncertainty. The user decides upfront
what % of their overall portfolio is allocated to BTC; this engine says
when to deploy it, not how much.

Fragility and regime are shown as context only — they no longer modify
allocation size because:
1. Fragility is intentionally informational (hostile conditions at bottoms
   are features, not bugs — they confirm capitulation).
2. Regime adjustments of ±5-10% are noise relative to the signal uncertainty.
3. The state machine already prevents double-buying (LONG → BUY is ignored).

v6 note — staged sizing now reaches BEAR_MARKET too:
STAGED_ENTRY is keyed purely by opportunity_level, not by cycle phase, and
always has been — allocate() just looks up decision.opportunity.opportunity_
level and applies whatever the dict says for any action=="BUY". In v5 this
was ACCUMULATION-only in practice (not by code gating, but because v5's
DecisionEngine only ever let a STRONG-not-EXCEPTIONAL opportunity reach a
BUY action during ACCUMULATION — BEAR_MARKET required EXCEPTIONAL outright).
v6's decision.py adds two new paths for a STRONG opportunity to clear the
BEAR_MARKET gate (the EXCEPTIONAL step-down after
BEAR_MARKET_STRONG_STEPDOWN_DAYS, and the Fragility-as-booster override —
see engines/decision.py and config.py). Those BUYs arrive here exactly like
any other STRONG-opportunity BUY, so they're automatically staged at 50%
via the existing STAGED_ENTRY lookup — no code change was needed in this
file to extend staged sizing into BEAR_MARKET, only in decision.py to let
those BUYs fire in the first place. Documented here so the connection is
explicit rather than an accidental side effect.
"""

from __future__ import annotations
from dataclasses import dataclass
from engines.decision import DecisionResult


# ── Allocations ───────────────────────────────────────────────────────────────

BASE_ALLOCATION = {
    "WAIT":      0.00,
    "BUY":       1.00,
    "BUY_ALERT": 0.00,   # informational only — no position change
    "SELL":      0.00,
}

# Staged entry allocations for BUY signals by opportunity level.
# EXCEPTIONAL → full conviction, deploy 100%.
# STRONG      → initial tranche, deploy 50%. Staging preserves capital if
#   conditions strengthen further to EXCEPTIONAL. Both historical BUYs
#   (C3 2018, C4 2022) were EXCEPTIONAL.
#   v6: this dict is keyed by opportunity_level only, so it now also governs
#   BEAR_MARKET-phase STRONG BUYs (step-down / fragility-boost overrides in
#   decision.py), not just ACCUMULATION-phase ones — see module docstring.
# v6.2: the remaining 50% after a STRONG entry is signalled as ADD by the
# signal replay (engines/staging.py). Before v6.2 nothing deployed it.
STAGED_ENTRY = {
    "EXCEPTIONAL": 1.00,
    "STRONG":      0.50,
}


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class AllocationResult:
    action: str
    fragility_state: str    # context only
    regime: str             # context only
    recommended_allocation: float
    opportunity_level: str = ""   # context: what drove the BUY size

    def __str__(self) -> str:
        if self.action == "BUY":
            pct = int(self.recommended_allocation * 100)
            instruction = f"DEPLOY {pct}% of BTC allocation ({self.opportunity_level} opportunity)"
        elif self.action == "SELL":
            instruction = "EXIT full position"
        elif self.action == "BUY_ALERT":
            instruction = "EMERGENCY ALERT — informational only, no position change"
        else:
            instruction = "NO ACTION"

        lines = [
            f"Capital Allocation",
            f"  Instruction:     {instruction}",
            f"  Fragility:       {self.fragility_state} (context only)",
            f"  Regime:          {self.regime} (context only)",
        ]
        return "\n".join(lines)


# ── Engine ────────────────────────────────────────────────────────────────────

class CapitalAllocationEngine:

    def allocate(self, decision: DecisionResult) -> AllocationResult:
        alloc = BASE_ALLOCATION[decision.action]
        opp_level = ""

        if decision.action == "BUY" and decision.opportunity is not None:
            opp_level = decision.opportunity.opportunity_level
            alloc = STAGED_ENTRY.get(opp_level, 1.00)

        return AllocationResult(
            action=decision.action,
            fragility_state=decision.fragility.state,
            regime=decision.environment.regime,
            recommended_allocation=alloc,
            opportunity_level=opp_level,
        )
