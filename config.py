"""
BDE v6 — Central Configuration
================================
All engine thresholds live here. Edit this file to tune the system
without hunting through individual engine files.

Sections:
    OPPORTUNITY  — buy-side valuation thresholds
    EUPHORIA     — sell-side overvaluation thresholds
    CYCLE        — halving dates and top/bottom detection parameters
    CONFIRMATION — price recovery signal thresholds
    FRAGILITY    — macro stress thresholds
    ENVIRONMENT  — regime classification thresholds
    DECISION     — buy/sell gate parameters
    SIGNAL_HISTORY — walk-forward simulation settings
    EXTERNAL API KEYS

v6 changes from v5 — see reports/BDE_v6_changelog.md for full rationale and
backtest evidence for every item below. Short version: everything under
"v6 NEW" comments is additive (new thresholds for new votes/logic); nothing
that existed in v5 was deleted, so a v5 config diffed against this one will
mostly look like insertions.
"""

import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# OPPORTUNITY ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# Power Law Z: price below long-run trend by this many std devs = cheap vote
POWER_LAW_Z_CHEAP = -1.0

# Realized Price duration: consecutive days below 365-day SMA required to vote
REALIZED_DURATION_DAYS = 180

# 200WMA: price within this % above 200WMA counts as proximity vote
WMA_200_BUFFER = 0.05    # 5% above

# Fear & Greed: extreme fear threshold (inclusive)
FNG_EXTREME_FEAR = 20

# Puell Multiple: miner revenue threshold for capitulation vote
PUELL_BUY_THRESHOLD = 0.5

# Opportunity level thresholds (ratio = votes_yes / votes_available)
OPP_LEVEL_THRESHOLDS = {
    "NONE":        0.00,
    "WEAK":        0.01,   # ratio > 0
    "MODERATE":    0.30,   # ratio >= 0.30
    "STRONG":      0.50,   # ratio >= 0.50
    "EXCEPTIONAL": 0.75,   # ratio >= 0.75
}
# Unchanged from v5. With more possible votes (5 -> 9 in v6) these ratios are
# still what decide EXCEPTIONAL — a wider vote pool means slightly finer
# granularity per vote, not a change in what fraction is required.

# v6 NEW — realized-duration softened from a hard consecutive-day streak to
# a rolling %-of-window measure. One green day no longer resets months of
# accumulated "sustained bear" evidence — see engines/opportunity.py.
REALIZED_BELOW_PCT_WINDOW    = 200    # trailing days considered
REALIZED_BELOW_PCT_THRESHOLD = 0.85   # >=85% of that window below RP votes

# v6.1: the realized-price vote ALSO fires when price is at least this far below
# the RP proxy. Fixes the 200-day memory problem: after a rally above RP (e.g.
# Sep-Nov 2026) the time-below share cannot reach 85% for months, even with
# price 30-40% below RP. No effect on 2018/2022 signals (logic-based, not
# validated in-sample).
REALIZED_DEPTH_VOTE = -0.20

# v6 NEW — cycle-relative valuation votes. Vote fires when the current
# reading is within this buffer of the CURRENT halving cycle's own realized
# minimum so far ("as capitulated as this cycle has gotten"), independent of
# whether that number would count as capitulation by 2018/2022 standards.
# Additive to the absolute votes above, not a replacement.
CYCLE_RELATIVE_PL_Z_BUFFER   = 0.20   # z-score units (additive, PL_Z can be negative)
CYCLE_RELATIVE_PUELL_BUFFER  = 0.15   # 15% above this cycle's realized Puell low


# ══════════════════════════════════════════════════════════════════════════════
# EUPHORIA ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# Power Law Z: price this far above trend = expensive vote
POWER_LAW_Z_EXPENSIVE = 2.0

# Price vs 200DMA: extension above 200DMA triggers vote (1.0 = 100% above)
PRICE_200DMA_EXTENSION_THRESHOLD = 1.0

# Weekly RSI overbought threshold
WEEKLY_RSI_OVERBOUGHT = 80.0

# Realized Price ratio: price / 365-day SMA proxy threshold
REALIZED_PRICE_RATIO_EXPENSIVE = 3.0

# Pi Cycle Top: 111DMA crosses above (2 × 350DMA)
PI_CYCLE_FAST = 111
PI_CYCLE_SLOW = 350

# Fear & Greed: threshold for greed vote
FNG_EXTREME_GREED = 70

# Euphoria output states
EUPHORIA_REDUCE_THRESHOLD = 2    # 2+ signals → REDUCE
EUPHORIA_SELL_THRESHOLD   = 4    # 4+ signals → SELL

# Cycle-divergence detection (modern double-top pattern)
CYCLE_DIVERGENCE_INDICATOR_THRESHOLD = 0.30   # indicator must be 30%+ below cycle peak
CYCLE_DIVERGENCE_MIN_COUNT           = 3      # at least 3 of 4 indicators must qualify
CYCLE_DIVERGENCE_ATH_BUFFER          = 0.10   # price must be within 10% of cycle ATH

# v6 NEW — funding rate and ETH/BTC euphoria-side votes. Thresholds for these
# actually live in utils/funding_rate.py (FUNDING_EXTREME_POSITIVE) and
# utils/relative_strength.py (RS_ALT_SEASON_THRESHOLD) since both modules are
# self-contained data+threshold units — kept together rather than split
# across this file and theirs. Referenced here for discoverability only.


# ══════════════════════════════════════════════════════════════════════════════
# CYCLE ENGINE
# ══════════════════════════════════════════════════════════════════════════════

HALVINGS = [
    pd.Timestamp("2012-11-28"),
    pd.Timestamp("2016-07-09"),
    pd.Timestamp("2020-05-11"),
    pd.Timestamp("2024-04-19"),
    pd.Timestamp("2028-04-15"),   # estimated
]

# Minimum days post-halving before an ATH can be considered a cycle top.
# Tested 350 — caused false SELL in Apr 2021 (day 338 peak). Reverted to 400.
MIN_DAYS_POST_HALVING_FOR_TOP = 400

# Primary top condition: ATH must be stale for this many consecutive days …
TOP_ATH_STALE_DAYS = 30
# … AND price must be this far below the ATH
TOP_EARLY_DRAWDOWN_PCT = 0.15   # 15%

# Backstop top condition: price must be below ATH by this much for sustained days
TOP_DRAWDOWN_PCT   = 0.20   # 20%
TOP_SUSTAINED_DAYS = 30

# Bottom detection: minimum days after confirmed top before searching
BOTTOM_MIN_DAYS_SINCE_TOP = 180

# Bottom: price must sustain this % above post-top low
BOTTOM_RALLY_PCT      = 0.40   # 40%
BOTTOM_SUSTAINED_DAYS = 30

# Phase boundary: days-since-top at which BEAR_MARKET transitions to ACCUMULATION
ACCUMULATION_DAYS_SINCE_TOP = 550


# ══════════════════════════════════════════════════════════════════════════════
# CONFIRMATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# RSI periods
RSI_DAILY_PERIOD  = 14
RSI_WEEKLY_PERIOD = 14

# RSI crossover thresholds for confirmation signals
RSI_CROSS_30 = 30
RSI_CROSS_50 = 50
RSI_RECOVERY_ZONE_LOW  = 30
RSI_RECOVERY_ZONE_HIGH = 50

# Minimum confirmation signals required per state
CONF_EARLY_MIN     = 1
CONF_DEVELOPING_MIN = 3
CONF_CONFIRMED_MIN  = 5


# ══════════════════════════════════════════════════════════════════════════════
# FRAGILITY ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# BTC 30-day return threshold for crash signal
BTC_CRASH_THRESHOLD = -0.30   # -30%

# SPX 90-day drawdown threshold for hostile signal
SPX_DRAWDOWN_THRESHOLD = -0.15   # -15%

# 200DMA slope (30-day): negative slope threshold
DMA_SLOPE_HOSTILE_THRESHOLD = 0.0   # any decline counts

# Fragility state thresholds
FRAGILITY_CAUTIOUS_THRESHOLD = 1   # 1+ hostile signals
FRAGILITY_FRAGILE_THRESHOLD  = 2   # 2+ hostile signals


# ══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# SPX golden cross: 50DMA vs 200DMA
SPX_GOLDEN_CROSS_FAST = 50
SPX_GOLDEN_CROSS_SLOW = 200

# DXY: compare spot to this SMA; rising = hostile
DXY_TREND_PERIOD = 50

# BTC realized vol (annualized): above this = high vol regime
BTC_HIGH_VOL_THRESHOLD = 0.80   # 80% annualized

# Regime score thresholds (0-3: one point each for SPX, DXY, vol)
REGIME_LIQUIDITY_EXPANSION_SCORE = 3
REGIME_STABLE_EXPANSION_SCORE    = 2
REGIME_RISK_OFF_SCORE            = 1
# score == 0 → PANIC_DISLOCATION (hard suppressor in DecisionEngine)


# ══════════════════════════════════════════════════════════════════════════════
# DECISION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# BUY gate: minimum opportunity and confirmation scores
BUY_MIN_OPP_SCORE  = 3   # STRONG+
BUY_MIN_CONF_SCORE = 2   # DEVELOPING+

# SELL window: days post-halving
SELL_WINDOW_OPEN  = 400
SELL_WINDOW_CLOSE = 850

# Sell Condition B: Euphoria SELL + this % below 90-day high
SELL_COND_B_PRICE_BELOW_HIGH = -0.15   # -15%

# Sell Condition C: price must be within this % of 90-day high (still near top)
SELL_COND_C_PRICE_NEAR_HIGH = -0.10   # within 10%

# Emergency buy override (bypasses 365-day BEAR_MARKET gate)
EMERGENCY_MIN_DAYS_SINCE_TOP    = 270
EMERGENCY_MIN_RP_DURATION_DAYS  = 180
EMERGENCY_MAX_POWER_LAW_Z       = -1.3

# Days since ATH (actual top) required before standard bear market BUY allowed
BEAR_MARKET_BUY_MIN_DAYS = 365

# v6 NEW — closes the gap between BEAR_MARKET (requires EXCEPTIONAL) and
# ACCUMULATION (requires only STRONG, but not until day 550). Without this,
# a cycle that stays STRONG-but-never-EXCEPTIONAL for the ~185-day window
# between day 365 and day 550 gets zero buys in that entire stretch even
# though it's sitting on the exact conditions the system will eventually
# accept anyway once day 550 arrives. After this many days since the
# confirmed top, BEAR_MARKET accepts STRONG instead of requiring EXCEPTIONAL.
# Chosen partway between the two existing gates (365 and 550) rather than at
# either edge — see BDE_v6_changelog.md for the walk-forward comparison
# against v5 on the two completed cycles.
BEAR_MARKET_STRONG_STEPDOWN_DAYS = 450

# v6 NEW — Fragility-as-confirmation-booster (June 2026 report recommendation
# #8, previously "Discuss", now implemented). When Opportunity is STRONG but
# not EXCEPTIONAL, and Fragility reads FRAGILE (>=2/3 hostile macro
# conditions — see FRAGILITY_FRAGILE_THRESHOLD above), treat that as
# equivalent to EXCEPTIONAL for the BEAR_MARKET gate. Rationale carried over
# unchanged from the report: extreme macro hostility at a multi-month low is
# historically confirmation of a bottom, not a reason to wait further —
# that's exactly why Fragility was demoted from hard suppressor to
# informational-only in the first place. This does NOT touch the emergency
# override's stricter Power Law Z<-1.3 condition — it only affects the
# standard BEAR_MARKET gate.


# ══════════════════════════════════════════════════════════════════════════════
# SIGNAL HISTORY (walk-forward backtest)
# ══════════════════════════════════════════════════════════════════════════════

BACKTEST_START = pd.Timestamp("2017-01-01")
SIGNAL_HISTORY_CACHE_FILE = "signal_history.json"

# v6.1: engine version stamped into the signal-history cache. A cache built by
# a different version is discarded and fully rebuilt, so history always matches
# the code that is running. Bump this whenever decision logic changes.
ENGINE_VERSION = "6.2"

# v6.2: second-half entry. A STRONG (not EXCEPTIONAL) BUY deploys 50%; the
# remaining 50% is signalled as ADD at the first daily close where any of:
#   - Opportunity is EXCEPTIONAL
#   - the close is within ADD_NEAR_FLOOR of the live price floor
#     (realized price x previous bear's bottom ratio; site/data/floor_daily.json)
#   - Confirmation is CONFIRMED
# Untested: no historical STRONG BUY exists (2018 and 2022 were EXCEPTIONAL).
ADD_NEAR_FLOOR = 0.10
FLOOR_DAILY_FILE = "site/data/floor_daily.json"

# Recent signal alert window (days) shown in dashboard header
RECENT_SIGNAL_ALERT_DAYS = 30


# ══════════════════════════════════════════════════════════════════════════════
# EXTERNAL API KEYS
# ══════════════════════════════════════════════════════════════════════════════

# NASDAQ Data Link — used for Bitcoin on-chain data (CDD for CVDD indicator).
# Free key at: https://data.nasdaq.com/account/profile
# Set via environment variable or Streamlit secrets — never hardcode here.
import os as _os
NASDAQ_API_KEY = _os.environ.get("NASDAQ_API_KEY", "")
