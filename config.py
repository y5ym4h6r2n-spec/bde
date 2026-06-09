"""
BDE v4 — Central Configuration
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


# ══════════════════════════════════════════════════════════════════════════════
# SIGNAL HISTORY (walk-forward backtest)
# ══════════════════════════════════════════════════════════════════════════════

BACKTEST_START = pd.Timestamp("2017-01-01")
SIGNAL_HISTORY_CACHE_FILE = "signal_history.json"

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
