"""
BDE Indicators
==============
All indicators are pure functions: Series/DataFrame in, Series out.
No side effects, no globals, fully vectorised (no Python loops over rows).

Naming convention:
    calc_<name>(close: pd.Series, ...) -> pd.Series

All returned Series share the same index as the input.
NaN values at the start of the series are expected and intentional —
callers must handle or drop them.
"""

import numpy as np
import pandas as pd


# ── Trend ─────────────────────────────────────────────────────────────────────

def calc_sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def calc_200dma(close: pd.Series) -> pd.Series:
    return calc_sma(close, 200)


def calc_200wma(close: pd.Series) -> pd.Series:
    """200-week simple moving average. Requires weekly-resampled input OR
    computes on daily data using 200*7 = 1400-day window approximation.

    We use the 1400-day window on daily data to keep everything on one
    time axis — avoids resampling alignment headaches.
    """
    return calc_sma(close, 1400)


# ── Momentum ──────────────────────────────────────────────────────────────────

def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder RSI (same as TradingView default).
    Uses exponential smoothing with alpha = 1/period.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    # Wilder smoothing = EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ── Drawdown ──────────────────────────────────────────────────────────────────

def calc_ath_drawdown(close: pd.Series) -> pd.Series:
    """
    Returns drawdown from all-time-high as a negative fraction.
    Example: -0.70 means price is 70% below its ATH.
    """
    ath = close.cummax()
    return (close / ath) - 1


def calc_drawdown_from_peak(close: pd.Series, window: int) -> pd.Series:
    """Rolling drawdown from local peak over `window` days."""
    peak = close.rolling(window, min_periods=1).max()
    return (close / peak) - 1


# ── Valuation proxies ─────────────────────────────────────────────────────────

def calc_sth_realized_price_proxy(close: pd.Series, window: int = 90) -> pd.Series:
    """
    Short-Term Holder (STH) Realized Price proxy.
    Uses 90-day SMA to approximate the average cost basis of recent buyers.

    True STH uses on-chain UTXO data for holders < 155 days (Glassnode, paid).
    This proxy correlates well directionally:
        - Price below proxy → recent buyers underwater → capitulation zone
        - Price crossing above proxy → short-term selling pressure easing

    The 90-day window captures roughly one market cycle phase.
    """
    return calc_sma(close, window)


def calc_realized_price_proxy(close: pd.Series, window: int = 365) -> pd.Series:
    """
    True Realized Price requires on-chain UTXO data (not available here).
    This proxy uses the 365-day SMA as a cost-basis approximation.
    It correlates well with on-chain realized price during bear markets,
    which is the regime we care about.

    Label it clearly as a PROXY when reporting results.
    """
    return calc_sma(close, window)


def calc_power_law_deviation_walkforward(
    close: pd.Series,
    origin: pd.Timestamp = None,
    min_window: int = 730,
) -> pd.Series:
    """
    Walk-forward Power Law Z-score.

    At each date t, fits the power law using ONLY data available up to t
    (no look-ahead). This gives genuinely out-of-sample z-scores.

    The in-sample version (calc_power_law_deviation) fits on the full
    history, which means future data influences past z-scores — a known
    methodological flaw. This function eliminates that.

    Parameters:
        min_window: minimum days of history before computing z-scores.
                    730 days (~2 years) gives a stable initial fit.

    Performance: O(n) numpy polyfit calls. On 4000 daily rows this takes
    ~3–5 seconds. Cached in the dashboard so only runs once per hour.
    """
    if origin is None:
        origin = pd.Timestamp("2009-01-03")

    days      = (close.index - origin).days.astype(float)
    log_price = np.log(close.values.astype(float))
    n         = len(close)
    z_scores  = np.full(n, np.nan)

    for i in range(min_window, n):
        d_slice = days[:i + 1]
        p_slice = log_price[:i + 1]
        valid   = (d_slice > 0) & np.isfinite(p_slice)
        if valid.sum() < 100:
            continue
        xv = np.log(d_slice[valid].astype(float))
        yv = p_slice[valid].astype(float)
        b, a   = np.polyfit(xv, yv, 1)
        fitted = a + b * np.log(float(days[i])) if days[i] > 0 else np.nan
        resid  = yv - (a + b * xv)
        std    = float(np.std(resid))
        if std > 0 and np.isfinite(fitted):
            z_scores[i] = (log_price[i] - fitted) / std

    return pd.Series(z_scores, index=close.index, name="power_law_z")


def calc_power_law_deviation(close: pd.Series, origin: pd.Timestamp = None) -> pd.Series:
    """
    Bitcoin Power Law: log(price) ~ a + b * log(days_since_genesis)

    Genesis block: 2009-01-03.
    We fit a and b using OLS on the full history provided.

    Returns: (log(actual) - log(fitted)) / std(residuals)
    Interpretation: z-score of current price vs power law trend.
    Negative = below trend (cheap). Positive = above trend (expensive).

    NOTE: This is the in-sample (full-history) version. All production engines
    use calc_power_law_deviation_walkforward() instead. This function is retained
    only for the full_backtest.py Test 4 walk-forward comparison.
    """
    if origin is None:
        origin = pd.Timestamp("2009-01-03")

    days = (close.index - origin).days.astype(float)
    # Exclude days <= 0 (before genesis, shouldn't happen but guard it)
    valid = days > 0
    log_days = np.where(valid, np.log(days), np.nan)
    log_price = np.log(close.values.astype(float))

    # OLS: log_price = a + b * log_days
    mask = valid & np.isfinite(log_price) & np.isfinite(log_days)
    x = log_days[mask]
    y = log_price[mask]
    b, a = np.polyfit(x, y, 1)

    fitted = a + b * log_days
    residuals = log_price - fitted
    std = np.nanstd(residuals)
    z = residuals / std if std > 0 else residuals * 0

    return pd.Series(z, index=close.index, name="power_law_z")


# ── Structure ─────────────────────────────────────────────────────────────────

def calc_higher_high(close: pd.Series, lookback: int = 60) -> pd.Series:
    """
    Boolean Series: True on day t if the rolling max(t-lookback:t) >
    rolling max(t-2*lookback:t-lookback).

    Detects: recent peak higher than prior peak.
    Requires at least 2*lookback days of history.
    """
    recent_high = close.rolling(lookback).max()
    prior_high = close.shift(lookback).rolling(lookback).max()
    return recent_high > prior_high


def calc_higher_low(close: pd.Series, lookback: int = 60) -> pd.Series:
    """
    Boolean Series: True on day t if rolling min(t-lookback:t) >
    rolling min(t-2*lookback:t-lookback).
    """
    recent_low = close.rolling(lookback).min()
    prior_low = close.shift(lookback).rolling(lookback).min()
    return recent_low > prior_low


# ── Cross detection ───────────────────────────────────────────────────────────

def detect_cross_above(series: pd.Series, level: float) -> pd.Series:
    """
    Boolean Series: True on the first day series crosses above `level`.
    Previous day must be <= level, current day must be > level.
    """
    prev = series.shift(1)
    return (prev <= level) & (series > level)


def detect_price_cross_above(close: pd.Series, ma: pd.Series) -> pd.Series:
    """True on first day price closes above a moving average."""
    prev_close = close.shift(1)
    prev_ma = ma.shift(1)
    return (prev_close <= prev_ma) & (close > ma)
