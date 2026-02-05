"""
A/B Testing Framework for Strategy Logic Combinations

Tests different entry/exit/filter logic combinations as complete strategies
with proper SL/TP, trade tracking, and train/test validation.

Target: 2-3 trades/day on 5m BTC/USDT, 55%+ WR after fees.
"""

import numpy as np
import pandas as pd
from src.data_loader import load_data
from dataclasses import dataclass, field
from typing import Optional
import itertools

DATA_PATH = "price_data/BTCUSDT_1m_20250203_20260202.feather"

# ======================================================================
# DATA LOADING + PRECOMPUTATION
# ======================================================================

print("Loading data...")
df_1m = load_data(DATA_PATH, timeframe=None)
df_5m = load_data(DATA_PATH, timeframe='5min')
df_15m = load_data(DATA_PATH, timeframe='15min')
df_1h = load_data(DATA_PATH, timeframe='1h')

n = len(df_5m)
mid = n // 2
days = n / 288

opens = df_5m['open'].values
highs = df_5m['high'].values
lows = df_5m['low'].values
closes = df_5m['close'].values
volumes = df_5m['volume'].values
timestamps = df_5m['timestamp'].values

green = closes > opens
candle_range = highs - lows
body = np.abs(closes - opens)
body_ratio = np.where(candle_range > 0, body / candle_range, 0)

# ATR (14-period on 5m)
print("  Computing indicators...")
atr14 = np.full(n, np.nan)
for i in range(1, n):
    tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    if i < 14:
        continue
    elif i == 14:
        atr14[i] = np.mean([max(highs[j] - lows[j], abs(highs[j] - closes[j-1]), abs(lows[j] - closes[j-1])) for j in range(1, 15)])
    else:
        atr14[i] = (atr14[i-1] * 13 + tr) / 14

# Volume ratio
vol_ma20 = np.full(n, np.nan)
for i in range(20, n):
    vol_ma20[i] = np.mean(volumes[i-20:i])
vol_ratio = np.where(vol_ma20 > 0, volumes / vol_ma20, np.nan)

# RSI (14-period on 5m)
gains_5m = np.zeros(n)
losses_5m = np.zeros(n)
for i in range(1, n):
    change = closes[i] - closes[i-1]
    if change > 0:
        gains_5m[i] = change
    else:
        losses_5m[i] = -change
avg_gain_5m = np.full(n, np.nan)
avg_loss_5m = np.full(n, np.nan)
rsi_5m = np.full(n, np.nan)
avg_gain_5m[14] = np.mean(gains_5m[1:15])
avg_loss_5m[14] = np.mean(losses_5m[1:15])
if avg_loss_5m[14] > 0:
    rsi_5m[14] = 100 - 100 / (1 + avg_gain_5m[14] / avg_loss_5m[14])
for i in range(15, n):
    avg_gain_5m[i] = (avg_gain_5m[i-1] * 13 + gains_5m[i]) / 14
    avg_loss_5m[i] = (avg_loss_5m[i-1] * 13 + losses_5m[i]) / 14
    if avg_loss_5m[i] > 0:
        rsi_5m[i] = 100 - 100 / (1 + avg_gain_5m[i] / avg_loss_5m[i])
    else:
        rsi_5m[i] = 100

# EMA20 on 5m
ema20_5m = np.full(n, np.nan)
ema20_5m[19] = np.mean(closes[:20])
for i in range(20, n):
    ema20_5m[i] = closes[i] * (2/21) + ema20_5m[i-1] * (19/21)

# 15m RSI mapped to 5m
closes_15m = df_15m['close'].values
n_15m = len(closes_15m)
gains_15m = np.zeros(n_15m)
losses_15m = np.zeros(n_15m)
for i in range(1, n_15m):
    c = closes_15m[i] - closes_15m[i-1]
    if c > 0: gains_15m[i] = c
    else: losses_15m[i] = -c
avg_g15 = np.full(n_15m, np.nan)
avg_l15 = np.full(n_15m, np.nan)
rsi_15m = np.full(n_15m, np.nan)
avg_g15[14] = np.mean(gains_15m[1:15])
avg_l15[14] = np.mean(losses_15m[1:15])
if avg_l15[14] > 0:
    rsi_15m[14] = 100 - 100 / (1 + avg_g15[14] / avg_l15[14])
for i in range(15, n_15m):
    avg_g15[i] = (avg_g15[i-1] * 13 + gains_15m[i]) / 14
    avg_l15[i] = (avg_l15[i-1] * 13 + losses_15m[i]) / 14
    if avg_l15[i] > 0:
        rsi_15m[i] = 100 - 100 / (1 + avg_g15[i] / avg_l15[i])
    else:
        rsi_15m[i] = 100

ts_15m = df_15m['timestamp'].values
ts_15m_lookup = {ts: i for i, ts in enumerate(ts_15m)}
rsi_15m_at_5m = np.full(n, np.nan)
for i in range(n):
    ts = timestamps[i]
    parent = ts - (ts - ts_15m[0]) % np.timedelta64(15, 'm')
    if parent in ts_15m_lookup:
        idx = ts_15m_lookup[parent]
        if idx < n_15m and not np.isnan(rsi_15m[idx]):
            rsi_15m_at_5m[i] = rsi_15m[idx]

# 1h EMA20 trend mapped to 5m
closes_1h = df_1h['close'].values
n_1h = len(closes_1h)
ema20_1h = np.full(n_1h, np.nan)
ema20_1h[19] = np.mean(closes_1h[:20])
for i in range(20, n_1h):
    ema20_1h[i] = closes_1h[i] * (2/21) + ema20_1h[i-1] * (19/21)

ts_1h = df_1h['timestamp'].values
ts_1h_lookup = {ts: i for i, ts in enumerate(ts_1h)}
trend_1h = np.full(n, np.nan)  # % distance from 1h EMA20
for i in range(n):
    ts = timestamps[i]
    parent = ts - (ts - ts_1h[0]) % np.timedelta64(1, 'h')
    if parent in ts_1h_lookup:
        idx = ts_1h_lookup[parent]
        if idx < n_1h and not np.isnan(ema20_1h[idx]):
            trend_1h[i] = (closes_1h[idx] - ema20_1h[idx]) / ema20_1h[idx] * 100

# Range position (precompute for multiple lookbacks)
print("  Computing range positions...")
range_data = {}
for lookback_hours in [12, 24, 48]:
    lb = lookback_hours * 12
    rp = np.full(n, np.nan)
    rhi = np.full(n, np.nan)
    rlo = np.full(n, np.nan)
    for i in range(lb, n):
        hi = np.max(highs[i-lb:i])
        lo = np.min(lows[i-lb:i])
        rhi[i] = hi
        rlo[i] = lo
        if hi > lo:
            rp[i] = (closes[i] - lo) / (hi - lo)
    range_data[lookback_hours] = {'pos': rp, 'hi': rhi, 'lo': rlo}

# Hours since extreme was set
print("  Computing extreme ages...")
extreme_age_lo = {}  # hours since the 24h low was set
extreme_age_hi = {}
for lookback_hours in [12, 24, 48]:
    lb = lookback_hours * 12
    age_lo = np.full(n, np.nan)
    age_hi = np.full(n, np.nan)
    for i in range(lb, n):
        lo_idx = np.argmin(lows[i-lb:i])
        hi_idx = np.argmax(highs[i-lb:i])
        age_lo[i] = (lb - lo_idx) / 12  # hours
        age_hi[i] = (lb - hi_idx) / 12
    extreme_age_lo[lookback_hours] = age_lo
    extreme_age_hi[lookback_hours] = age_hi

# Bars in zone
print("  Computing zone durations...")
bars_in_lo_zone = {}
bars_in_hi_zone = {}
for lookback_hours in [12, 24, 48]:
    rp = range_data[lookback_hours]['pos']
    biz_lo = np.zeros(n, dtype=int)
    biz_hi = np.zeros(n, dtype=int)
    for i in range(1, n):
        if not np.isnan(rp[i]):
            if rp[i] < 0.1:
                biz_lo[i] = biz_lo[i-1] + 1
            if rp[i] > 0.9:
                biz_hi[i] = biz_hi[i-1] + 1
    bars_in_lo_zone[lookback_hours] = biz_lo
    bars_in_hi_zone[lookback_hours] = biz_hi

# 1m data for precise SL/TP resolution
ts_1m = df_1m['timestamp'].values
closes_1m = df_1m['close'].values
highs_1m = df_1m['high'].values
lows_1m = df_1m['low'].values
opens_1m = df_1m['open'].values

# Map 5m bar index to 1m bar range
print("  Building 1m lookup...")
ts_1m_lookup = {}
for i, ts in enumerate(ts_1m):
    ts_1m_lookup[ts] = i

print("  Data ready.\n")

# ======================================================================
# TRADE SIMULATION ENGINE
# ======================================================================

@dataclass
class Trade:
    bar: int
    direction: str  # 'LONG' or 'SHORT'
    entry: float
    sl: float
    tp: float
    exit_bar: int = -1
    exit_price: float = 0.0
    result: str = ''  # 'WIN', 'LOSS', 'TIMEOUT'
    pnl_pct: float = 0.0


def resolve_trade_1m(trade: Trade, max_bars: int = 48) -> Trade:
    """Walk through 1m candles to resolve SL/TP precisely."""
    entry_ts = timestamps[trade.bar]

    for offset in range(1, max_bars + 1):
        bar_5m = trade.bar + offset
        if bar_5m >= n:
            break

        bar_ts = timestamps[bar_5m]
        # Get the 5 one-minute candles within this 5m bar
        for minute in range(5):
            ts_1m_target = bar_ts + np.timedelta64(minute, 'm')
            if ts_1m_target not in ts_1m_lookup:
                continue
            idx_1m = ts_1m_lookup[ts_1m_target]

            if trade.direction == 'LONG':
                # Check SL first (conservative)
                if lows_1m[idx_1m] <= trade.sl:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.sl
                    trade.result = 'LOSS'
                    trade.pnl_pct = (trade.sl - trade.entry) / trade.entry * 100
                    return trade
                if highs_1m[idx_1m] >= trade.tp:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.tp
                    trade.result = 'WIN'
                    trade.pnl_pct = (trade.tp - trade.entry) / trade.entry * 100
                    return trade
            else:  # SHORT
                if highs_1m[idx_1m] >= trade.sl:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.sl
                    trade.result = 'LOSS'
                    trade.pnl_pct = (trade.entry - trade.sl) / trade.entry * 100
                    return trade
                if lows_1m[idx_1m] <= trade.tp:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.tp
                    trade.result = 'WIN'
                    trade.pnl_pct = (trade.entry - trade.tp) / trade.entry * 100
                    return trade

    # Timeout — close at market
    last_bar = min(trade.bar + max_bars, n - 1)
    trade.exit_bar = last_bar
    trade.exit_price = closes[last_bar]
    trade.result = 'TIMEOUT'
    if trade.direction == 'LONG':
        trade.pnl_pct = (closes[last_bar] - trade.entry) / trade.entry * 100
    else:
        trade.pnl_pct = (trade.entry - closes[last_bar]) / trade.entry * 100
    return trade


# ======================================================================
# STRATEGY CONFIGURATIONS
# ======================================================================

@dataclass
class StrategyConfig:
    name: str

    # Entry signal
    entry_type: str  # 'range_low', 'range_high', 'range_both', '1h_trend', 'displacement_reversal'

    # Range parameters
    range_lookback_hours: int = 24
    range_threshold: float = 0.1  # <0.1 for low, >0.9 for high

    # Filters (None = disabled)
    min_extreme_age_hours: Optional[float] = None  # LONG filter: old support
    max_extreme_age_hours: Optional[float] = None  # SHORT filter: fresh resistance
    min_bars_in_zone: Optional[int] = None
    min_range_width_pct: Optional[float] = None
    require_trend_alignment: bool = False  # 1h trend must agree
    require_trend_counter: bool = False    # 1h trend must oppose (counter-trend)
    exclude_asia: bool = False
    min_rsi_15m: Optional[float] = None  # for shorts: 15m RSI must be above
    max_rsi_15m: Optional[float] = None  # for longs: 15m RSI must be below
    require_signal_confirmation: bool = False  # signal candle must match direction
    min_displacement_atr: Optional[float] = None  # for displacement entries

    # Exit parameters
    sl_method: str = 'atr'  # 'atr', 'range_boundary', 'fixed_pct'
    sl_atr_mult: float = 1.5
    sl_fixed_pct: float = 0.3
    rr_ratio: float = 2.0  # TP = entry ± (SL distance * rr_ratio)
    max_hold_bars: int = 48  # 4 hours

    # Overlap
    allow_concurrent: bool = False
    min_bars_between: int = 6  # 30 minutes


def run_strategy(config: StrategyConfig, start_bar: int = 0, end_bar: int = -1) -> list:
    """Run a strategy config and return list of Trade objects."""
    if end_bar == -1:
        end_bar = n

    trades = []
    last_trade_bar = -999
    active_trade = None

    rp = range_data[config.range_lookback_hours]['pos']
    rhi = range_data[config.range_lookback_hours]['hi']
    rlo = range_data[config.range_lookback_hours]['lo']
    age_lo = extreme_age_lo[config.range_lookback_hours]
    age_hi = extreme_age_hi[config.range_lookback_hours]
    biz_lo = bars_in_lo_zone[config.range_lookback_hours]
    biz_hi = bars_in_hi_zone[config.range_lookback_hours]

    warmup = config.range_lookback_hours * 12 + 50  # extra for indicators

    for i in range(max(warmup, start_bar), end_bar):
        # Check if active trade is resolved
        if active_trade is not None:
            if active_trade.exit_bar <= i:
                active_trade = None
            else:
                continue

        if not config.allow_concurrent and (i - last_trade_bar) < config.min_bars_between:
            continue

        if np.isnan(rp[i]) or np.isnan(atr14[i]):
            continue

        # Determine entry signals
        signals = []

        if config.entry_type in ('range_low', 'range_both'):
            if rp[i] < config.range_threshold:
                signals.append('LONG')

        if config.entry_type in ('range_high', 'range_both'):
            if rp[i] > (1.0 - config.range_threshold):
                signals.append('SHORT')

        if config.entry_type == '1h_trend':
            if not np.isnan(trend_1h[i]):
                if trend_1h[i] > 0.3:
                    signals.append('LONG')
                elif trend_1h[i] < -0.3:
                    signals.append('SHORT')

        if config.entry_type == 'displacement_reversal':
            atr_r = candle_range[i] / atr14[i] if atr14[i] > 0 else 0
            min_atr = config.min_displacement_atr or 2.0
            if atr_r > min_atr:
                if green[i]:
                    signals.append('SHORT')  # reversal
                else:
                    signals.append('LONG')   # reversal

        # Apply filters to each signal
        for direction in signals:
            if not _passes_filters(config, i, direction, rp, rhi, rlo, age_lo, age_hi, biz_lo, biz_hi):
                continue

            # Compute SL
            entry_price = closes[i]
            sl = _compute_sl(config, i, direction, entry_price, rlo, rhi)
            if sl is None:
                continue

            sl_dist = abs(entry_price - sl)
            if sl_dist < entry_price * 0.0001:  # minimum 0.01%
                continue

            # Compute TP
            if direction == 'LONG':
                tp = entry_price + sl_dist * config.rr_ratio
            else:
                tp = entry_price - sl_dist * config.rr_ratio

            trade = Trade(bar=i, direction=direction, entry=entry_price, sl=sl, tp=tp)
            trade = resolve_trade_1m(trade, config.max_hold_bars)
            trades.append(trade)

            last_trade_bar = i
            if not config.allow_concurrent:
                active_trade = trade
            break  # one trade per bar

    return trades


def _passes_filters(config, i, direction, rp, rhi, rlo, age_lo, age_hi, biz_lo, biz_hi):
    """Check all filters for a potential entry."""

    if direction == 'LONG':
        if config.min_extreme_age_hours is not None:
            if np.isnan(age_lo[i]) or age_lo[i] < config.min_extreme_age_hours:
                return False

        if config.min_bars_in_zone is not None:
            if biz_lo[i] < config.min_bars_in_zone:
                return False

        if config.require_trend_alignment:
            if np.isnan(trend_1h[i]) or trend_1h[i] < 0.1:
                return False

        if config.require_trend_counter:
            if np.isnan(trend_1h[i]) or trend_1h[i] > -0.1:
                return False

        if config.require_signal_confirmation:
            if not green[i]:
                return False

        if config.max_rsi_15m is not None:
            if np.isnan(rsi_15m_at_5m[i]) or rsi_15m_at_5m[i] > config.max_rsi_15m:
                return False

    else:  # SHORT
        if config.max_extreme_age_hours is not None:
            if np.isnan(age_hi[i]) or age_hi[i] > config.max_extreme_age_hours:
                return False

        if config.min_bars_in_zone is not None:
            if biz_hi[i] < config.min_bars_in_zone:
                return False

        if config.require_trend_alignment:
            if np.isnan(trend_1h[i]) or trend_1h[i] > -0.1:
                return False

        if config.require_trend_counter:
            if np.isnan(trend_1h[i]) or trend_1h[i] < 0.1:
                return False

        if config.require_signal_confirmation:
            if green[i]:
                return False

        if config.min_rsi_15m is not None:
            if np.isnan(rsi_15m_at_5m[i]) or rsi_15m_at_5m[i] < config.min_rsi_15m:
                return False

    if config.min_range_width_pct is not None:
        width = (rhi[i] - rlo[i]) / closes[i] * 100
        if width < config.min_range_width_pct:
            return False

    if config.exclude_asia:
        hour = pd.Timestamp(timestamps[i]).hour
        if hour < 8:
            return False

    return True


def _compute_sl(config, i, direction, entry, rlo, rhi):
    """Compute stop loss price."""
    if config.sl_method == 'atr':
        sl_dist = atr14[i] * config.sl_atr_mult
        if direction == 'LONG':
            return entry - sl_dist
        else:
            return entry + sl_dist

    elif config.sl_method == 'range_boundary':
        if direction == 'LONG':
            return rlo[i] - atr14[i] * 0.2  # just below range low
        else:
            return rhi[i] + atr14[i] * 0.2  # just above range high

    elif config.sl_method == 'fixed_pct':
        if direction == 'LONG':
            return entry * (1 - config.sl_fixed_pct / 100)
        else:
            return entry * (1 + config.sl_fixed_pct / 100)

    return None


def evaluate(trades, label="", days_total=None):
    """Evaluate trade results."""
    if days_total is None:
        days_total = days

    if not trades:
        print(f"  {label:45s} | NO TRADES")
        return None

    wins = [t for t in trades if t.result == 'WIN']
    losses = [t for t in trades if t.result == 'LOSS']
    timeouts = [t for t in trades if t.result == 'TIMEOUT']

    total = len(trades)
    wr = len(wins) / total * 100 if total > 0 else 0
    per_day = total / days_total if days_total > 0 else 0

    total_pnl = sum(t.pnl_pct for t in trades)
    avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
    avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0
    gross_win = sum(t.pnl_pct for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl_pct for t in losses)) if losses else 0.001
    pf = gross_win / gross_loss if gross_loss > 0 else 99

    # Apply 0.04% fee per trade (entry + exit)
    fee_per_trade = 0.08  # 0.04% * 2
    net_pnl = total_pnl - total * fee_per_trade

    # Hold time
    hold_bars = [t.exit_bar - t.bar for t in trades if t.exit_bar > 0]
    avg_hold = np.mean(hold_bars) * 5 if hold_bars else 0  # minutes

    print(f"  {label:45s} | {total:4d} ({per_day:4.1f}/d) | WR {wr:5.1f}% | PF {pf:5.2f} | "
          f"Net {net_pnl:+7.1f}% | AvgW {avg_win:+.2f}% AvgL {avg_loss:+.2f}% | "
          f"TO {len(timeouts):3d} | Hold {avg_hold:.0f}m")

    return {
        'label': label, 'trades': total, 'per_day': per_day, 'wr': wr,
        'pf': pf, 'net_pnl': net_pnl, 'avg_win': avg_win, 'avg_loss': avg_loss,
        'timeouts': len(timeouts), 'avg_hold_min': avg_hold,
    }


# ======================================================================
# STRATEGY DEFINITIONS
# ======================================================================

strategies = {}

# --- GROUP A: Range Position Baseline ---
strategies['A1_range_both_baseline'] = StrategyConfig(
    name="A1: Range both, baseline",
    entry_type='range_both', range_lookback_hours=24,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['A2_range_both_rr1.5'] = StrategyConfig(
    name="A2: Range both, RR 1.5",
    entry_type='range_both', range_lookback_hours=24,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=1.5,
)

strategies['A3_range_both_rr3'] = StrategyConfig(
    name="A3: Range both, RR 3.0",
    entry_type='range_both', range_lookback_hours=24,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=3.0,
)

strategies['A4_range_both_tight_sl'] = StrategyConfig(
    name="A4: Range both, tight SL (1.0 ATR)",
    entry_type='range_both', range_lookback_hours=24,
    sl_method='atr', sl_atr_mult=1.0, rr_ratio=2.0,
)

strategies['A5_range_both_wide_sl'] = StrategyConfig(
    name="A5: Range both, wide SL (2.0 ATR)",
    entry_type='range_both', range_lookback_hours=24,
    sl_method='atr', sl_atr_mult=2.0, rr_ratio=2.0,
)

strategies['A6_range_both_boundary_sl'] = StrategyConfig(
    name="A6: Range both, SL at range boundary",
    entry_type='range_both', range_lookback_hours=24,
    sl_method='range_boundary', rr_ratio=2.0,
)

# --- GROUP B: Range + Best Filters (from quality profiling) ---
strategies['B1_long_old_support'] = StrategyConfig(
    name="B1: Long only, old support (>8h)",
    entry_type='range_low', range_lookback_hours=24,
    min_extreme_age_hours=8,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['B2_short_consolidation'] = StrategyConfig(
    name="B2: Short only, zone consolidation (>=12)",
    entry_type='range_high', range_lookback_hours=24,
    min_bars_in_zone=12,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['B3_long_old_support_12h'] = StrategyConfig(
    name="B3: Long only, old support (>12h)",
    entry_type='range_low', range_lookback_hours=24,
    min_extreme_age_hours=12,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['B4_short_zone12_rr1.5'] = StrategyConfig(
    name="B4: Short zone>=12, RR 1.5",
    entry_type='range_high', range_lookback_hours=24,
    min_bars_in_zone=12,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=1.5,
)

strategies['B5_combined_asym'] = StrategyConfig(
    name="B5: Asymmetric L:old8h + S:zone12",
    entry_type='range_both', range_lookback_hours=24,
    min_extreme_age_hours=8,  # applies to longs
    min_bars_in_zone=12,      # applies to shorts
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

# --- GROUP C: Range + Trend Alignment ---
strategies['C1_range_trend_aligned'] = StrategyConfig(
    name="C1: Range + 1h trend aligned",
    entry_type='range_both', range_lookback_hours=24,
    require_trend_alignment=True,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['C2_range_trend_counter'] = StrategyConfig(
    name="C2: Range + 1h trend counter",
    entry_type='range_both', range_lookback_hours=24,
    require_trend_counter=True,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['C3_range_no_asia'] = StrategyConfig(
    name="C3: Range + exclude Asia",
    entry_type='range_both', range_lookback_hours=24,
    exclude_asia=True,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['C4_range_wide_range'] = StrategyConfig(
    name="C4: Range + range width > 1.5%",
    entry_type='range_both', range_lookback_hours=24,
    min_range_width_pct=1.5,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['C5_range_signal_confirm'] = StrategyConfig(
    name="C5: Range + signal candle confirms",
    entry_type='range_both', range_lookback_hours=24,
    require_signal_confirmation=True,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

# --- GROUP D: Different Lookbacks ---
strategies['D1_range_12h'] = StrategyConfig(
    name="D1: Range 12h lookback",
    entry_type='range_both', range_lookback_hours=12,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['D2_range_48h'] = StrategyConfig(
    name="D2: Range 48h lookback",
    entry_type='range_both', range_lookback_hours=48,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

# --- GROUP E: Non-Range Strategies ---
strategies['E1_1h_trend_only'] = StrategyConfig(
    name="E1: 1h trend only",
    entry_type='1h_trend',
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
    min_bars_between=12,  # 1 hour between trades
)

strategies['E2_displacement_reversal'] = StrategyConfig(
    name="E2: Displacement reversal (>2x ATR)",
    entry_type='displacement_reversal',
    min_displacement_atr=2.0,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['E3_displacement_3x'] = StrategyConfig(
    name="E3: Displacement reversal (>3x ATR)",
    entry_type='displacement_reversal',
    min_displacement_atr=3.0,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

# --- GROUP F: Compound Strategies ---
strategies['F1_old_support_wide_range'] = StrategyConfig(
    name="F1: Old support + wide range",
    entry_type='range_low', range_lookback_hours=24,
    min_extreme_age_hours=8, min_range_width_pct=1.5,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['F2_zone_consol_no_asia'] = StrategyConfig(
    name="F2: Zone consolidation + no Asia",
    entry_type='range_high', range_lookback_hours=24,
    min_bars_in_zone=12, exclude_asia=True,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['F3_best_combo_long'] = StrategyConfig(
    name="F3: Best long (old8h + wide + noAsia)",
    entry_type='range_low', range_lookback_hours=24,
    min_extreme_age_hours=8, min_range_width_pct=1.5, exclude_asia=True,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['F4_best_combo_short'] = StrategyConfig(
    name="F4: Best short (zone12 + noAsia)",
    entry_type='range_high', range_lookback_hours=24,
    min_bars_in_zone=12, exclude_asia=True,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['F5_48h_old_support'] = StrategyConfig(
    name="F5: 48h range + old support (>12h)",
    entry_type='range_low', range_lookback_hours=48,
    min_extreme_age_hours=12,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=2.0,
)

strategies['F6_boundary_sl_old_support'] = StrategyConfig(
    name="F6: Old support + range boundary SL",
    entry_type='range_low', range_lookback_hours=24,
    min_extreme_age_hours=8,
    sl_method='range_boundary', rr_ratio=2.0,
)

strategies['F7_old_support_rr1.5'] = StrategyConfig(
    name="F7: Old support + RR 1.5",
    entry_type='range_low', range_lookback_hours=24,
    min_extreme_age_hours=8,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=1.5,
)

strategies['F8_old_support_rr3'] = StrategyConfig(
    name="F8: Old support + RR 3.0",
    entry_type='range_low', range_lookback_hours=24,
    min_extreme_age_hours=8,
    sl_method='atr', sl_atr_mult=1.5, rr_ratio=3.0,
)


# ======================================================================
# RUN ALL STRATEGIES
# ======================================================================

print("=" * 140)
print("FULL PERIOD RESULTS (365 days)")
print("=" * 140)
print(f"  {'Strategy':45s} | {'Trades':>14s} | {'WR':>7s} | {'PF':>6s} | {'Net PnL':>9s} | {'AvgW / AvgL':>18s} | {'TO':>5s} | {'Hold':>6s}")
print(f"  {'-'*45}-+-{'-'*14}-+-{'-'*7}-+-{'-'*6}-+-{'-'*9}-+-{'-'*18}-+-{'-'*5}-+-{'-'*6}")

all_results = {}
for key in sorted(strategies.keys()):
    config = strategies[key]
    trades = run_strategy(config)
    result = evaluate(trades, config.name)
    all_results[key] = {'config': config, 'trades': trades, 'result': result}

# ======================================================================
# TRAIN / TEST SPLIT
# ======================================================================

print("\n\n" + "=" * 140)
print("TRAIN/TEST SPLIT")
print("=" * 140)

# Filter to strategies with >50 total trades
interesting = {k: v for k, v in all_results.items()
               if v['result'] and v['result']['trades'] > 50}

print(f"\n  {'Strategy':45s} | {'Train WR':>9s} {'(N)':>6s} | {'Test WR':>9s} {'(N)':>6s} | {'Gap':>6s} | {'Train PnL':>10s} | {'Test PnL':>10s}")
print(f"  {'-'*45}-+-{'-'*16}-+-{'-'*16}-+-{'-'*6}-+-{'-'*10}-+-{'-'*10}")

for key in sorted(interesting.keys()):
    config = interesting[key]['config']
    all_trades = interesting[key]['trades']

    train_trades = [t for t in all_trades if t.bar < mid]
    test_trades = [t for t in all_trades if t.bar >= mid]

    if len(train_trades) < 20 or len(test_trades) < 20:
        continue

    train_days = mid / 288
    test_days = (n - mid) / 288

    train_wins = len([t for t in train_trades if t.result == 'WIN'])
    test_wins = len([t for t in test_trades if t.result == 'WIN'])
    train_wr = train_wins / len(train_trades) * 100
    test_wr = test_wins / len(test_trades) * 100
    gap = test_wr - train_wr

    train_pnl = sum(t.pnl_pct for t in train_trades) - len(train_trades) * 0.08
    test_pnl = sum(t.pnl_pct for t in test_trades) - len(test_trades) * 0.08

    print(f"  {config.name:45s} | {train_wr:8.1f}% ({len(train_trades):4d}) | {test_wr:8.1f}% ({len(test_trades):4d}) | {gap:+5.1f}% | {train_pnl:+9.1f}% | {test_pnl:+9.1f}%")


# ======================================================================
# MONTHLY BREAKDOWN — TOP STRATEGIES
# ======================================================================

print("\n\n" + "=" * 140)
print("MONTHLY BREAKDOWN — TOP 5 BY NET PnL")
print("=" * 140)

# Sort by net PnL
ranked = sorted(
    [(k, v) for k, v in all_results.items() if v['result'] and v['result']['net_pnl'] > -999],
    key=lambda x: x[1]['result']['net_pnl'], reverse=True
)[:5]

for key, data in ranked:
    config = data['config']
    trades = data['trades']
    print(f"\n  {config.name}:")

    months = {}
    for t in trades:
        month = pd.Timestamp(timestamps[t.bar]).strftime('%Y-%m')
        if month not in months:
            months[month] = []
        months[month].append(t)

    print(f"    {'Month':>8s} | {'Trades':>6s} | {'WR':>6s} | {'PnL':>8s} | {'W':>3s}/{'-':>3s}/{' TO':>3s}")
    for month in sorted(months.keys()):
        mt = months[month]
        w = len([t for t in mt if t.result == 'WIN'])
        l = len([t for t in mt if t.result == 'LOSS'])
        to = len([t for t in mt if t.result == 'TIMEOUT'])
        wr = w / len(mt) * 100
        pnl = sum(t.pnl_pct for t in mt) - len(mt) * 0.08
        print(f"    {month:>8s} | {len(mt):5d} | {wr:5.1f}% | {pnl:+7.2f}% | {w:3d}/{l:3d}/{to:3d}")


print("\n" + "=" * 140)
print("A/B TESTING COMPLETE")
print("=" * 140)
