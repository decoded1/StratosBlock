"""
A/B Testing Round 5 — New Strategy Families

8 fundamentally different strategy families, all untested:
  F1: Displacement Shakeout (huge candle against trend → fade)
  F2: 15m RSI Momentum Continuation (ride momentum, not reversal)
  F3: Volatility Expansion Breakout (squeeze → first big move)
  F4: Session Open Breakout (US session first-hour range)
  F5: Structure Break + Retest (BOS → pullback to broken level)
  F6: VWAP Reversion (mean-revert to VWAP with trend filter)
  F7: MACD Momentum Crossover (classic, with trend filter)
  F8: Consolidation Breakout (tight range → strong candle)

Methodology: TRAIN-first. All sweeps on first 50%, test set untouched until final validation.
"""

import numpy as np
import pandas as pd
from src.data_loader import load_data
from dataclasses import dataclass
from typing import Optional

DATA_PATH = "price_data/BTCUSDT_1m_20250203_20260202.feather"

# ======================================================================
# DATA LOADING
# ======================================================================

print("Loading data...")
df_1m = load_data(DATA_PATH, timeframe=None)
df_5m = load_data(DATA_PATH, timeframe='5min')
df_15m = load_data(DATA_PATH, timeframe='15min')
df_1h = load_data(DATA_PATH, timeframe='1h')

n = len(df_5m)
mid = n // 2
days = n / 288
train_days = mid / 288
test_days = (n - mid) / 288

opens = df_5m['open'].values
highs = df_5m['high'].values
lows = df_5m['low'].values
closes = df_5m['close'].values
volumes = df_5m['volume'].values
timestamps = df_5m['timestamp'].values

green = closes > opens
candle_range = highs - lows
body = np.abs(closes - opens)

print(f"  5m bars: {n} | Train: 0-{mid} ({train_days:.0f}d) | Test: {mid}-{n} ({test_days:.0f}d)")

# ======================================================================
# EXISTING INDICATORS (from ab_test_r2)
# ======================================================================

print("  Computing indicators...")

# ATR 14
atr14 = np.full(n, np.nan)
for i in range(1, n):
    tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    if i < 14:
        continue
    elif i == 14:
        atr14[i] = np.mean([max(highs[j] - lows[j], abs(highs[j] - closes[j-1]), abs(lows[j] - closes[j-1])) for j in range(1, 15)])
    else:
        atr14[i] = (atr14[i-1] * 13 + tr) / 14

# RSI 14 on 5m
gains_5m = np.zeros(n)
losses_5m = np.zeros(n)
for i in range(1, n):
    change = closes[i] - closes[i-1]
    if change > 0: gains_5m[i] = change
    else: losses_5m[i] = -change
avg_g = np.full(n, np.nan)
avg_l = np.full(n, np.nan)
rsi_5m = np.full(n, np.nan)
avg_g[14] = np.mean(gains_5m[1:15])
avg_l[14] = np.mean(losses_5m[1:15])
if avg_l[14] > 0: rsi_5m[14] = 100 - 100 / (1 + avg_g[14] / avg_l[14])
for i in range(15, n):
    avg_g[i] = (avg_g[i-1] * 13 + gains_5m[i]) / 14
    avg_l[i] = (avg_l[i-1] * 13 + losses_5m[i]) / 14
    if avg_l[i] > 0: rsi_5m[i] = 100 - 100 / (1 + avg_g[i] / avg_l[i])
    else: rsi_5m[i] = 100

# EMA20 on 5m
ema20_5m = np.full(n, np.nan)
ema20_5m[19] = np.mean(closes[:20])
for i in range(20, n): ema20_5m[i] = closes[i] * (2/21) + ema20_5m[i-1] * (19/21)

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
if avg_l15[14] > 0: rsi_15m[14] = 100 - 100 / (1 + avg_g15[14] / avg_l15[14])
for i in range(15, n_15m):
    avg_g15[i] = (avg_g15[i-1] * 13 + gains_15m[i]) / 14
    avg_l15[i] = (avg_l15[i-1] * 13 + losses_15m[i]) / 14
    if avg_l15[i] > 0: rsi_15m[i] = 100 - 100 / (1 + avg_g15[i] / avg_l15[i])
    else: rsi_15m[i] = 100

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

# 1h EMA20 trend
closes_1h = df_1h['close'].values
n_1h = len(closes_1h)
ema20_1h = np.full(n_1h, np.nan)
ema20_1h[19] = np.mean(closes_1h[:20])
for i in range(20, n_1h): ema20_1h[i] = closes_1h[i] * (2/21) + ema20_1h[i-1] * (19/21)

ts_1h = df_1h['timestamp'].values
ts_1h_lookup = {ts: i for i, ts in enumerate(ts_1h)}
trend_1h = np.full(n, np.nan)
for i in range(n):
    ts = timestamps[i]
    parent = ts - (ts - ts_1h[0]) % np.timedelta64(1, 'h')
    if parent in ts_1h_lookup:
        idx = ts_1h_lookup[parent]
        if idx < n_1h and not np.isnan(ema20_1h[idx]):
            trend_1h[i] = (closes_1h[idx] - ema20_1h[idx]) / ema20_1h[idx] * 100

# 1m lookup
ts_1m = df_1m['timestamp'].values
closes_1m = df_1m['close'].values
highs_1m = df_1m['high'].values
lows_1m = df_1m['low'].values
ts_1m_lookup = {}
for i, ts in enumerate(ts_1m):
    ts_1m_lookup[ts] = i

# ======================================================================
# NEW INDICATORS
# ======================================================================

print("  Computing new indicators...")

# --- MACD (12, 26, 9) on 5m ---
ema12 = np.full(n, np.nan)
ema26 = np.full(n, np.nan)
ema12[11] = np.mean(closes[:12])
ema26[25] = np.mean(closes[:26])
for i in range(12, n): ema12[i] = closes[i] * (2/13) + ema12[i-1] * (11/13)
for i in range(26, n): ema26[i] = closes[i] * (2/27) + ema26[i-1] * (25/27)

macd_line = np.full(n, np.nan)
for i in range(26, n):
    if not np.isnan(ema12[i]) and not np.isnan(ema26[i]):
        macd_line[i] = ema12[i] - ema26[i]

macd_signal = np.full(n, np.nan)
first_valid = 26 + 8  # need 9 MACD values
if first_valid < n:
    macd_signal[first_valid] = np.mean(macd_line[26:first_valid+1])
    for i in range(first_valid + 1, n):
        if not np.isnan(macd_line[i]) and not np.isnan(macd_signal[i-1]):
            macd_signal[i] = macd_line[i] * (2/10) + macd_signal[i-1] * (8/10)

macd_hist = np.full(n, np.nan)
for i in range(n):
    if not np.isnan(macd_line[i]) and not np.isnan(macd_signal[i]):
        macd_hist[i] = macd_line[i] - macd_signal[i]

# MACD crossover detection
macd_cross_bull = np.zeros(n, dtype=bool)
macd_cross_bear = np.zeros(n, dtype=bool)
for i in range(1, n):
    if (not np.isnan(macd_hist[i]) and not np.isnan(macd_hist[i-1])):
        if macd_hist[i] > 0 and macd_hist[i-1] <= 0:
            macd_cross_bull[i] = True
        elif macd_hist[i] < 0 and macd_hist[i-1] >= 0:
            macd_cross_bear[i] = True

# --- VWAP (reset daily at 00:00 UTC) ---
vwap = np.full(n, np.nan)
cum_pv = 0.0
cum_vol = 0.0
prev_day = None
for i in range(n):
    ts = timestamps[i]
    day = ts.astype('datetime64[D]')
    if day != prev_day:
        cum_pv = 0.0
        cum_vol = 0.0
        prev_day = day
    typical = (highs[i] + lows[i] + closes[i]) / 3
    cum_pv += typical * volumes[i]
    cum_vol += volumes[i]
    if cum_vol > 0:
        vwap[i] = cum_pv / cum_vol

# --- ATR percentile (rolling 200-bar window) ---
atr_pctile = np.full(n, np.nan)
for i in range(214, n):  # 200 + 14 warmup
    window = atr14[i-199:i+1]
    valid = window[~np.isnan(window)]
    if len(valid) > 50:
        atr_pctile[i] = np.sum(valid <= atr14[i]) / len(valid) * 100

# --- Consolidation detector (rolling range / close) ---
consol_range_6 = np.full(n, np.nan)
consol_range_8 = np.full(n, np.nan)
for i in range(6, n):
    consol_range_6[i] = (np.max(highs[i-5:i+1]) - np.min(lows[i-5:i+1])) / closes[i] * 100
for i in range(8, n):
    consol_range_8[i] = (np.max(highs[i-7:i+1]) - np.min(lows[i-7:i+1])) / closes[i] * 100

# --- ZigZag swing points (lightweight) ---
# Find local swing highs/lows using lookback of 12 bars (1 hour)
swing_highs = np.zeros(n, dtype=bool)  # True if bar is a confirmed swing high
swing_lows = np.zeros(n, dtype=bool)
swing_hi_price = np.full(n, np.nan)  # price of most recent swing high
swing_lo_price = np.full(n, np.nan)  # price of most recent swing low
swing_hi_bar = np.full(n, -1, dtype=int)
swing_lo_bar = np.full(n, -1, dtype=int)

for lookback in [12]:  # 1 hour of 5m bars
    last_sh_price = np.nan
    last_sl_price = np.nan
    last_sh_bar = -1
    last_sl_bar = -1

    for i in range(lookback, n):
        # Check if bar i-lookback is a swing high (highest in window)
        check = i - lookback
        if check >= lookback:
            window_hi = highs[check - lookback:check + 1]
            if highs[check] == np.max(window_hi):
                swing_highs[check] = True
                last_sh_price = highs[check]
                last_sh_bar = check
            window_lo = lows[check - lookback:check + 1]
            if lows[check] == np.min(window_lo):
                swing_lows[check] = True
                last_sl_price = lows[check]
                last_sl_bar = check

        swing_hi_price[i] = last_sh_price
        swing_lo_price[i] = last_sl_price
        swing_hi_bar[i] = last_sh_bar
        swing_lo_bar[i] = last_sl_bar

# Track second-most-recent swing for structure break detection
prev_swing_hi = np.full(n, np.nan)
prev_swing_lo = np.full(n, np.nan)
sh_history = []
sl_history = []
for i in range(n):
    if swing_highs[i]:
        sh_history.append(highs[i])
    if swing_lows[i]:
        sl_history.append(lows[i])
    if len(sh_history) >= 2:
        prev_swing_hi[i] = sh_history[-2]
    if len(sl_history) >= 2:
        prev_swing_lo[i] = sl_history[-2]

# --- Session mapping (hour of day UTC) ---
hour_of_day = np.zeros(n, dtype=int)
for i in range(n):
    hour_of_day[i] = (timestamps[i] - timestamps[i].astype('datetime64[D]')) // np.timedelta64(1, 'h')

# Session open ranges (computed per day)
# US open: 13:00-14:00 UTC, London open: 08:00-09:00 UTC
us_open_high = np.full(n, np.nan)
us_open_low = np.full(n, np.nan)
us_open_defined = np.zeros(n, dtype=bool)

london_open_high = np.full(n, np.nan)
london_open_low = np.full(n, np.nan)
london_open_defined = np.zeros(n, dtype=bool)

prev_day2 = None
day_start_idx = 0
for i in range(n):
    day = timestamps[i].astype('datetime64[D]')
    if day != prev_day2:
        prev_day2 = day
        day_start_idx = i
        # Compute opening ranges for this day from the previous bars
        # Look back in the same day
        us_hi, us_lo = np.nan, np.nan
        lon_hi, lon_lo = np.nan, np.nan

    h = hour_of_day[i]

    # Accumulate US open range (13:00-14:00)
    if h == 13:
        if np.isnan(us_hi):
            us_hi = highs[i]
            us_lo = lows[i]
        else:
            us_hi = max(us_hi, highs[i])
            us_lo = min(us_lo, lows[i])

    # After US open hour, the range is set
    if h >= 14 and not np.isnan(us_hi):
        us_open_high[i] = us_hi
        us_open_low[i] = us_lo
        us_open_defined[i] = True

    # Accumulate London open range (08:00-09:00)
    if h == 8:
        if np.isnan(lon_hi):
            lon_hi = highs[i]
            lon_lo = lows[i]
        else:
            lon_hi = max(lon_hi, highs[i])
            lon_lo = min(lon_lo, lows[i])

    if h >= 9 and not np.isnan(lon_hi):
        london_open_high[i] = lon_hi
        london_open_low[i] = lon_lo
        london_open_defined[i] = True

# --- Displacement candle detection ---
disp_bull = np.zeros(n, dtype=bool)  # huge green candle
disp_bear = np.zeros(n, dtype=bool)  # huge red candle
for i in range(15, n):
    if not np.isnan(atr14[i]) and atr14[i] > 0:
        cr = candle_range[i]
        if cr > 0:
            if closes[i] > opens[i] and cr >= 3 * atr14[i]:
                disp_bull[i] = True
            elif closes[i] < opens[i] and cr >= 3 * atr14[i]:
                disp_bear[i] = True

print("  All indicators ready.\n")


# ======================================================================
# TRADE ENGINE (same as ab_test_r2)
# ======================================================================

@dataclass
class Trade:
    bar: int
    direction: str
    entry: float
    sl: float
    tp: float
    exit_bar: int = -1
    exit_price: float = 0.0
    result: str = ''
    pnl_pct: float = 0.0


def resolve_trade(trade, max_bars=48):
    """Resolve trade using 1m data."""
    for offset in range(1, max_bars + 1):
        bar_5m = trade.bar + offset
        if bar_5m >= n:
            break

        bar_ts = timestamps[bar_5m]
        for minute in range(5):
            ts_target = bar_ts + np.timedelta64(minute, 'm')
            if ts_target not in ts_1m_lookup:
                continue
            idx = ts_1m_lookup[ts_target]

            if trade.direction == 'LONG':
                if lows_1m[idx] <= trade.sl:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.sl
                    trade.result = 'LOSS'
                    trade.pnl_pct = (trade.sl - trade.entry) / trade.entry * 100
                    return trade
                if highs_1m[idx] >= trade.tp:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.tp
                    trade.result = 'WIN'
                    trade.pnl_pct = (trade.tp - trade.entry) / trade.entry * 100
                    return trade
            else:
                if highs_1m[idx] >= trade.sl:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.sl
                    trade.result = 'LOSS'
                    trade.pnl_pct = (trade.entry - trade.sl) / trade.entry * 100
                    return trade
                if lows_1m[idx] <= trade.tp:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.tp
                    trade.result = 'WIN'
                    trade.pnl_pct = (trade.entry - trade.tp) / trade.entry * 100
                    return trade

    # Timeout
    last_bar = min(trade.bar + max_bars, n - 1)
    trade.exit_bar = last_bar
    trade.exit_price = closes[last_bar]
    trade.result = 'TIMEOUT'
    if trade.direction == 'LONG':
        trade.pnl_pct = (closes[last_bar] - trade.entry) / trade.entry * 100
    else:
        trade.pnl_pct = (trade.entry - closes[last_bar]) / trade.entry * 100
    return trade


def run_strat(entry_fn, sl_fn, tp_fn, max_hold=48, min_gap=12, start=0, end=-1):
    if end == -1:
        end = n
    trades = []
    last_bar = -999
    active_end = -1

    for i in range(max(300, start), end):
        if i < active_end:
            continue
        if i - last_bar < min_gap:
            continue

        direction = entry_fn(i)
        if direction is None:
            continue

        entry = closes[i]
        sl = sl_fn(i, direction, entry)
        if sl is None:
            continue
        tp = tp_fn(i, direction, entry, sl)
        if tp is None:
            continue

        if direction == 'LONG' and (sl >= entry or tp <= entry):
            continue
        if direction == 'SHORT' and (sl <= entry or tp >= entry):
            continue

        trade = Trade(bar=i, direction=direction, entry=entry, sl=sl, tp=tp)
        trade = resolve_trade(trade, max_hold)
        trades.append(trade)
        last_bar = i
        active_end = trade.exit_bar

    return trades


def evaluate(trades, label="", days_total=None):
    if days_total is None:
        days_total = days
    if not trades:
        print(f"  {label:55s} | NO TRADES")
        return None

    total = len(trades)
    wins = [t for t in trades if t.result == 'WIN']
    losses = [t for t in trades if t.result == 'LOSS']
    timeouts = [t for t in trades if t.result == 'TIMEOUT']

    wr = len(wins) / total * 100
    per_day = total / days_total

    gross_win = sum(t.pnl_pct for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl_pct for t in losses)) if losses else 0.001
    pf = gross_win / gross_loss

    avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
    avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0

    fee = 0.08
    net_pnl = sum(t.pnl_pct for t in trades) - total * fee
    hold = np.mean([t.exit_bar - t.bar for t in trades]) * 5

    print(f"  {label:55s} | {total:4d} ({per_day:4.1f}/d) | WR {wr:5.1f}% | PF {pf:5.2f} | "
          f"Net {net_pnl:+8.1f}% | AvgW {avg_win:+.3f}% AvgL {avg_loss:+.3f}% | "
          f"TO {len(timeouts):3d} | Hold {hold:.0f}m")

    return {
        'label': label, 'trades': total, 'per_day': per_day, 'wr': wr,
        'pf': pf, 'net_pnl': net_pnl, 'avg_win': avg_win, 'avg_loss': avg_loss,
        'timeouts': len(timeouts), 'avg_hold_min': hold,
    }


# ======================================================================
# HELPER SL/TP FUNCTIONS
# ======================================================================

def atr_sl(mult):
    def fn(i, d, e):
        if np.isnan(atr14[i]): return None
        return e - atr14[i] * mult if d == 'LONG' else e + atr14[i] * mult
    return fn

def rr_tp(rr):
    def fn(i, d, e, sl):
        dist = abs(e - sl)
        return e + dist * rr if d == 'LONG' else e - dist * rr
    return fn


# ======================================================================
# PHASE A: RUN ALL STRATEGIES ON TRAIN SET ONLY
# ======================================================================

TRAIN_END = mid
print("=" * 150)
print(f"PHASE A: All strategies on TRAIN set (bars 0-{mid}, {train_days:.0f} days)")
print("=" * 150)


# ------ FAMILY 1: Displacement Shakeout ------
print(f"\n--- F1: Displacement Shakeout (huge candle against trend → fade) ---")

def f1_entry(atr_mult, trend_thresh):
    def fn(i):
        if np.isnan(trend_1h[i]) or np.isnan(atr14[i]) or atr14[i] == 0:
            return None
        cr = candle_range[i]
        # Bullish shakeout: trend is up, huge red candle → LONG
        if trend_1h[i] > trend_thresh and closes[i] < opens[i] and cr >= atr_mult * atr14[i]:
            return 'LONG'
        # Bearish shakeout: trend is down, huge green candle → SHORT
        if trend_1h[i] < -trend_thresh and closes[i] > opens[i] and cr >= atr_mult * atr14[i]:
            return 'SHORT'
        return None
    return fn

for atr_mult in [2, 3, 4]:
    for rr in [1.5, 2.0]:
        trades = run_strat(f1_entry(atr_mult, 0.3), atr_sl(1.5), rr_tp(rr),
                           max_hold=48, min_gap=12, end=TRAIN_END)
        evaluate(trades, f"F1: disp>{atr_mult}xATR trend>0.3% RR={rr}", train_days)

# Also try with structural SL (behind the displacement candle)
def f1_struct_sl(i, d, e):
    if d == 'LONG':
        return lows[i] - atr14[i] * 0.2 if not np.isnan(atr14[i]) else None
    else:
        return highs[i] + atr14[i] * 0.2 if not np.isnan(atr14[i]) else None

for atr_mult in [2, 3]:
    trades = run_strat(f1_entry(atr_mult, 0.3), f1_struct_sl, rr_tp(2.0),
                       max_hold=48, min_gap=12, end=TRAIN_END)
    evaluate(trades, f"F1: disp>{atr_mult}xATR structSL RR=2.0", train_days)


# ------ FAMILY 2: 15m RSI Momentum Continuation ------
print(f"\n--- F2: 15m RSI Momentum Continuation ---")

def f2_entry(rsi_thresh):
    def fn(i):
        r = rsi_15m_at_5m[i]
        if np.isnan(r): return None
        if r < rsi_thresh: return 'SHORT'  # momentum continues down
        if r > (100 - rsi_thresh): return 'LONG'  # momentum continues up
        return None
    return fn

for thresh in [25, 30, 35]:
    for rr in [1.0, 1.5]:
        for hold in [6, 12]:  # 30min or 60min max hold
            trades = run_strat(f2_entry(thresh), atr_sl(0.75), rr_tp(rr),
                               max_hold=hold, min_gap=6, end=TRAIN_END)
            evaluate(trades, f"F2: 15mRSI<{thresh} SL=0.75ATR RR={rr} hold={hold*5}m", train_days)

# With trend filter
def f2_trend_entry(rsi_thresh, trend_thresh):
    def fn(i):
        r = rsi_15m_at_5m[i]
        t = trend_1h[i]
        if np.isnan(r) or np.isnan(t): return None
        if r < rsi_thresh and t < -trend_thresh: return 'SHORT'
        if r > (100 - rsi_thresh) and t > trend_thresh: return 'LONG'
        return None
    return fn

for thresh in [25, 30]:
    trades = run_strat(f2_trend_entry(thresh, 0.3), atr_sl(0.75), rr_tp(1.5),
                       max_hold=12, min_gap=6, end=TRAIN_END)
    evaluate(trades, f"F2: 15mRSI<{thresh}+trend SL=0.75 RR=1.5 hold=60m", train_days)


# ------ FAMILY 3: Volatility Expansion Breakout ------
print(f"\n--- F3: Volatility Expansion Breakout ---")

def f3_entry(squeeze_bars, breakout_mult):
    def fn(i):
        if np.isnan(atr_pctile[i]) or np.isnan(atr14[i]) or atr14[i] == 0:
            return None
        # Check squeeze: ATR below 40th percentile for squeeze_bars
        in_squeeze = True
        for j in range(1, squeeze_bars + 1):
            if i - j < 0 or np.isnan(atr_pctile[i-j]) or atr_pctile[i-j] > 40:
                in_squeeze = False
                break
        if not in_squeeze:
            return None
        # Current bar must be a breakout (large range)
        if candle_range[i] >= breakout_mult * atr14[i]:
            if closes[i] > opens[i]:
                return 'LONG'
            else:
                return 'SHORT'
        return None
    return fn

for sq_bars in [4, 6, 8]:
    for bo_mult in [1.5, 2.0]:
        for rr in [1.5, 2.0]:
            trades = run_strat(f3_entry(sq_bars, bo_mult), atr_sl(1.5), rr_tp(rr),
                               max_hold=48, min_gap=12, end=TRAIN_END)
            evaluate(trades, f"F3: squeeze>{sq_bars}bars break>{bo_mult}xATR RR={rr}", train_days)


# ------ FAMILY 4: Session Open Breakout ------
print(f"\n--- F4: Session Open Breakout ---")

def f4_us_entry(i):
    if not us_open_defined[i]: return None
    h = hour_of_day[i]
    if h < 14 or h > 20: return None  # Only trade during US session
    if closes[i] > us_open_high[i]: return 'LONG'
    if closes[i] < us_open_low[i]: return 'SHORT'
    return None

def f4_london_entry(i):
    if not london_open_defined[i]: return None
    h = hour_of_day[i]
    if h < 9 or h > 16: return None  # Only trade during London session
    if closes[i] > london_open_high[i]: return 'LONG'
    if closes[i] < london_open_low[i]: return 'SHORT'
    return None

def f4_range_sl(session='us'):
    def fn(i, d, e):
        if session == 'us':
            if not us_open_defined[i]: return None
            if d == 'LONG':
                return us_open_low[i]
            else:
                return us_open_high[i]
        else:
            if not london_open_defined[i]: return None
            if d == 'LONG':
                return london_open_low[i]
            else:
                return london_open_high[i]
    return fn

for rr in [1.0, 1.5, 2.0]:
    trades = run_strat(f4_us_entry, f4_range_sl('us'), rr_tp(rr),
                       max_hold=48, min_gap=24, end=TRAIN_END)
    evaluate(trades, f"F4: US open breakout rangeSL RR={rr}", train_days)

for rr in [1.0, 1.5, 2.0]:
    trades = run_strat(f4_london_entry, f4_range_sl('london'), rr_tp(rr),
                       max_hold=48, min_gap=24, end=TRAIN_END)
    evaluate(trades, f"F4: London open breakout rangeSL RR={rr}", train_days)

# With trend filter
def f4_us_trend_entry(i):
    if not us_open_defined[i]: return None
    if np.isnan(trend_1h[i]): return None
    h = hour_of_day[i]
    if h < 14 or h > 20: return None
    if closes[i] > us_open_high[i] and trend_1h[i] > 0.3: return 'LONG'
    if closes[i] < us_open_low[i] and trend_1h[i] < -0.3: return 'SHORT'
    return None

for rr in [1.5, 2.0]:
    trades = run_strat(f4_us_trend_entry, f4_range_sl('us'), rr_tp(rr),
                       max_hold=48, min_gap=24, end=TRAIN_END)
    evaluate(trades, f"F4: US open+trend rangeSL RR={rr}", train_days)


# ------ FAMILY 5: Structure Break + Retest ------
print(f"\n--- F5: Structure Break + Retest (BOS → pullback to level) ---")

# Track BOS events
bos_bull = np.zeros(n, dtype=bool)  # close broke above prev swing high
bos_bear = np.zeros(n, dtype=bool)  # close broke below prev swing low
bos_bull_level = np.full(n, np.nan)
bos_bear_level = np.full(n, np.nan)

for i in range(1, n):
    if not np.isnan(swing_hi_price[i]):
        if closes[i] > swing_hi_price[i] and closes[i-1] <= swing_hi_price[i]:
            bos_bull[i] = True
            bos_bull_level[i] = swing_hi_price[i]
    if not np.isnan(swing_lo_price[i]):
        if closes[i] < swing_lo_price[i] and closes[i-1] >= swing_lo_price[i]:
            bos_bear[i] = True
            bos_bear_level[i] = swing_lo_price[i]

# Forward-fill BOS levels for retest detection
last_bull_bos = np.nan
last_bull_bos_bar = -999
last_bear_bos = np.nan
last_bear_bos_bar = -999
active_bull_bos = np.full(n, np.nan)
active_bear_bos = np.full(n, np.nan)
active_bull_bos_bar = np.full(n, -1, dtype=int)
active_bear_bos_bar = np.full(n, -1, dtype=int)

for i in range(n):
    if bos_bull[i]:
        last_bull_bos = bos_bull_level[i]
        last_bull_bos_bar = i
    if bos_bear[i]:
        last_bear_bos = bos_bear_level[i]
        last_bear_bos_bar = i
    active_bull_bos[i] = last_bull_bos
    active_bear_bos[i] = last_bear_bos
    active_bull_bos_bar[i] = last_bull_bos_bar
    active_bear_bos_bar[i] = last_bear_bos_bar

def f5_entry(max_retest_bars):
    def fn(i):
        # Bullish: BOS happened recently, price retested the broken level
        if not np.isnan(active_bull_bos[i]):
            bars_since = i - active_bull_bos_bar[i]
            if 2 <= bars_since <= max_retest_bars:
                level = active_bull_bos[i]
                # Retest: low touched or dipped below the BOS level, close above
                if lows[i] <= level * 1.001 and closes[i] > level:
                    return 'LONG'

        # Bearish: BOS happened recently, price retested the broken level
        if not np.isnan(active_bear_bos[i]):
            bars_since = i - active_bear_bos_bar[i]
            if 2 <= bars_since <= max_retest_bars:
                level = active_bear_bos[i]
                if highs[i] >= level * 0.999 and closes[i] < level:
                    return 'SHORT'
        return None
    return fn

def f5_struct_sl(i, d, e):
    """SL behind the swing that was broken."""
    if d == 'LONG':
        if not np.isnan(swing_lo_price[i]):
            return swing_lo_price[i] - atr14[i] * 0.2 if not np.isnan(atr14[i]) else None
    else:
        if not np.isnan(swing_hi_price[i]):
            return swing_hi_price[i] + atr14[i] * 0.2 if not np.isnan(atr14[i]) else None
    return None

for max_bars in [12, 24, 48]:
    for rr in [1.5, 2.0, 3.0]:
        trades = run_strat(f5_entry(max_bars), f5_struct_sl, rr_tp(rr),
                           max_hold=48, min_gap=12, end=TRAIN_END)
        evaluate(trades, f"F5: BOS retest<{max_bars*5}m structSL RR={rr}", train_days)

# With trend filter
def f5_trend_entry(max_retest_bars, trend_thresh):
    def fn(i):
        if np.isnan(trend_1h[i]): return None
        if not np.isnan(active_bull_bos[i]) and trend_1h[i] > trend_thresh:
            bars_since = i - active_bull_bos_bar[i]
            if 2 <= bars_since <= max_retest_bars:
                level = active_bull_bos[i]
                if lows[i] <= level * 1.001 and closes[i] > level:
                    return 'LONG'
        if not np.isnan(active_bear_bos[i]) and trend_1h[i] < -trend_thresh:
            bars_since = i - active_bear_bos_bar[i]
            if 2 <= bars_since <= max_retest_bars:
                level = active_bear_bos[i]
                if highs[i] >= level * 0.999 and closes[i] < level:
                    return 'SHORT'
        return None
    return fn

for max_bars in [12, 24]:
    for rr in [2.0, 3.0]:
        trades = run_strat(f5_trend_entry(max_bars, 0.3), f5_struct_sl, rr_tp(rr),
                           max_hold=48, min_gap=12, end=TRAIN_END)
        evaluate(trades, f"F5: BOS retest<{max_bars*5}m+trend structSL RR={rr}", train_days)


# ------ FAMILY 6: VWAP Reversion ------
print(f"\n--- F6: VWAP Reversion ---")

def f6_entry(dist_mult, trend_thresh):
    def fn(i):
        if np.isnan(vwap[i]) or np.isnan(atr14[i]) or np.isnan(trend_1h[i]):
            return None
        dist = closes[i] - vwap[i]
        # Long: price below VWAP by dist_mult ATR, uptrend
        if dist < -atr14[i] * dist_mult and trend_1h[i] > trend_thresh:
            return 'LONG'
        # Short: price above VWAP by dist_mult ATR, downtrend
        if dist > atr14[i] * dist_mult and trend_1h[i] < -trend_thresh:
            return 'SHORT'
        return None
    return fn

def f6_vwap_tp(i, d, e, sl):
    """TP at VWAP."""
    if np.isnan(vwap[i]): return None
    if d == 'LONG':
        return vwap[i] if vwap[i] > e else None
    else:
        return vwap[i] if vwap[i] < e else None

for dist in [0.5, 1.0, 1.5]:
    for trend in [0.0, 0.3]:
        # VWAP as TP target
        trades = run_strat(f6_entry(dist, trend), atr_sl(1.5), f6_vwap_tp,
                           max_hold=48, min_gap=12, end=TRAIN_END)
        t_label = "+trend" if trend > 0 else "notrend"
        evaluate(trades, f"F6: VWAP dist>{dist}ATR {t_label} TP=VWAP", train_days)

    # Fixed R:R as alternative
    for rr in [1.5, 2.0]:
        trades = run_strat(f6_entry(dist, 0.3), atr_sl(1.5), rr_tp(rr),
                           max_hold=48, min_gap=12, end=TRAIN_END)
        evaluate(trades, f"F6: VWAP dist>{dist}ATR +trend SL=1.5 RR={rr}", train_days)


# ------ FAMILY 7: MACD Momentum Crossover ------
print(f"\n--- F7: MACD Momentum Crossover ---")

def f7_entry(with_trend=False, trend_thresh=0.3):
    def fn(i):
        if with_trend and np.isnan(trend_1h[i]): return None
        if macd_cross_bull[i]:
            if not with_trend or trend_1h[i] > trend_thresh:
                return 'LONG'
        if macd_cross_bear[i]:
            if not with_trend or trend_1h[i] < -trend_thresh:
                return 'SHORT'
        return None
    return fn

for rr in [1.5, 2.0]:
    for sl in [1.0, 1.5]:
        trades = run_strat(f7_entry(False), atr_sl(sl), rr_tp(rr),
                           max_hold=48, min_gap=12, end=TRAIN_END)
        evaluate(trades, f"F7: MACD cross SL={sl} RR={rr}", train_days)

for rr in [1.5, 2.0]:
    for sl in [1.0, 1.5]:
        trades = run_strat(f7_entry(True), atr_sl(sl), rr_tp(rr),
                           max_hold=48, min_gap=12, end=TRAIN_END)
        evaluate(trades, f"F7: MACD cross+trend SL={sl} RR={rr}", train_days)


# ------ FAMILY 8: Consolidation Breakout ------
print(f"\n--- F8: Consolidation Breakout ---")

def f8_entry(range_pct, min_bars, breakout_mult):
    def fn(i):
        if np.isnan(atr14[i]) or atr14[i] == 0: return None

        # Check if price was in tight range
        if min_bars == 6:
            if np.isnan(consol_range_6[i-1]): return None
            was_tight = consol_range_6[i-1] < range_pct
        else:
            if np.isnan(consol_range_8[i-1]): return None
            was_tight = consol_range_8[i-1] < range_pct

        if not was_tight: return None

        # Current bar breaks out
        if candle_range[i] >= breakout_mult * atr14[i]:
            if closes[i] > opens[i]:
                return 'LONG'
            else:
                return 'SHORT'
        return None
    return fn

def f8_consol_sl(min_bars):
    """SL at opposite side of consolidation range."""
    def fn(i, d, e):
        if np.isnan(atr14[i]): return None
        lb = min_bars
        lo = np.min(lows[i-lb:i+1])
        hi = np.max(highs[i-lb:i+1])
        buffer = atr14[i] * 0.2
        if d == 'LONG':
            return lo - buffer
        else:
            return hi + buffer
    return fn

for rpct in [0.2, 0.3, 0.4]:
    for mb in [6, 8]:
        for bo in [1.5, 2.0]:
            for rr in [1.5, 2.0]:
                trades = run_strat(f8_entry(rpct, mb, bo), f8_consol_sl(mb), rr_tp(rr),
                                   max_hold=48, min_gap=12, end=TRAIN_END)
                evaluate(trades, f"F8: range<{rpct}% {mb}bars break>{bo}xATR RR={rr}", train_days)


# ======================================================================
# PHASE B: SELECT TOP PERFORMERS FROM TRAIN
# ======================================================================

print("\n" + "=" * 150)
print("PHASE B: Collecting all TRAIN results and selecting top performers...")
print("=" * 150)

# Re-run all strategies, collect results
all_results = []

def collect(entry_fn, sl_fn, tp_fn, label, max_hold=48, min_gap=12):
    trades = run_strat(entry_fn, sl_fn, tp_fn, max_hold=max_hold, min_gap=min_gap, end=TRAIN_END)
    result = evaluate(trades, label, train_days)
    if result and result['trades'] >= 20:
        all_results.append({
            'label': label,
            'entry_fn': entry_fn,
            'sl_fn': sl_fn,
            'tp_fn': tp_fn,
            'max_hold': max_hold,
            'min_gap': min_gap,
            'result': result,
        })

print("\n  Re-running all strategies to collect results...\n")

# F1
for atr_mult in [2, 3, 4]:
    for rr in [1.5, 2.0]:
        collect(f1_entry(atr_mult, 0.3), atr_sl(1.5), rr_tp(rr),
                f"F1: disp>{atr_mult}xATR trend>0.3% RR={rr}")
for atr_mult in [2, 3]:
    collect(f1_entry(atr_mult, 0.3), f1_struct_sl, rr_tp(2.0),
            f"F1: disp>{atr_mult}xATR structSL RR=2.0")

# F2
for thresh in [25, 30, 35]:
    for rr in [1.0, 1.5]:
        for hold in [6, 12]:
            collect(f2_entry(thresh), atr_sl(0.75), rr_tp(rr),
                    f"F2: 15mRSI<{thresh} SL=0.75 RR={rr} hold={hold*5}m",
                    max_hold=hold, min_gap=6)
for thresh in [25, 30]:
    collect(f2_trend_entry(thresh, 0.3), atr_sl(0.75), rr_tp(1.5),
            f"F2: 15mRSI<{thresh}+trend SL=0.75 RR=1.5 hold=60m",
            max_hold=12, min_gap=6)

# F3
for sq in [4, 6, 8]:
    for bo in [1.5, 2.0]:
        for rr in [1.5, 2.0]:
            collect(f3_entry(sq, bo), atr_sl(1.5), rr_tp(rr),
                    f"F3: squeeze>{sq}bars break>{bo}xATR RR={rr}")

# F4
for rr in [1.0, 1.5, 2.0]:
    collect(f4_us_entry, f4_range_sl('us'), rr_tp(rr),
            f"F4: US open breakout rangeSL RR={rr}", min_gap=24)
for rr in [1.0, 1.5, 2.0]:
    collect(f4_london_entry, f4_range_sl('london'), rr_tp(rr),
            f"F4: London open breakout rangeSL RR={rr}", min_gap=24)
for rr in [1.5, 2.0]:
    collect(f4_us_trend_entry, f4_range_sl('us'), rr_tp(rr),
            f"F4: US open+trend rangeSL RR={rr}", min_gap=24)

# F5
for mb in [12, 24, 48]:
    for rr in [1.5, 2.0, 3.0]:
        collect(f5_entry(mb), f5_struct_sl, rr_tp(rr),
                f"F5: BOS retest<{mb*5}m structSL RR={rr}")
for mb in [12, 24]:
    for rr in [2.0, 3.0]:
        collect(f5_trend_entry(mb, 0.3), f5_struct_sl, rr_tp(rr),
                f"F5: BOS retest<{mb*5}m+trend structSL RR={rr}")

# F6
for dist in [0.5, 1.0, 1.5]:
    for trend in [0.0, 0.3]:
        t_label = "+trend" if trend > 0 else "notrend"
        collect(f6_entry(dist, trend), atr_sl(1.5), f6_vwap_tp,
                f"F6: VWAP dist>{dist}ATR {t_label} TP=VWAP")
    for rr in [1.5, 2.0]:
        collect(f6_entry(dist, 0.3), atr_sl(1.5), rr_tp(rr),
                f"F6: VWAP dist>{dist}ATR +trend SL=1.5 RR={rr}")

# F7
for rr in [1.5, 2.0]:
    for sl in [1.0, 1.5]:
        collect(f7_entry(False), atr_sl(sl), rr_tp(rr),
                f"F7: MACD cross SL={sl} RR={rr}")
        collect(f7_entry(True), atr_sl(sl), rr_tp(rr),
                f"F7: MACD cross+trend SL={sl} RR={rr}")

# F8
for rpct in [0.2, 0.3, 0.4]:
    for mb in [6, 8]:
        for bo in [1.5, 2.0]:
            for rr in [1.5, 2.0]:
                collect(f8_entry(rpct, mb, bo), f8_consol_sl(mb), rr_tp(rr),
                        f"F8: range<{rpct}% {mb}bars break>{bo}xATR RR={rr}")

# Sort by net PnL
all_results.sort(key=lambda x: x['result']['net_pnl'], reverse=True)

print(f"\n  Total strategies with >=20 trades: {len(all_results)}")
print(f"\n  TOP 10 by Net PnL on TRAIN:")
print(f"  {'Rank':>4s} | {'Label':55s} | {'Trades':>6s} | {'/day':>5s} | {'WR':>6s} | {'PF':>5s} | {'Net PnL':>8s}")
print(f"  {'-'*4} | {'-'*55} | {'-'*6} | {'-'*5} | {'-'*6} | {'-'*5} | {'-'*8}")
for rank, item in enumerate(all_results[:10], 1):
    r = item['result']
    print(f"  {rank:>4d} | {r['label']:55s} | {r['trades']:>6d} | {r['per_day']:>4.1f} | "
          f"{r['wr']:>5.1f}% | {r['pf']:>5.2f} | {r['net_pnl']:>+7.1f}%")


# ======================================================================
# PHASE C: VALIDATE TOP 5 ON TEST SET (first time touching test data!)
# ======================================================================

TEST_START = mid
print("\n" + "=" * 150)
print(f"PHASE C: Validating top 5 on TEST set (bars {mid}-{n}, {test_days:.0f} days)")
print("=" * 150)

top5 = all_results[:5]
for rank, item in enumerate(top5, 1):
    label = item['label']
    print(f"\n  --- #{rank}: {label} ---")

    # Run on TEST
    test_trades = run_strat(item['entry_fn'], item['sl_fn'], item['tp_fn'],
                            max_hold=item['max_hold'], min_gap=item['min_gap'],
                            start=TEST_START)
    test_result = evaluate(test_trades, f"TEST: {label}", test_days)

    train_result = item['result']

    if test_result:
        # Compare
        train_pnl = train_result['net_pnl']
        test_pnl = test_result['net_pnl']
        train_wr = train_result['wr']
        test_wr = test_result['wr']

        pnl_degradation = (train_pnl - test_pnl) / abs(train_pnl) * 100 if train_pnl != 0 else 0
        wr_gap = test_wr - train_wr

        flag = " *** OVERFIT" if pnl_degradation > 30 else " OK"
        print(f"       Train PnL: {train_pnl:+.1f}% | Test PnL: {test_pnl:+.1f}% | "
              f"Degradation: {pnl_degradation:+.0f}%{flag}")
        print(f"       Train WR:  {train_wr:.1f}% | Test WR:  {test_wr:.1f}% | Gap: {wr_gap:+.1f}%")

        # Monthly breakdown on test set
        if test_trades:
            print(f"\n       Monthly breakdown (TEST):")
            from collections import defaultdict
            monthly = defaultdict(list)
            for t in test_trades:
                ts = timestamps[t.bar]
                month = str(ts.astype('datetime64[M]'))
                monthly[month].append(t)

            for month in sorted(monthly.keys()):
                mt = monthly[month]
                mw = sum(1 for t in mt if t.result == 'WIN')
                ml = sum(1 for t in mt if t.result == 'LOSS')
                mto = sum(1 for t in mt if t.result == 'TIMEOUT')
                mpnl = sum(t.pnl_pct for t in mt) - len(mt) * 0.08
                mwr = mw / (mw + ml) * 100 if mw + ml > 0 else 0
                print(f"         {month}: {len(mt):3d} trades | WR {mwr:5.1f}% | Net {mpnl:+.2f}%")

print("\n" + "=" * 150)
print("DONE")
print("=" * 150)
