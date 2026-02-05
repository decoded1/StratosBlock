"""
Phase 2b: Explore additional pattern families beyond streaks.
Looking for any statistical edge in BTC/USDT 15m data.

Pattern families to explore:
1. Support/Resistance — price memory at round numbers and prior extremes
2. Volatility breakout — expansion after compression
3. Volume anomalies — spikes, dry-ups
4. Candle morphology — specific candle shapes as predictors
5. Range position — where price sits within recent range
6. Gap/Displacement — sudden large moves and their aftermath
7. Multi-timeframe — 1h/4h context on 15m
"""

import numpy as np
import pandas as pd
from src.data_loader import load_data

DATA_PATH = "price_data/BTCUSDT_1m_20250203_20260202.feather"

df = load_data(DATA_PATH, timeframe='15min')
n = len(df)
mid = n // 2

opens = df['open'].values
highs = df['high'].values
lows = df['low'].values
closes = df['close'].values
volumes = df['volume'].values

# Precompute common indicators
returns = np.diff(closes) / closes[:-1]
atr14 = np.full(n, np.nan)
for i in range(14, n):
    tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    if i == 14:
        atr14[i] = np.mean([max(highs[j] - lows[j], abs(highs[j] - closes[j-1]), abs(lows[j] - closes[j-1])) for j in range(1, 15)])
    else:
        atr14[i] = (atr14[i-1] * 13 + tr) / 14

candle_range = highs - lows
body = np.abs(closes - opens)
body_ratio = np.where(candle_range > 0, body / candle_range, 0)
green = closes > opens


def forward_return(idx, bars=1):
    """Return from close[idx] to close[idx+bars]."""
    if idx + bars >= n:
        return np.nan
    return (closes[idx + bars] - closes[idx]) / closes[idx]


def forward_returns_array(indices, bars=1):
    """Vectorized forward returns."""
    valid = indices[indices + bars < n]
    ret = (closes[valid + bars] - closes[valid]) / closes[valid]
    return ret


def stats(returns_arr, label=""):
    """Quick stats for a returns array."""
    if len(returns_arr) == 0:
        return
    up = np.sum(returns_arr > 0) / len(returns_arr) * 100
    mean = np.mean(returns_arr) * 100
    med = np.median(returns_arr) * 100
    print(f"  {label:40s}: N={len(returns_arr):5d}, up={up:5.1f}%, mean={mean:+.4f}%, med={med:+.4f}%")


def compare(label, condition_indices, bars_list=[1, 4, 8, 16]):
    """Compare forward returns for condition vs baseline."""
    print(f"\n  {label} ({len(condition_indices)} signals):")
    for b in bars_list:
        cond_ret = forward_returns_array(condition_indices, b)
        # baseline: all bars
        all_idx = np.arange(14, n)  # skip warmup
        all_ret = forward_returns_array(all_idx, b)
        if len(cond_ret) == 0:
            continue
        up_c = np.sum(cond_ret > 0) / len(cond_ret) * 100
        up_a = np.sum(all_ret > 0) / len(all_ret) * 100
        mean_c = np.mean(cond_ret) * 100
        mean_a = np.mean(all_ret) * 100
        print(f"    {b:2d}b: up={up_c:5.1f}% (base {up_a:5.1f}%), mean={mean_c:+.4f}% (base {mean_a:+.4f}%)")


print("=" * 70)
print("1. VOLATILITY CONTRACTION → EXPANSION")
print("   Does low volatility predict subsequent breakout direction?")
print("=" * 70)

# Bollinger Band width squeeze
bb_period = 20
bb_width = np.full(n, np.nan)
for i in range(bb_period, n):
    window = closes[i-bb_period:i]
    sma = np.mean(window)
    std = np.std(window)
    if sma > 0:
        bb_width[i] = (2 * std) / sma

# Find squeezes: BB width in lowest 10th percentile
valid_bb = bb_width[~np.isnan(bb_width)]
bb_10th = np.percentile(valid_bb, 10)
bb_25th = np.percentile(valid_bb, 25)

squeeze_bars = np.where((bb_width < bb_10th) & (~np.isnan(bb_width)))[0]
mild_squeeze = np.where((bb_width >= bb_10th) & (bb_width < bb_25th) & (~np.isnan(bb_width)))[0]
normal_bars = np.where((bb_width >= bb_25th) & (~np.isnan(bb_width)))[0]

compare("Tight squeeze (BB <10th pctl)", squeeze_bars)
compare("Mild squeeze (BB 10-25th)", mild_squeeze)
compare("Normal (BB >25th)", normal_bars)

# After squeeze, does the FIRST big candle predict direction?
print("\n  After squeeze, first candle > 1 ATR:")
squeeze_breakouts_up = []
squeeze_breakouts_down = []
for i in squeeze_bars:
    if i + 10 >= n or np.isnan(atr14[i]):
        continue
    for j in range(1, 11):
        if i + j >= n:
            break
        bar_range = highs[i+j] - lows[i+j]
        if bar_range > atr14[i] * 1.5:
            if closes[i+j] > opens[i+j]:
                squeeze_breakouts_up.append(i+j)
            else:
                squeeze_breakouts_down.append(i+j)
            break

if squeeze_breakouts_up:
    compare("Squeeze → bullish breakout candle", np.array(squeeze_breakouts_up))
if squeeze_breakouts_down:
    compare("Squeeze → bearish breakout candle", np.array(squeeze_breakouts_down))


print("\n" + "=" * 70)
print("2. VOLUME ANOMALIES")
print("   Volume spikes and dry-ups as predictors")
print("=" * 70)

vol_ma20 = np.full(n, np.nan)
for i in range(20, n):
    vol_ma20[i] = np.mean(volumes[i-20:i])

vol_ratio = np.where(vol_ma20 > 0, volumes / vol_ma20, np.nan)

# Volume spike (>2x average) with direction
vol_spike_up = np.where((vol_ratio > 2) & green & ~np.isnan(vol_ratio))[0]
vol_spike_down = np.where((vol_ratio > 2) & ~green & ~np.isnan(vol_ratio))[0]
vol_dry = np.where((vol_ratio < 0.3) & ~np.isnan(vol_ratio))[0]

compare("Volume spike (>2x) + green candle", vol_spike_up)
compare("Volume spike (>2x) + red candle", vol_spike_down)
compare("Volume dry-up (<0.3x)", vol_dry)

# Volume spike followed by same-direction continuation
print("\n  Volume spike direction persistence:")
for lookfwd in [1, 4, 8]:
    if len(vol_spike_up) == 0:
        continue
    valid = vol_spike_up[vol_spike_up + lookfwd < n]
    cont = np.sum(closes[valid + lookfwd] > closes[valid]) / len(valid) * 100
    print(f"    Green vol spike → up after {lookfwd}b: {cont:.1f}% ({len(valid)}n)")

for lookfwd in [1, 4, 8]:
    if len(vol_spike_down) == 0:
        continue
    valid = vol_spike_down[vol_spike_down + lookfwd < n]
    cont = np.sum(closes[valid + lookfwd] < closes[valid]) / len(valid) * 100
    print(f"    Red vol spike → down after {lookfwd}b: {cont:.1f}% ({len(valid)}n)")


print("\n" + "=" * 70)
print("3. CANDLE MORPHOLOGY")
print("   Specific candle shapes as directional predictors")
print("=" * 70)

upper_wick = highs - np.maximum(opens, closes)
lower_wick = np.minimum(opens, closes) - lows
upper_wick_ratio = np.where(candle_range > 0, upper_wick / candle_range, 0)
lower_wick_ratio = np.where(candle_range > 0, lower_wick / candle_range, 0)

# Hammer: small body, long lower wick (>60% of range), small upper wick (<20%)
hammer = (lower_wick_ratio > 0.6) & (upper_wick_ratio < 0.2) & (candle_range > 0)
# Shooting star: small body, long upper wick (>60%), small lower wick (<20%)
shooting_star = (upper_wick_ratio > 0.6) & (lower_wick_ratio < 0.2) & (candle_range > 0)
# Doji: body < 10% of range
doji = (body_ratio < 0.1) & (candle_range > 0)
# Marubozu: body > 90% of range
marubozu_bull = (body_ratio > 0.9) & green & (candle_range > 0)
marubozu_bear = (body_ratio > 0.9) & ~green & (candle_range > 0)
# Engulfing: current candle completely engulfs previous
engulf_bull = np.zeros(n, dtype=bool)
engulf_bear = np.zeros(n, dtype=bool)
for i in range(1, n):
    if green[i] and not green[i-1]:
        if opens[i] <= closes[i-1] and closes[i] >= opens[i-1]:
            engulf_bull[i] = True
    elif not green[i] and green[i-1]:
        if opens[i] >= closes[i-1] and closes[i] <= opens[i-1]:
            engulf_bear[i] = True

compare("Hammer (long lower wick)", np.where(hammer)[0])
compare("Shooting star (long upper wick)", np.where(shooting_star)[0])
compare("Doji (body <10%)", np.where(doji)[0])
compare("Bullish marubozu (body >90%, green)", np.where(marubozu_bull)[0])
compare("Bearish marubozu (body >90%, red)", np.where(marubozu_bear)[0])
compare("Bullish engulfing", np.where(engulf_bull)[0])
compare("Bearish engulfing", np.where(engulf_bear)[0])


print("\n" + "=" * 70)
print("4. RANGE POSITION")
print("   Where price sits within recent high-low range")
print("=" * 70)

lookback_range = 96  # 96 bars = 24 hours
range_pos = np.full(n, np.nan)
for i in range(lookback_range, n):
    hi = np.max(highs[i-lookback_range:i])
    lo = np.min(lows[i-lookback_range:i])
    if hi > lo:
        range_pos[i] = (closes[i] - lo) / (hi - lo)

# Near top of range (>90%)
near_top = np.where((range_pos > 0.9) & ~np.isnan(range_pos))[0]
near_bottom = np.where((range_pos < 0.1) & ~np.isnan(range_pos))[0]
mid_range = np.where((range_pos > 0.4) & (range_pos < 0.6) & ~np.isnan(range_pos))[0]

compare("Near 24h high (>90% range)", near_top)
compare("Near 24h low (<10% range)", near_bottom)
compare("Mid-range (40-60%)", mid_range)

# Breaking out of range
new_high = np.zeros(n, dtype=bool)
new_low = np.zeros(n, dtype=bool)
for i in range(lookback_range, n):
    prev_hi = np.max(highs[i-lookback_range:i])
    prev_lo = np.min(lows[i-lookback_range:i])
    if highs[i] > prev_hi:
        new_high[i] = True
    if lows[i] < prev_lo:
        new_low[i] = True

compare("New 24h high (breakout)", np.where(new_high)[0])
compare("New 24h low (breakdown)", np.where(new_low)[0])


print("\n" + "=" * 70)
print("5. DISPLACEMENT / LARGE CANDLE AFTERMATH")
print("   What happens after abnormally large candles?")
print("=" * 70)

candle_pct = candle_range / closes * 100
atr_ratio = np.where(atr14 > 0, candle_range / atr14, np.nan)

# Displacement candle: >2x ATR
big_green = np.where((atr_ratio > 2) & green & ~np.isnan(atr_ratio))[0]
big_red = np.where((atr_ratio > 2) & ~green & ~np.isnan(atr_ratio))[0]
huge_green = np.where((atr_ratio > 3) & green & ~np.isnan(atr_ratio))[0]
huge_red = np.where((atr_ratio > 3) & ~green & ~np.isnan(atr_ratio))[0]

compare("Big green candle (>2x ATR)", big_green)
compare("Big red candle (>2x ATR)", big_red)
compare("Huge green candle (>3x ATR)", huge_green)
compare("Huge red candle (>3x ATR)", huge_red)

# Does price retrace into the big candle's body?
print("\n  Retracement into big candle body (within 8 bars):")
for label, indices, is_green in [("Big green", big_green, True), ("Big red", big_red, False)]:
    retrace_count = 0
    total = 0
    for i in indices:
        if i + 8 >= n:
            continue
        total += 1
        body_mid = (opens[i] + closes[i]) / 2
        for j in range(1, 9):
            if is_green and lows[i+j] <= body_mid:
                retrace_count += 1
                break
            elif not is_green and highs[i+j] >= body_mid:
                retrace_count += 1
                break
    if total > 0:
        print(f"    {label}: {retrace_count}/{total} = {retrace_count/total*100:.1f}%")


print("\n" + "=" * 70)
print("6. MULTI-TIMEFRAME CONFLUENCE")
print("   1h and 4h trends providing context for 15m entries")
print("=" * 70)

df_1h = load_data(DATA_PATH, timeframe='1h')
df_4h = load_data(DATA_PATH, timeframe='4h')

# Map 15m bars to their 1h and 4h parent bar's trend
timestamps = df['timestamp'].values

# 1h trend: EMA20 slope
closes_1h = df_1h['close'].values
n_1h = len(closes_1h)
ema20_1h = np.full(n_1h, np.nan)
ema20_1h[19] = np.mean(closes_1h[:20])
for i in range(20, n_1h):
    ema20_1h[i] = closes_1h[i] * (2/21) + ema20_1h[i-1] * (19/21)

# 1h trend slope (% change in EMA over 4 bars)
trend_1h = np.full(n_1h, np.nan)
for i in range(24, n_1h):
    if ema20_1h[i-4] > 0:
        trend_1h[i] = (ema20_1h[i] - ema20_1h[i-4]) / ema20_1h[i-4] * 100

# 4h trend
closes_4h = df_4h['close'].values
n_4h = len(closes_4h)
ema20_4h = np.full(n_4h, np.nan)
ema20_4h[19] = np.mean(closes_4h[:20])
for i in range(20, n_4h):
    ema20_4h[i] = closes_4h[i] * (2/21) + ema20_4h[i-1] * (19/21)

trend_4h = np.full(n_4h, np.nan)
for i in range(24, n_4h):
    if ema20_4h[i-4] > 0:
        trend_4h[i] = (ema20_4h[i] - ema20_4h[i-4]) / ema20_4h[i-4] * 100

# Map 15m bars to 1h/4h trend
ts_1h = df_1h['timestamp'].values
ts_4h = df_4h['timestamp'].values

trend_1h_15m = np.full(n, np.nan)
trend_4h_15m = np.full(n, np.nan)

# Build lookup: timestamp -> index for 1h and 4h
ts_1h_lookup = {ts: i for i, ts in enumerate(ts_1h)}
ts_4h_lookup = {ts: i for i, ts in enumerate(ts_4h)}

for i in range(n):
    ts = timestamps[i]
    # Find parent 1h bar
    ts_1h_parent = ts - (ts - ts_1h[0]) % np.timedelta64(1, 'h')
    if ts_1h_parent in ts_1h_lookup:
        idx = ts_1h_lookup[ts_1h_parent]
        if idx < n_1h and not np.isnan(trend_1h[idx]):
            trend_1h_15m[i] = trend_1h[idx]

    # Find parent 4h bar
    ts_4h_parent = ts - (ts - ts_4h[0]) % np.timedelta64(4, 'h')
    if ts_4h_parent in ts_4h_lookup:
        idx = ts_4h_lookup[ts_4h_parent]
        if idx < n_4h and not np.isnan(trend_4h[idx]):
            trend_4h_15m[i] = trend_4h[idx]

# 1h trend up + 15m signals
trend_1h_up = np.where((trend_1h_15m > 0.1) & ~np.isnan(trend_1h_15m))[0]
trend_1h_down = np.where((trend_1h_15m < -0.1) & ~np.isnan(trend_1h_15m))[0]
trend_1h_flat = np.where((np.abs(trend_1h_15m) <= 0.1) & ~np.isnan(trend_1h_15m))[0]

compare("1h trend UP (EMA20 rising)", trend_1h_up)
compare("1h trend DOWN (EMA20 falling)", trend_1h_down)
compare("1h trend FLAT", trend_1h_flat)

# 4h trend context
trend_4h_up = np.where((trend_4h_15m > 0.2) & ~np.isnan(trend_4h_15m))[0]
trend_4h_down = np.where((trend_4h_15m < -0.2) & ~np.isnan(trend_4h_15m))[0]

compare("4h trend UP (EMA20 rising)", trend_4h_up)
compare("4h trend DOWN (EMA20 falling)", trend_4h_down)

# MTF confluence: 1h up AND 4h up = buy only
mtf_bull = np.where((trend_1h_15m > 0.1) & (trend_4h_15m > 0.2))[0]
mtf_bear = np.where((trend_1h_15m < -0.1) & (trend_4h_15m < -0.2))[0]

print("\n  MTF Confluence — aligned trend:")
if len(mtf_bull) > 0:
    ret = forward_returns_array(mtf_bull, 4)
    up = np.sum(ret > 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    1h+4h BULL: {up:.1f}% up after 4b ({len(ret)}n)")
if len(mtf_bear) > 0:
    ret = forward_returns_array(mtf_bear, 4)
    down = np.sum(ret < 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    1h+4h BEAR: {down:.1f}% down after 4b ({len(ret)}n)")


print("\n" + "=" * 70)
print("7. ROUND NUMBER LEVELS")
print("   Do round prices act as support/resistance?")
print("=" * 70)

# Distance to nearest $1000 level
nearest_1k = np.round(closes / 1000) * 1000
dist_to_1k = np.abs(closes - nearest_1k) / closes * 100

near_round = np.where(dist_to_1k < 0.1)[0]  # within 0.1% of $1000 level
far_round = np.where(dist_to_1k > 0.5)[0]

compare("Near $1000 level (within 0.1%)", near_round)
compare("Far from $1000 level (>0.5%)", far_round)

# At round number: does it bounce or break?
print("\n  At $1000 level — bounce vs break:")
approaching_from_below = near_round[closes[near_round] < nearest_1k[near_round]]
approaching_from_above = near_round[closes[near_round] > nearest_1k[near_round]]

if len(approaching_from_below) > 0:
    ret = forward_returns_array(approaching_from_below, 4)
    up = np.sum(ret > 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    Approaching from below: {up:.1f}% go up after 4b ({len(ret)}n)")
if len(approaching_from_above) > 0:
    ret = forward_returns_array(approaching_from_above, 4)
    down = np.sum(ret < 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    Approaching from above: {down:.1f}% go down after 4b ({len(ret)}n)")


print("\n" + "=" * 70)
print("8. MEAN REVERSION — DISTANCE FROM MOVING AVERAGES")
print("   Overextension from MA as a reversal signal")
print("=" * 70)

ema20 = np.full(n, np.nan)
ema50 = np.full(n, np.nan)
ema20[19] = np.mean(closes[:20])
ema50[49] = np.mean(closes[:50])
for i in range(20, n):
    ema20[i] = closes[i] * (2/21) + ema20[i-1] * (19/21)
for i in range(50, n):
    ema50[i] = closes[i] * (2/51) + ema50[i-1] * (49/51)

dist_ema20 = np.where(ema20 > 0, (closes - ema20) / ema20 * 100, np.nan)
dist_ema50 = np.where(ema50 > 0, (closes - ema50) / ema50 * 100, np.nan)

# Extreme distance from EMA20
far_above_20 = np.where((dist_ema20 > 2) & ~np.isnan(dist_ema20))[0]
far_below_20 = np.where((dist_ema20 < -2) & ~np.isnan(dist_ema20))[0]
very_far_above = np.where((dist_ema20 > 3) & ~np.isnan(dist_ema20))[0]
very_far_below = np.where((dist_ema20 < -3) & ~np.isnan(dist_ema20))[0]

compare("Far above EMA20 (>2%)", far_above_20)
compare("Far below EMA20 (<-2%)", far_below_20)
compare("Very far above EMA20 (>3%)", very_far_above)
compare("Very far below EMA20 (<-3%)", very_far_below)

# Distance from EMA50
far_above_50 = np.where((dist_ema50 > 3) & ~np.isnan(dist_ema50))[0]
far_below_50 = np.where((dist_ema50 < -3) & ~np.isnan(dist_ema50))[0]

compare("Far above EMA50 (>3%)", far_above_50)
compare("Far below EMA50 (<-3%)", far_below_50)


print("\n" + "=" * 70)
print("9. RSI EXTREMES")
print("   Classic overbought/oversold on 15m")
print("=" * 70)

# Compute RSI
rsi_period = 14
gains = np.zeros(n)
losses = np.zeros(n)
for i in range(1, n):
    change = closes[i] - closes[i-1]
    if change > 0:
        gains[i] = change
    else:
        losses[i] = -change

avg_gain = np.full(n, np.nan)
avg_loss = np.full(n, np.nan)
rsi = np.full(n, np.nan)

avg_gain[rsi_period] = np.mean(gains[1:rsi_period+1])
avg_loss[rsi_period] = np.mean(losses[1:rsi_period+1])
if avg_loss[rsi_period] > 0:
    rs = avg_gain[rsi_period] / avg_loss[rsi_period]
    rsi[rsi_period] = 100 - 100 / (1 + rs)

for i in range(rsi_period + 1, n):
    avg_gain[i] = (avg_gain[i-1] * (rsi_period - 1) + gains[i]) / rsi_period
    avg_loss[i] = (avg_loss[i-1] * (rsi_period - 1) + losses[i]) / rsi_period
    if avg_loss[i] > 0:
        rs = avg_gain[i] / avg_loss[i]
        rsi[i] = 100 - 100 / (1 + rs)
    else:
        rsi[i] = 100

rsi_ob = np.where((rsi > 70) & ~np.isnan(rsi))[0]
rsi_os = np.where((rsi < 30) & ~np.isnan(rsi))[0]
rsi_extreme_ob = np.where((rsi > 80) & ~np.isnan(rsi))[0]
rsi_extreme_os = np.where((rsi < 20) & ~np.isnan(rsi))[0]

compare("RSI > 70 (overbought)", rsi_ob)
compare("RSI < 30 (oversold)", rsi_os)
compare("RSI > 80 (extreme OB)", rsi_extreme_ob)
compare("RSI < 20 (extreme OS)", rsi_extreme_os)


print("\n" + "=" * 70)
print("10. TRAIN/TEST VALIDATION — BEST PATTERNS")
print("    Checking if top patterns hold in both halves")
print("=" * 70)

# Re-run key patterns on train and test separately
patterns = {
    "Vol spike green": vol_spike_up,
    "Vol spike red": vol_spike_down,
    "Bullish engulf": np.where(engulf_bull)[0],
    "Bearish engulf": np.where(engulf_bear)[0],
    "BB squeeze": squeeze_bars,
    "Near 24h low": near_bottom,
    "Near 24h high": near_top,
    "Far below EMA20": far_below_20,
    "Far above EMA20": far_above_20,
    "RSI < 30": rsi_os,
    "RSI > 70": rsi_ob,
    "Big green (>2x ATR)": big_green,
    "Big red (>2x ATR)": big_red,
}

print(f"\n  {'Pattern':25s} | {'Train up%':>9s} {'(N)':>6s} | {'Test up%':>9s} {'(N)':>6s} | {'Gap':>6s}")
print(f"  {'-'*25}-+-{'-'*16}-+-{'-'*16}-+-{'-'*6}")

for name, indices in patterns.items():
    train_idx = indices[indices < mid]
    test_idx = indices[indices >= mid]

    train_ret = forward_returns_array(train_idx, 4)
    test_ret = forward_returns_array(test_idx, 4)

    if len(train_ret) < 20 or len(test_ret) < 20:
        continue

    train_up = np.sum(train_ret > 0) / len(train_ret) * 100
    test_up = np.sum(test_ret > 0) / len(test_ret) * 100
    gap = test_up - train_up

    print(f"  {name:25s} | {train_up:8.1f}% ({len(train_ret):4d}) | {test_up:8.1f}% ({len(test_ret):4d}) | {gap:+5.1f}%")


print("\n" + "=" * 70)
print("PATTERN EXPLORATION COMPLETE")
print("=" * 70)
