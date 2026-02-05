"""
Phase 3: Re-explore patterns on 5-minute timeframe.
The 15m analysis found 24h range position as the strongest signal.
Now test all key patterns on 5m where dynamics may differ.
"""

import numpy as np
import pandas as pd
from src.data_loader import load_data

DATA_PATH = "price_data/BTCUSDT_1m_20250203_20260202.feather"

print("Loading 5m data...")
df = load_data(DATA_PATH, timeframe='5min')
n = len(df)
mid = n // 2
print(f"  {n} bars, ~{n/288:.0f} days")

opens = df['open'].values
highs = df['high'].values
lows = df['low'].values
closes = df['close'].values
volumes = df['volume'].values
timestamps = df['timestamp'].values

# Precompute
returns = np.diff(closes) / closes[:-1]
green = closes > opens
candle_range = highs - lows
body = np.abs(closes - opens)
body_ratio = np.where(candle_range > 0, body / candle_range, 0)

# ATR
atr14 = np.full(n, np.nan)
for i in range(14, n):
    tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    if i == 14:
        atr14[i] = np.mean([max(highs[j] - lows[j], abs(highs[j] - closes[j-1]), abs(lows[j] - closes[j-1])) for j in range(1, 15)])
    else:
        atr14[i] = (atr14[i-1] * 13 + tr) / 14

# Volume MA
vol_ma20 = np.full(n, np.nan)
for i in range(20, n):
    vol_ma20[i] = np.mean(volumes[i-20:i])
vol_ratio = np.where(vol_ma20 > 0, volumes / vol_ma20, np.nan)


def forward_returns_array(indices, bars=1):
    valid = indices[indices + bars < n]
    return (closes[valid + bars] - closes[valid]) / closes[valid]


def compare(label, condition_indices, bars_list=[1, 3, 6, 12, 24, 48]):
    """Compare forward returns. 5m bars: 3=15m, 6=30m, 12=1h, 24=2h, 48=4h."""
    print(f"\n  {label} ({len(condition_indices)} signals):")
    for b in bars_list:
        cond_ret = forward_returns_array(condition_indices, b)
        all_idx = np.arange(50, n)
        all_ret = forward_returns_array(all_idx, b)
        if len(cond_ret) == 0:
            continue
        up_c = np.sum(cond_ret > 0) / len(cond_ret) * 100
        up_a = np.sum(all_ret > 0) / len(all_ret) * 100
        mean_c = np.mean(cond_ret) * 100
        mean_a = np.mean(all_ret) * 100
        time_label = {1: "5m", 3: "15m", 6: "30m", 12: "1h", 24: "2h", 48: "4h"}.get(b, f"{b}b")
        print(f"    {time_label:>4s}: up={up_c:5.1f}% (base {up_a:5.1f}%), mean={mean_c:+.4f}% (base {mean_a:+.4f}%)")


# ======================================================================
print("=" * 70)
print("1. RANGE POSITION (strongest signal on 15m)")
print("   Testing multiple lookback periods on 5m")
print("=" * 70)

for lookback_hours in [4, 8, 12, 24, 48]:
    lookback = lookback_hours * 12  # 12 bars per hour on 5m
    print(f"\n  --- {lookback_hours}h lookback ({lookback} bars) ---")

    range_pos = np.full(n, np.nan)
    for i in range(lookback, n):
        hi = np.max(highs[i-lookback:i])
        lo = np.min(lows[i-lookback:i])
        if hi > lo:
            range_pos[i] = (closes[i] - lo) / (hi - lo)

    near_top = np.where((range_pos > 0.9) & ~np.isnan(range_pos))[0]
    near_bottom = np.where((range_pos < 0.1) & ~np.isnan(range_pos))[0]

    # Train/test
    train_top = near_top[near_top < mid]
    test_top = near_top[near_top >= mid]
    train_bot = near_bottom[near_bottom < mid]
    test_bot = near_bottom[near_bottom >= mid]

    for label, idx, direction in [
        (f"Near {lookback_hours}h HIGH (>90%)", near_top, "down"),
        (f"Near {lookback_hours}h LOW (<10%)", near_bottom, "up"),
    ]:
        if len(idx) == 0:
            continue
        print(f"\n  {label} ({len(idx)} signals):")
        for b, time_label in [(1, "5m"), (3, "15m"), (6, "30m"), (12, "1h"), (24, "2h"), (48, "4h")]:
            ret = forward_returns_array(idx, b)
            if len(ret) == 0:
                continue
            if direction == "down":
                pct = np.sum(ret < 0) / len(ret) * 100
            else:
                pct = np.sum(ret > 0) / len(ret) * 100
            print(f"    {time_label:>4s}: {direction} {pct:5.1f}% ({len(ret)}n)")

        # Train/test for this
        train_idx = idx[idx < mid]
        test_idx = idx[idx >= mid]
        if len(train_idx) > 30 and len(test_idx) > 30:
            train_ret = forward_returns_array(train_idx, 12)  # 1h
            test_ret = forward_returns_array(test_idx, 12)
            if direction == "down":
                train_pct = np.sum(train_ret < 0) / len(train_ret) * 100
                test_pct = np.sum(test_ret < 0) / len(test_ret) * 100
            else:
                train_pct = np.sum(train_ret > 0) / len(train_ret) * 100
                test_pct = np.sum(test_ret > 0) / len(test_ret) * 100
            print(f"    T/T:  train={train_pct:.1f}% ({len(train_ret)}n), test={test_pct:.1f}% ({len(test_ret)}n), gap={test_pct-train_pct:+.1f}%")


# ======================================================================
print("\n\n" + "=" * 70)
print("2. VOLUME ANOMALIES on 5m")
print("=" * 70)

vol_spike_up = np.where((vol_ratio > 2) & green & ~np.isnan(vol_ratio))[0]
vol_spike_down = np.where((vol_ratio > 2) & ~green & ~np.isnan(vol_ratio))[0]
vol_spike_big_up = np.where((vol_ratio > 3) & green & ~np.isnan(vol_ratio))[0]
vol_spike_big_down = np.where((vol_ratio > 3) & ~green & ~np.isnan(vol_ratio))[0]

compare("Volume spike (>2x) + green", vol_spike_up)
compare("Volume spike (>2x) + red", vol_spike_down)
compare("Volume spike (>3x) + green", vol_spike_big_up)
compare("Volume spike (>3x) + red", vol_spike_big_down)


# ======================================================================
print("\n\n" + "=" * 70)
print("3. DISPLACEMENT CANDLES on 5m")
print("=" * 70)

atr_ratio = np.where(atr14 > 0, candle_range / atr14, np.nan)

big_green = np.where((atr_ratio > 2) & green & ~np.isnan(atr_ratio))[0]
big_red = np.where((atr_ratio > 2) & ~green & ~np.isnan(atr_ratio))[0]
huge_green = np.where((atr_ratio > 3) & green & ~np.isnan(atr_ratio))[0]
huge_red = np.where((atr_ratio > 3) & ~green & ~np.isnan(atr_ratio))[0]

compare("Big green (>2x ATR)", big_green)
compare("Big red (>2x ATR)", big_red)
compare("Huge green (>3x ATR)", huge_green)
compare("Huge red (>3x ATR)", huge_red)

# Retracement
print("\n  Retracement into big candle body (within 12 bars = 1h):")
for label, indices, is_green in [("Big green", big_green, True), ("Big red", big_red, False)]:
    retrace_count = 0
    total = 0
    for i in indices:
        if i + 12 >= n:
            continue
        total += 1
        body_mid = (opens[i] + closes[i]) / 2
        for j in range(1, 13):
            if is_green and lows[i+j] <= body_mid:
                retrace_count += 1
                break
            elif not is_green and highs[i+j] >= body_mid:
                retrace_count += 1
                break
    if total > 0:
        print(f"    {label}: {retrace_count}/{total} = {retrace_count/total*100:.1f}%")


# ======================================================================
print("\n\n" + "=" * 70)
print("4. RSI on 5m")
print("=" * 70)

rsi_period = 14
gains = np.zeros(n)
losses_arr = np.zeros(n)
for i in range(1, n):
    change = closes[i] - closes[i-1]
    if change > 0:
        gains[i] = change
    else:
        losses_arr[i] = -change

avg_gain = np.full(n, np.nan)
avg_loss = np.full(n, np.nan)
rsi = np.full(n, np.nan)

avg_gain[rsi_period] = np.mean(gains[1:rsi_period+1])
avg_loss[rsi_period] = np.mean(losses_arr[1:rsi_period+1])
if avg_loss[rsi_period] > 0:
    rs = avg_gain[rsi_period] / avg_loss[rsi_period]
    rsi[rsi_period] = 100 - 100 / (1 + rs)

for i in range(rsi_period + 1, n):
    avg_gain[i] = (avg_gain[i-1] * (rsi_period - 1) + gains[i]) / rsi_period
    avg_loss[i] = (avg_loss[i-1] * (rsi_period - 1) + losses_arr[i]) / rsi_period
    if avg_loss[i] > 0:
        rs = avg_gain[i] / avg_loss[i]
        rsi[i] = 100 - 100 / (1 + rs)
    else:
        rsi[i] = 100

rsi_ob = np.where((rsi > 70) & ~np.isnan(rsi))[0]
rsi_os = np.where((rsi < 30) & ~np.isnan(rsi))[0]
rsi_xob = np.where((rsi > 80) & ~np.isnan(rsi))[0]
rsi_xos = np.where((rsi < 20) & ~np.isnan(rsi))[0]

compare("RSI > 70", rsi_ob)
compare("RSI < 30", rsi_os)
compare("RSI > 80", rsi_xob)
compare("RSI < 20", rsi_xos)


# ======================================================================
print("\n\n" + "=" * 70)
print("5. CONSECUTIVE CANDLE STREAKS on 5m")
print("=" * 70)

for streak_len in [3, 4, 5, 6, 7]:
    # Green streaks
    green_signals = []
    for i in range(streak_len, n):
        if all(green[i - j] for j in range(1, streak_len + 1)):
            green_signals.append(i)
    green_signals = np.array(green_signals) if green_signals else np.array([], dtype=int)

    # Red streaks
    red_signals = []
    for i in range(streak_len, n):
        if all(not green[i - j] for j in range(1, streak_len + 1)):
            red_signals.append(i)
    red_signals = np.array(red_signals) if red_signals else np.array([], dtype=int)

    if len(green_signals) > 0:
        ret = forward_returns_array(green_signals, 1)
        rev = np.sum(ret < 0) / len(ret) * 100 if len(ret) > 0 else 0
        ret4 = forward_returns_array(green_signals, 3)
        rev4 = np.sum(ret4 < 0) / len(ret4) * 100 if len(ret4) > 0 else 0
        print(f"  GREEN {streak_len}: rev 5m={rev:.1f}%, rev 15m={rev4:.1f}% ({len(green_signals)}n)")

    if len(red_signals) > 0:
        ret = forward_returns_array(red_signals, 1)
        rev = np.sum(ret > 0) / len(ret) * 100 if len(ret) > 0 else 0
        ret4 = forward_returns_array(red_signals, 3)
        rev4 = np.sum(ret4 > 0) / len(ret4) * 100 if len(ret4) > 0 else 0
        print(f"  RED   {streak_len}: rev 5m={rev:.1f}%, rev 15m={rev4:.1f}% ({len(red_signals)}n)")


# ======================================================================
print("\n\n" + "=" * 70)
print("6. MEAN REVERSION FROM EMA on 5m")
print("=" * 70)

# EMA20 on 5m = 100 minutes
ema20 = np.full(n, np.nan)
ema50 = np.full(n, np.nan)
ema20[19] = np.mean(closes[:20])
ema50[49] = np.mean(closes[:50])
for i in range(20, n):
    ema20[i] = closes[i] * (2/21) + ema20[i-1] * (19/21)
for i in range(50, n):
    ema50[i] = closes[i] * (2/51) + ema50[i-1] * (49/51)

dist_ema20 = np.where(ema20 > 0, (closes - ema20) / ema20 * 100, np.nan)

for thresh in [0.5, 1.0, 1.5, 2.0]:
    above = np.where((dist_ema20 > thresh) & ~np.isnan(dist_ema20))[0]
    below = np.where((dist_ema20 < -thresh) & ~np.isnan(dist_ema20))[0]
    if len(above) > 20:
        ret = forward_returns_array(above, 12)  # 1h
        down = np.sum(ret < 0) / len(ret) * 100 if len(ret) > 0 else 0
        print(f"  >{thresh}% above EMA20: down after 1h = {down:.1f}% ({len(above)}n)")
    if len(below) > 20:
        ret = forward_returns_array(below, 12)
        up = np.sum(ret > 0) / len(ret) * 100 if len(ret) > 0 else 0
        print(f"  >{thresh}% below EMA20: up after 1h = {up:.1f}% ({len(below)}n)")


# ======================================================================
print("\n\n" + "=" * 70)
print("7. VOLATILITY SQUEEZE on 5m")
print("=" * 70)

bb_period = 20
bb_width = np.full(n, np.nan)
for i in range(bb_period, n):
    window = closes[i-bb_period:i]
    sma = np.mean(window)
    std = np.std(window)
    if sma > 0:
        bb_width[i] = (2 * std) / sma

valid_bb = bb_width[~np.isnan(bb_width)]
bb_10th = np.percentile(valid_bb, 10)

squeeze = np.where((bb_width < bb_10th) & ~np.isnan(bb_width))[0]
compare("BB squeeze (<10th pctl)", squeeze)


# ======================================================================
print("\n\n" + "=" * 70)
print("8. TIME-OF-DAY on 5m")
print("=" * 70)

hours = pd.to_datetime(timestamps).hour
for session_name, hour_start, hour_end in [
    ("Asia (0-7 UTC)", 0, 7),
    ("London (8-12 UTC)", 8, 12),
    ("US Open (13-17 UTC)", 13, 17),
    ("Evening (18-23 UTC)", 18, 23),
]:
    idx = np.where((hours >= hour_start) & (hours <= hour_end))[0]
    if len(idx) > 0:
        ret = forward_returns_array(idx, 1)
        up = np.sum(ret > 0) / len(ret) * 100
        mean_r = np.mean(np.abs(ret)) * 100
        print(f"  {session_name:25s}: up={up:.1f}%, avg |move|={mean_r:.4f}% ({len(idx)}n)")


# ======================================================================
print("\n\n" + "=" * 70)
print("9. MULTI-TIMEFRAME on 5m")
print("   15m and 1h trends as context for 5m entries")
print("=" * 70)

df_15m = load_data(DATA_PATH, timeframe='15min')
df_1h = load_data(DATA_PATH, timeframe='1h')

# 15m EMA20 trend
closes_15m = df_15m['close'].values
n_15m = len(closes_15m)
ema20_15m = np.full(n_15m, np.nan)
ema20_15m[19] = np.mean(closes_15m[:20])
for i in range(20, n_15m):
    ema20_15m[i] = closes_15m[i] * (2/21) + ema20_15m[i-1] * (19/21)

# 15m RSI
gains_15m = np.zeros(n_15m)
losses_15m = np.zeros(n_15m)
for i in range(1, n_15m):
    change = closes_15m[i] - closes_15m[i-1]
    if change > 0:
        gains_15m[i] = change
    else:
        losses_15m[i] = -change
avg_gain_15m = np.full(n_15m, np.nan)
avg_loss_15m = np.full(n_15m, np.nan)
rsi_15m = np.full(n_15m, np.nan)
avg_gain_15m[14] = np.mean(gains_15m[1:15])
avg_loss_15m[14] = np.mean(losses_15m[1:15])
if avg_loss_15m[14] > 0:
    rsi_15m[14] = 100 - 100 / (1 + avg_gain_15m[14] / avg_loss_15m[14])
for i in range(15, n_15m):
    avg_gain_15m[i] = (avg_gain_15m[i-1] * 13 + gains_15m[i]) / 14
    avg_loss_15m[i] = (avg_loss_15m[i-1] * 13 + losses_15m[i]) / 14
    if avg_loss_15m[i] > 0:
        rsi_15m[i] = 100 - 100 / (1 + avg_gain_15m[i] / avg_loss_15m[i])
    else:
        rsi_15m[i] = 100

# 1h EMA20 trend
closes_1h = df_1h['close'].values
n_1h = len(closes_1h)
ema20_1h = np.full(n_1h, np.nan)
ema20_1h[19] = np.mean(closes_1h[:20])
for i in range(20, n_1h):
    ema20_1h[i] = closes_1h[i] * (2/21) + ema20_1h[i-1] * (19/21)

# Map 5m bars to 15m and 1h context
ts_15m = df_15m['timestamp'].values
ts_1h = df_1h['timestamp'].values
ts_15m_lookup = {ts: i for i, ts in enumerate(ts_15m)}
ts_1h_lookup = {ts: i for i, ts in enumerate(ts_1h)}

rsi_15m_5m = np.full(n, np.nan)
trend_15m_5m = np.full(n, np.nan)  # close vs ema20
trend_1h_5m = np.full(n, np.nan)

for i in range(n):
    ts = timestamps[i]

    # 15m parent
    ts_15m_parent = ts - (ts - ts_15m[0]) % np.timedelta64(15, 'm')
    if ts_15m_parent in ts_15m_lookup:
        idx = ts_15m_lookup[ts_15m_parent]
        if idx < n_15m:
            if not np.isnan(rsi_15m[idx]):
                rsi_15m_5m[i] = rsi_15m[idx]
            if not np.isnan(ema20_15m[idx]):
                trend_15m_5m[i] = (closes_15m[idx] - ema20_15m[idx]) / ema20_15m[idx] * 100

    # 1h parent
    ts_1h_parent = ts - (ts - ts_1h[0]) % np.timedelta64(1, 'h')
    if ts_1h_parent in ts_1h_lookup:
        idx = ts_1h_lookup[ts_1h_parent]
        if idx < n_1h:
            if not np.isnan(ema20_1h[idx]):
                trend_1h_5m[i] = (closes_1h[idx] - ema20_1h[idx]) / ema20_1h[idx] * 100

# 15m RSI extremes as 5m context
rsi15_ob = np.where((rsi_15m_5m > 70) & ~np.isnan(rsi_15m_5m))[0]
rsi15_os = np.where((rsi_15m_5m < 30) & ~np.isnan(rsi_15m_5m))[0]

compare("15m RSI > 70 (overbought context)", rsi15_ob)
compare("15m RSI < 30 (oversold context)", rsi15_os)

# 1h trend as filter
trend_1h_bull = np.where((trend_1h_5m > 0.3) & ~np.isnan(trend_1h_5m))[0]
trend_1h_bear = np.where((trend_1h_5m < -0.3) & ~np.isnan(trend_1h_5m))[0]

compare("1h bullish (close > EMA20 + 0.3%)", trend_1h_bull)
compare("1h bearish (close < EMA20 - 0.3%)", trend_1h_bear)


# ======================================================================
print("\n\n" + "=" * 70)
print("10. COMBINED — RANGE POSITION + FILTERS on 5m")
print("    Stack the best filters onto range position")
print("=" * 70)

# Use 24h lookback as baseline
lookback = 24 * 12
range_pos_24h = np.full(n, np.nan)
for i in range(lookback, n):
    hi = np.max(highs[i-lookback:i])
    lo = np.min(lows[i-lookback:i])
    if hi > lo:
        range_pos_24h[i] = (closes[i] - lo) / (hi - lo)

near_bottom_24h = np.where((range_pos_24h < 0.1) & ~np.isnan(range_pos_24h))[0]
near_top_24h = np.where((range_pos_24h > 0.9) & ~np.isnan(range_pos_24h))[0]

print(f"\n  Baseline: Near 24h low (<10%): {len(near_bottom_24h)} signals")
print(f"  Baseline: Near 24h high (>90%): {len(near_top_24h)} signals")

# Combine with filters
filters = {
    "low_vol": vol_ratio < 0.7,
    "high_vol": vol_ratio > 1.5,
    "rsi<30": rsi < 30,
    "rsi>70": rsi > 70,
    "rsi<40": rsi < 40,
    "rsi>60": rsi > 60,
    "15m_rsi<30": rsi_15m_5m < 30,
    "15m_rsi>70": rsi_15m_5m > 70,
    "1h_bull": trend_1h_5m > 0.3,
    "1h_bear": trend_1h_5m < -0.3,
}

print("\n  Near 24h LOW + filter → UP probability after 1h:")
print(f"  {'Filter':20s} | {'Up%':>6s} | {'N':>6s} | {'vs base':>8s}")
print(f"  {'-'*20}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}")

base_ret_low = forward_returns_array(near_bottom_24h, 12)
base_up_low = np.sum(base_ret_low > 0) / len(base_ret_low) * 100

for name, filt in filters.items():
    valid_nan = ~np.isnan(range_pos_24h)
    if name.startswith("15m_") or name.startswith("1h_"):
        combined = (range_pos_24h < 0.1) & valid_nan & filt & ~np.isnan(rsi_15m_5m if "15m" in name else trend_1h_5m)
    elif "vol" in name:
        combined = (range_pos_24h < 0.1) & valid_nan & filt & ~np.isnan(vol_ratio)
    else:
        combined = (range_pos_24h < 0.1) & valid_nan & filt & ~np.isnan(rsi)
    idx = np.where(combined)[0]
    if len(idx) < 20:
        continue
    ret = forward_returns_array(idx, 12)
    if len(ret) == 0:
        continue
    up = np.sum(ret > 0) / len(ret) * 100
    print(f"  {name:20s} | {up:5.1f}% | {len(ret):5d} | {up - base_up_low:+6.1f}%")

print(f"\n  Near 24h HIGH + filter → DOWN probability after 1h:")
print(f"  {'Filter':20s} | {'Dn%':>6s} | {'N':>6s} | {'vs base':>8s}")
print(f"  {'-'*20}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}")

base_ret_high = forward_returns_array(near_top_24h, 12)
base_dn_high = np.sum(base_ret_high < 0) / len(base_ret_high) * 100

for name, filt in filters.items():
    valid_nan = ~np.isnan(range_pos_24h)
    if name.startswith("15m_") or name.startswith("1h_"):
        combined = (range_pos_24h > 0.9) & valid_nan & filt & ~np.isnan(rsi_15m_5m if "15m" in name else trend_1h_5m)
    elif "vol" in name:
        combined = (range_pos_24h > 0.9) & valid_nan & filt & ~np.isnan(vol_ratio)
    else:
        combined = (range_pos_24h > 0.9) & valid_nan & filt & ~np.isnan(rsi)
    idx = np.where(combined)[0]
    if len(idx) < 20:
        continue
    ret = forward_returns_array(idx, 12)
    if len(ret) == 0:
        continue
    dn = np.sum(ret < 0) / len(ret) * 100
    print(f"  {name:20s} | {dn:5.1f}% | {len(ret):5d} | {dn - base_dn_high:+6.1f}%")


# ======================================================================
print("\n\n" + "=" * 70)
print("11. TRAIN/TEST VALIDATION on 5m")
print("=" * 70)

patterns_5m = {
    "Range low 24h (<10%)": (near_bottom_24h, "up"),
    "Range high 24h (>90%)": (near_top_24h, "down"),
    "Vol spike green (>2x)": (vol_spike_up, "down"),  # reversal
    "Vol spike red (>2x)": (vol_spike_down, "up"),    # reversal
    "Big green (>2x ATR)": (big_green, "down"),       # reversal
    "Big red (>2x ATR)": (big_red, "up"),             # reversal
    "RSI > 70": (rsi_ob, "down"),
    "RSI < 30": (rsi_os, "up"),
}

print(f"\n  {'Pattern':30s} | {'Train':>7s} {'(N)':>6s} | {'Test':>7s} {'(N)':>6s} | {'Gap':>6s}")
print(f"  {'-'*30}-+-{'-'*14}-+-{'-'*14}-+-{'-'*6}")

for name, (indices, direction) in patterns_5m.items():
    train_idx = indices[indices < mid]
    test_idx = indices[indices >= mid]

    train_ret = forward_returns_array(train_idx, 12)  # 1h forward
    test_ret = forward_returns_array(test_idx, 12)

    if len(train_ret) < 30 or len(test_ret) < 30:
        continue

    if direction == "up":
        train_pct = np.sum(train_ret > 0) / len(train_ret) * 100
        test_pct = np.sum(test_ret > 0) / len(test_ret) * 100
    else:
        train_pct = np.sum(train_ret < 0) / len(train_ret) * 100
        test_pct = np.sum(test_ret < 0) / len(test_ret) * 100

    gap = test_pct - train_pct
    print(f"  {name:30s} | {train_pct:6.1f}% ({len(train_ret):4d}) | {test_pct:6.1f}% ({len(test_ret):4d}) | {gap:+5.1f}%")


# ======================================================================
print("\n\n" + "=" * 70)
print("12. MFE/MAE PROFILE — Range Position on 5m")
print("    How far does the reversal go? How much heat do you take?")
print("=" * 70)

for label, indices, is_long in [
    ("Near 24h LOW (long)", near_bottom_24h, True),
    ("Near 24h HIGH (short)", near_top_24h, False),
]:
    print(f"\n  {label} ({len(indices)} signals):")
    for bars, time_label in [(1, "5m"), (3, "15m"), (6, "30m"), (12, "1h"), (24, "2h"), (48, "4h")]:
        valid = indices[indices + bars < n]
        if len(valid) == 0:
            continue

        mfe = np.zeros(len(valid))
        mae = np.zeros(len(valid))
        for j, i in enumerate(valid):
            entry = closes[i]
            if is_long:
                mfe[j] = (np.max(highs[i+1:i+bars+1]) - entry) / entry * 100
                mae[j] = (entry - np.min(lows[i+1:i+bars+1])) / entry * 100
            else:
                mfe[j] = (entry - np.min(lows[i+1:i+bars+1])) / entry * 100
                mae[j] = (np.max(highs[i+1:i+bars+1]) - entry) / entry * 100

        print(f"    {time_label:>4s}: MFE mean={np.mean(mfe):.3f}% med={np.median(mfe):.3f}% | MAE mean={np.mean(mae):.3f}% med={np.median(mae):.3f}% | MFE/MAE={np.mean(mfe)/np.mean(mae):.2f}")


print("\n" + "=" * 70)
print("5-MINUTE EXPLORATION COMPLETE")
print("=" * 70)
