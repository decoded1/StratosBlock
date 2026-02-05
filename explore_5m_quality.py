"""
Phase 3b: Deep quality profiling on 5m
Target: find conditions that reduce signals to 2-3/day while maintaining 55%+ edge.

Current raw signals: ~20-25/day at 55-58% edge
Need: ~2-3/day at 55-60%+ edge

Approach: profile WHAT MAKES a range-extreme signal win vs lose,
then find filters that select for winners.
"""

import numpy as np
import pandas as pd
from src.data_loader import load_data

DATA_PATH = "price_data/BTCUSDT_1m_20250203_20260202.feather"

# Load all timeframes
print("Loading data...")
df_5m = load_data(DATA_PATH, timeframe='5min')
df_10m = load_data(DATA_PATH, timeframe='10min')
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

# ATR
atr14 = np.full(n, np.nan)
for i in range(14, n):
    tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    if i == 14:
        atr14[i] = np.mean([max(highs[j] - lows[j], abs(highs[j] - closes[j-1]), abs(lows[j] - closes[j-1])) for j in range(1, 15)])
    else:
        atr14[i] = (atr14[i-1] * 13 + tr) / 14

# Volume ratio
vol_ma20 = np.full(n, np.nan)
for i in range(20, n):
    vol_ma20[i] = np.mean(volumes[i-20:i])
vol_ratio = np.where(vol_ma20 > 0, volumes / vol_ma20, np.nan)

# EMA20 on 5m
ema20 = np.full(n, np.nan)
ema20[19] = np.mean(closes[:20])
for i in range(20, n):
    ema20[i] = closes[i] * (2/21) + ema20[i-1] * (19/21)

# RSI on 5m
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
avg_gain[14] = np.mean(gains[1:15])
avg_loss[14] = np.mean(losses_arr[1:15])
if avg_loss[14] > 0:
    rsi[14] = 100 - 100 / (1 + avg_gain[14] / avg_loss[14])
for i in range(15, n):
    avg_gain[i] = (avg_gain[i-1] * 13 + gains[i]) / 14
    avg_loss[i] = (avg_loss[i-1] * 13 + losses_arr[i]) / 14
    if avg_loss[i] > 0:
        rsi[i] = 100 - 100 / (1 + avg_gain[i] / avg_loss[i])
    else:
        rsi[i] = 100

# 1h context
closes_1h = df_1h['close'].values
n_1h = len(closes_1h)
ema20_1h = np.full(n_1h, np.nan)
ema20_1h[19] = np.mean(closes_1h[:20])
for i in range(20, n_1h):
    ema20_1h[i] = closes_1h[i] * (2/21) + ema20_1h[i-1] * (19/21)

ts_1h = df_1h['timestamp'].values
ts_1h_lookup = {ts: i for i, ts in enumerate(ts_1h)}

trend_1h_5m = np.full(n, np.nan)
for i in range(n):
    ts = timestamps[i]
    ts_1h_parent = ts - (ts - ts_1h[0]) % np.timedelta64(1, 'h')
    if ts_1h_parent in ts_1h_lookup:
        idx = ts_1h_lookup[ts_1h_parent]
        if idx < n_1h and not np.isnan(ema20_1h[idx]):
            trend_1h_5m[i] = (closes_1h[idx] - ema20_1h[idx]) / ema20_1h[idx] * 100

# 15m RSI
closes_15m = df_15m['close'].values
n_15m = len(closes_15m)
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

ts_15m = df_15m['timestamp'].values
ts_15m_lookup = {ts: i for i, ts in enumerate(ts_15m)}
rsi_15m_5m = np.full(n, np.nan)
for i in range(n):
    ts = timestamps[i]
    ts_15m_parent = ts - (ts - ts_15m[0]) % np.timedelta64(15, 'm')
    if ts_15m_parent in ts_15m_lookup:
        idx = ts_15m_lookup[ts_15m_parent]
        if idx < n_15m and not np.isnan(rsi_15m[idx]):
            rsi_15m_5m[i] = rsi_15m[idx]

# 24h range position
def forward_returns_array(indices, bars=1):
    valid = indices[indices + bars < n]
    return (closes[valid + bars] - closes[valid]) / closes[valid]

lookback = 288  # 24h
range_pos = np.full(n, np.nan)
range_hi = np.full(n, np.nan)
range_lo = np.full(n, np.nan)
for i in range(lookback, n):
    hi = np.max(highs[i-lookback:i])
    lo = np.min(lows[i-lookback:i])
    range_hi[i] = hi
    range_lo[i] = lo
    if hi > lo:
        range_pos[i] = (closes[i] - lo) / (hi - lo)

# Get signal bars
near_bottom = np.where((range_pos < 0.1) & ~np.isnan(range_pos))[0]
near_top = np.where((range_pos > 0.9) & ~np.isnan(range_pos))[0]

print(f"  Near 24h LOW: {len(near_bottom)} signals ({len(near_bottom)/days:.1f}/day)")
print(f"  Near 24h HIGH: {len(near_top)} signals ({len(near_top)/days:.1f}/day)")


# ======================================================================
print("\n" + "=" * 70)
print("1. WIN vs LOSS PROFILING")
print("   What's different about signals that work?")
print("   Using 1h forward return as win/loss criterion")
print("=" * 70)

def profile_winners_losers(label, indices, is_long, horizon=12):
    """Compare properties of winning vs losing signals."""
    valid = indices[indices + horizon < n]
    if len(valid) == 0:
        return

    ret = (closes[valid + horizon] - closes[valid]) / closes[valid]
    if is_long:
        wins = valid[ret > 0]
        losses = valid[ret <= 0]
    else:
        wins = valid[ret < 0]
        losses = valid[ret >= 0]

    wr = len(wins) / len(valid) * 100
    print(f"\n  {label}: {len(valid)} signals, {wr:.1f}% WR at {horizon}b")
    print(f"  {'Property':30s} | {'Winners':>10s} | {'Losers':>10s} | {'Delta':>10s} | {'Signal':>8s}")
    print(f"  {'-'*30}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}")

    properties = {}

    # Range position (how deep into extreme)
    rp_w = range_pos[wins]
    rp_l = range_pos[losses]
    properties['range_position'] = (np.mean(rp_w), np.mean(rp_l))

    # Distance from range boundary (% of range)
    if is_long:
        dist_w = (closes[wins] - range_lo[wins]) / (range_hi[wins] - range_lo[wins])
        dist_l = (closes[losses] - range_lo[losses]) / (range_hi[losses] - range_lo[losses])
    else:
        dist_w = (range_hi[wins] - closes[wins]) / (range_hi[wins] - range_lo[wins])
        dist_l = (range_hi[losses] - closes[losses]) / (range_hi[losses] - range_lo[losses])
    properties['dist_from_boundary'] = (np.mean(dist_w), np.mean(dist_l))

    # ATR at signal
    atr_w = atr14[wins][~np.isnan(atr14[wins])]
    atr_l = atr14[losses][~np.isnan(atr14[losses])]
    if len(atr_w) > 0 and len(atr_l) > 0:
        properties['atr_pct'] = (np.mean(atr_w/closes[wins[~np.isnan(atr14[wins])]]*100),
                                  np.mean(atr_l/closes[losses[~np.isnan(atr14[losses])]]*100))

    # Volume ratio
    vr_w = vol_ratio[wins][~np.isnan(vol_ratio[wins])]
    vr_l = vol_ratio[losses][~np.isnan(vol_ratio[losses])]
    if len(vr_w) > 0 and len(vr_l) > 0:
        properties['vol_ratio'] = (np.mean(vr_w), np.mean(vr_l))

    # RSI
    rsi_w = rsi[wins][~np.isnan(rsi[wins])]
    rsi_l = rsi[losses][~np.isnan(rsi[losses])]
    if len(rsi_w) > 0 and len(rsi_l) > 0:
        properties['rsi_5m'] = (np.mean(rsi_w), np.mean(rsi_l))

    # 15m RSI
    rsi15_w = rsi_15m_5m[wins][~np.isnan(rsi_15m_5m[wins])]
    rsi15_l = rsi_15m_5m[losses][~np.isnan(rsi_15m_5m[losses])]
    if len(rsi15_w) > 0 and len(rsi15_l) > 0:
        properties['rsi_15m'] = (np.mean(rsi15_w), np.mean(rsi15_l))

    # 1h trend
    t1h_w = trend_1h_5m[wins][~np.isnan(trend_1h_5m[wins])]
    t1h_l = trend_1h_5m[losses][~np.isnan(trend_1h_5m[losses])]
    if len(t1h_w) > 0 and len(t1h_l) > 0:
        properties['trend_1h'] = (np.mean(t1h_w), np.mean(t1h_l))

    # Body ratio of signal candle
    br_w = body_ratio[wins]
    br_l = body_ratio[losses]
    properties['body_ratio'] = (np.mean(br_w), np.mean(br_l))

    # Signal candle direction (is it confirming the reversal?)
    if is_long:
        green_w = np.mean(green[wins]) * 100
        green_l = np.mean(green[losses]) * 100
        properties['signal_green%'] = (green_w, green_l)
    else:
        red_w = np.mean(~green[wins]) * 100
        red_l = np.mean(~green[losses]) * 100
        properties['signal_red%'] = (red_w, red_l)

    # Hours since range low/high was set
    # (how "fresh" is the extreme)
    hours_since_extreme_w = []
    hours_since_extreme_l = []
    for idx_arr, result_arr in [(wins, hours_since_extreme_w), (losses, hours_since_extreme_l)]:
        for i in idx_arr:
            if is_long:
                # Find when the range low was set
                window_lows = lows[i-lookback:i]
                bars_ago = lookback - np.argmin(window_lows)
                result_arr.append(bars_ago / 12)  # convert to hours
            else:
                window_highs = highs[i-lookback:i]
                bars_ago = lookback - np.argmax(window_highs)
                result_arr.append(bars_ago / 12)
    properties['hours_since_extreme'] = (np.mean(hours_since_extreme_w), np.mean(hours_since_extreme_l))

    # Speed of approach to extreme (how quickly did price get here)
    # Measure return over last 6 bars (30m)
    approach_w = []
    approach_l = []
    for idx_arr, result_arr in [(wins, approach_w), (losses, approach_l)]:
        for i in idx_arr:
            if i >= 6:
                ret_30m = (closes[i] - closes[i-6]) / closes[i-6] * 100
                result_arr.append(ret_30m)
    if approach_w and approach_l:
        properties['30m_approach_%'] = (np.mean(approach_w), np.mean(approach_l))

    # Range width (is the 24h range wide or narrow?)
    rw_w = ((range_hi[wins] - range_lo[wins]) / closes[wins] * 100)
    rw_l = ((range_hi[losses] - range_lo[losses]) / closes[losses] * 100)
    properties['range_width_%'] = (np.mean(rw_w), np.mean(rw_l))

    # Number of times price has been at this level in last 24h
    touches_w = []
    touches_l = []
    for idx_arr, result_arr in [(wins, touches_w), (losses, touches_l)]:
        for i in idx_arr:
            if is_long:
                level = closes[i]
                tolerance = atr14[i] * 0.5 if not np.isnan(atr14[i]) else candle_range[i]
                count = np.sum(np.abs(lows[i-lookback:i] - level) < tolerance)
            else:
                level = closes[i]
                tolerance = atr14[i] * 0.5 if not np.isnan(atr14[i]) else candle_range[i]
                count = np.sum(np.abs(highs[i-lookback:i] - level) < tolerance)
            result_arr.append(count)
    properties['level_touches_24h'] = (np.mean(touches_w), np.mean(touches_l))

    # How many 5m bars has price been in this extreme zone (<10% or >90%)
    bars_in_zone_w = []
    bars_in_zone_l = []
    for idx_arr, result_arr in [(wins, bars_in_zone_w), (losses, bars_in_zone_l)]:
        for i in idx_arr:
            count = 0
            for j in range(1, min(lookback, i)):
                rp_j = range_pos[i - j] if not np.isnan(range_pos[i - j]) else 0.5
                if (is_long and rp_j < 0.1) or (not is_long and rp_j > 0.9):
                    count += 1
                else:
                    break
            result_arr.append(count)
    properties['bars_in_zone'] = (np.mean(bars_in_zone_w), np.mean(bars_in_zone_l))

    for prop, (w_val, l_val) in properties.items():
        delta = w_val - l_val
        sig = "***" if abs(delta) > 0.1 * max(abs(w_val), abs(l_val), 0.01) else ""
        print(f"  {prop:30s} | {w_val:10.3f} | {l_val:10.3f} | {delta:+10.3f} | {sig:>8s}")

    return properties

props_long = profile_winners_losers("LONG (near 24h low)", near_bottom, is_long=True)
props_short = profile_winners_losers("SHORT (near 24h high)", near_top, is_long=False)


# ======================================================================
print("\n\n" + "=" * 70)
print("2. DEEP FILTER SCAN")
print("   Test many threshold combinations to find 2-3/day sweet spot")
print("=" * 70)

hours = pd.to_datetime(timestamps).hour

# For each signal, compute features
def compute_features(indices, is_long):
    """Compute feature vectors for signal bars."""
    feats = {}
    for i in indices:
        f = {}
        f['range_pos'] = range_pos[i] if not np.isnan(range_pos[i]) else 0.5
        f['atr_pct'] = atr14[i] / closes[i] * 100 if not np.isnan(atr14[i]) else 0
        f['vol_ratio'] = vol_ratio[i] if not np.isnan(vol_ratio[i]) else 1.0
        f['rsi'] = rsi[i] if not np.isnan(rsi[i]) else 50
        f['rsi_15m'] = rsi_15m_5m[i] if not np.isnan(rsi_15m_5m[i]) else 50
        f['trend_1h'] = trend_1h_5m[i] if not np.isnan(trend_1h_5m[i]) else 0
        f['body_ratio'] = body_ratio[i]
        f['green'] = green[i]
        f['hour'] = hours[i]
        f['range_width'] = (range_hi[i] - range_lo[i]) / closes[i] * 100 if range_hi[i] > range_lo[i] else 0

        # Approach speed
        if i >= 6:
            f['approach_30m'] = (closes[i] - closes[i-6]) / closes[i-6] * 100
        else:
            f['approach_30m'] = 0

        # Bars in zone
        count = 0
        for j in range(1, min(lookback, i)):
            rp_j = range_pos[i - j] if not np.isnan(range_pos[i - j]) else 0.5
            if (is_long and rp_j < 0.1) or (not is_long and rp_j > 0.9):
                count += 1
            else:
                break
        f['bars_in_zone'] = count

        # Hours since extreme was set
        if is_long:
            window_lows = lows[i-lookback:i]
            bars_ago = lookback - np.argmin(window_lows)
        else:
            window_highs = highs[i-lookback:i]
            bars_ago = lookback - np.argmax(window_highs)
        f['hours_since_extreme'] = bars_ago / 12

        feats[i] = f
    return feats


print("\n  Computing features...")
feats_long = compute_features(near_bottom, is_long=True)
feats_short = compute_features(near_top, is_long=False)


def test_filter(label, indices, feats, is_long, condition_fn, horizon=12):
    """Test a filter condition on signals."""
    passing = [i for i in indices if i + horizon < n and condition_fn(feats[i])]
    if len(passing) < 30:
        return None
    passing = np.array(passing)
    ret = (closes[passing + horizon] - closes[passing]) / closes[passing]
    if is_long:
        wr = np.sum(ret > 0) / len(ret) * 100
    else:
        wr = np.sum(ret < 0) / len(ret) * 100
    per_day = len(passing) / days

    # Train/test
    train = passing[passing < mid]
    test = passing[passing >= mid]
    if len(train) > 10 and len(test) > 10:
        train_ret = (closes[train + horizon] - closes[train]) / closes[train]
        test_ret = (closes[test + horizon] - closes[test]) / closes[test]
        if is_long:
            train_wr = np.sum(train_ret > 0) / len(train_ret) * 100
            test_wr = np.sum(test_ret > 0) / len(test_ret) * 100
        else:
            train_wr = np.sum(train_ret < 0) / len(train_ret) * 100
            test_wr = np.sum(test_ret < 0) / len(test_ret) * 100
        gap = test_wr - train_wr
    else:
        train_wr = test_wr = gap = float('nan')

    return {'label': label, 'wr': wr, 'n': len(passing), 'per_day': per_day,
            'train_wr': train_wr, 'test_wr': test_wr, 'gap': gap}


# Test individual filters
filters = [
    # Range position thresholds
    ("range_pos < 0.05", lambda f: f['range_pos'] < 0.05),
    ("range_pos < 0.03", lambda f: f['range_pos'] < 0.03),
    ("range_pos < 0.01", lambda f: f['range_pos'] < 0.01),
    # Range width
    ("range_width > 1%", lambda f: f['range_width'] > 1),
    ("range_width > 1.5%", lambda f: f['range_width'] > 1.5),
    ("range_width > 2%", lambda f: f['range_width'] > 2),
    ("range_width > 3%", lambda f: f['range_width'] > 3),
    # Approach speed (long: falling into low, short: rising into high)
    ("slow approach (<-0.1%)", lambda f: f['approach_30m'] < -0.1),
    ("fast approach (<-0.3%)", lambda f: f['approach_30m'] < -0.3),
    ("fast approach (<-0.5%)", lambda f: f['approach_30m'] < -0.5),
    # Bars in zone (consolidating at extreme)
    ("bars_in_zone >= 3", lambda f: f['bars_in_zone'] >= 3),
    ("bars_in_zone >= 6", lambda f: f['bars_in_zone'] >= 6),
    ("bars_in_zone >= 12", lambda f: f['bars_in_zone'] >= 12),
    # Hours since extreme
    ("extreme < 2h old", lambda f: f['hours_since_extreme'] < 2),
    ("extreme < 4h old", lambda f: f['hours_since_extreme'] < 4),
    ("extreme > 8h old", lambda f: f['hours_since_extreme'] > 8),
    ("extreme > 12h old", lambda f: f['hours_since_extreme'] > 12),
    # ATR (volatility)
    ("low atr (<0.08%)", lambda f: f['atr_pct'] < 0.08),
    ("high atr (>0.12%)", lambda f: f['atr_pct'] > 0.12),
    # Volume
    ("vol spike (>1.5x)", lambda f: f['vol_ratio'] > 1.5),
    ("vol dry (<0.5x)", lambda f: f['vol_ratio'] < 0.5),
    # 5m RSI aligned with reversal
    ("rsi < 35 (long)", lambda f: f['rsi'] < 35),
    ("rsi > 65 (short)", lambda f: f['rsi'] > 65),
    ("rsi < 25", lambda f: f['rsi'] < 25),
    ("rsi > 75", lambda f: f['rsi'] > 75),
    # 1h trend WITH reversal (counter-trend bounce)
    ("1h trend bearish (long)", lambda f: f['trend_1h'] < -0.3),
    ("1h trend bullish (short)", lambda f: f['trend_1h'] > 0.3),
    # 1h trend AGAINST reversal (trend-following at pullback)
    ("1h trend bullish (long)", lambda f: f['trend_1h'] > 0.3),
    ("1h trend bearish (short)", lambda f: f['trend_1h'] < -0.3),
    # Signal candle confirmation
    ("signal green (long)", lambda f: f['green']),
    ("signal red (short)", lambda f: not f['green']),
    # Time-of-day
    ("US session (13-17)", lambda f: 13 <= f['hour'] <= 17),
    ("London (8-12)", lambda f: 8 <= f['hour'] <= 12),
    ("NOT Asia (not 0-7)", lambda f: f['hour'] >= 8),
]

print("\n  LONG signals (near 24h low):")
print(f"  {'Filter':35s} | {'WR':>6s} | {'N':>6s} | {'/day':>5s} | {'Train':>6s} | {'Test':>6s} | {'Gap':>6s}")
print(f"  {'-'*35}-+-{'-'*6}-+-{'-'*6}-+-{'-'*5}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")

results_long = []
for label, cond in filters:
    # Skip short-specific filters for longs
    if "(short)" in label:
        continue
    r = test_filter(label, near_bottom, feats_long, True, cond)
    if r:
        results_long.append(r)
        print(f"  {r['label']:35s} | {r['wr']:5.1f}% | {r['n']:5d} | {r['per_day']:4.1f} | {r['train_wr']:5.1f}% | {r['test_wr']:5.1f}% | {r['gap']:+5.1f}%")

print(f"\n  SHORT signals (near 24h high):")
print(f"  {'Filter':35s} | {'WR':>6s} | {'N':>6s} | {'/day':>5s} | {'Train':>6s} | {'Test':>6s} | {'Gap':>6s}")
print(f"  {'-'*35}-+-{'-'*6}-+-{'-'*6}-+-{'-'*5}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")

results_short = []
for label, cond in filters:
    # Skip long-specific filters for shorts
    if "(long)" in label:
        continue
    r = test_filter(label, near_top, feats_short, False, cond)
    if r:
        results_short.append(r)
        print(f"  {r['label']:35s} | {r['wr']:5.1f}% | {r['n']:5d} | {r['per_day']:4.1f} | {r['train_wr']:5.1f}% | {r['test_wr']:5.1f}% | {r['gap']:+5.1f}%")


# ======================================================================
print("\n\n" + "=" * 70)
print("3. COMBINED FILTERS — TARGET 2-3/DAY")
print("   Stack the best independent filters")
print("=" * 70)

# Based on individual filter results, test promising combinations
combos = [
    # Tight range position + range width
    ("rp<0.05 + rw>1.5%", lambda f: f['range_pos'] < 0.05 and f['range_width'] > 1.5),
    ("rp<0.05 + rw>2%", lambda f: f['range_pos'] < 0.05 and f['range_width'] > 2),
    ("rp<0.03 + rw>1.5%", lambda f: f['range_pos'] < 0.03 and f['range_width'] > 1.5),
    # Range + zone consolidation
    ("rp<0.05 + zone>=6", lambda f: f['range_pos'] < 0.05 and f['bars_in_zone'] >= 6),
    ("rp<0.05 + zone>=12", lambda f: f['range_pos'] < 0.05 and f['bars_in_zone'] >= 12),
    # Range + old extreme (support/resistance tested over time)
    ("rp<0.05 + extreme>8h", lambda f: f['range_pos'] < 0.05 and f['hours_since_extreme'] > 8),
    ("rp<0.05 + extreme>12h", lambda f: f['range_pos'] < 0.05 and f['hours_since_extreme'] > 12),
    # Range + approach speed
    ("rp<0.05 + fast approach", lambda f: f['range_pos'] < 0.05 and f['approach_30m'] < -0.3),
    # Range + 1h trend
    ("rp<0.05 + 1h bullish (long)", lambda f: f['range_pos'] < 0.05 and f['trend_1h'] > 0.3),
    ("rp<0.05 + 1h bearish (long)", lambda f: f['range_pos'] < 0.05 and f['trend_1h'] < -0.3),
    ("rp<0.05 + 1h bearish (short)", lambda f: f['range_pos'] < 0.05 and f['trend_1h'] < -0.3),
    ("rp<0.05 + 1h bullish (short)", lambda f: f['range_pos'] < 0.05 and f['trend_1h'] > 0.3),
    # Range + wide range + zone
    ("rp<0.05 + rw>1.5% + zone>=3", lambda f: f['range_pos'] < 0.05 and f['range_width'] > 1.5 and f['bars_in_zone'] >= 3),
    ("rp<0.05 + rw>2% + zone>=3", lambda f: f['range_pos'] < 0.05 and f['range_width'] > 2 and f['bars_in_zone'] >= 3),
    # Range + wide + old extreme
    ("rp<0.05 + rw>1.5% + ext>8h", lambda f: f['range_pos'] < 0.05 and f['range_width'] > 1.5 and f['hours_since_extreme'] > 8),
    # Range + NOT asia
    ("rp<0.05 + NOT asia", lambda f: f['range_pos'] < 0.05 and f['hour'] >= 8),
    # Range + US session
    ("rp<0.05 + US session", lambda f: f['range_pos'] < 0.05 and 13 <= f['hour'] <= 17),
    # Tight range + signal confirmation
    ("rp<0.05 + signal green (long)", lambda f: f['range_pos'] < 0.05 and f['green']),
    ("rp<0.05 + signal red (short)", lambda f: f['range_pos'] < 0.05 and not f['green']),
    # Triple stack: range + width + time
    ("rp<0.05 + rw>1.5% + NOT asia", lambda f: f['range_pos'] < 0.05 and f['range_width'] > 1.5 and f['hour'] >= 8),
    ("rp<0.05 + rw>1.5% + US", lambda f: f['range_pos'] < 0.05 and f['range_width'] > 1.5 and 13 <= f['hour'] <= 17),
    # Range width as primary (maybe better than range position?)
    ("rw>3% + zone>=6", lambda f: f['range_width'] > 3 and f['bars_in_zone'] >= 6),
    ("rw>3% + extreme>12h", lambda f: f['range_width'] > 3 and f['hours_since_extreme'] > 12),
]

print("\n  LONG combinations:")
print(f"  {'Combo':40s} | {'WR':>6s} | {'N':>6s} | {'/day':>5s} | {'Train':>6s} | {'Test':>6s} | {'Gap':>6s}")
print(f"  {'-'*40}-+-{'-'*6}-+-{'-'*6}-+-{'-'*5}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")

for label, cond in combos:
    if "(short)" in label:
        continue
    r = test_filter(label, near_bottom, feats_long, True, cond)
    if r:
        marker = " <<<" if 1.5 <= r['per_day'] <= 4 and r['wr'] > 56 else ""
        print(f"  {r['label']:40s} | {r['wr']:5.1f}% | {r['n']:5d} | {r['per_day']:4.1f} | {r['train_wr']:5.1f}% | {r['test_wr']:5.1f}% | {r['gap']:+5.1f}%{marker}")

print(f"\n  SHORT combinations:")
print(f"  {'Combo':40s} | {'WR':>6s} | {'N':>6s} | {'/day':>5s} | {'Train':>6s} | {'Test':>6s} | {'Gap':>6s}")
print(f"  {'-'*40}-+-{'-'*6}-+-{'-'*6}-+-{'-'*5}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")

for label, cond in combos:
    if "(long)" in label:
        continue
    r = test_filter(label, near_top, feats_short, False, cond)
    if r:
        marker = " <<<" if 1.5 <= r['per_day'] <= 4 and r['wr'] > 56 else ""
        print(f"  {r['label']:40s} | {r['wr']:5.1f}% | {r['n']:5d} | {r['per_day']:4.1f} | {r['train_wr']:5.1f}% | {r['test_wr']:5.1f}% | {r['gap']:+5.1f}%{marker}")


# ======================================================================
print("\n\n" + "=" * 70)
print("4. ENTRY TIMING — FIRST TOUCH vs RETURN VISITS")
print("   Is it better to enter on first touch of extreme or wait?")
print("=" * 70)

# Mark first touch of extreme zone after price was in mid-range
first_touch_long = []
first_touch_short = []
return_visit_long = []
return_visit_short = []

was_mid = True  # Track if price was recently in mid-range
for i in range(lookback, n):
    if np.isnan(range_pos[i]):
        continue

    if 0.3 < range_pos[i] < 0.7:
        was_mid = True

    if range_pos[i] < 0.1:
        if was_mid:
            first_touch_long.append(i)
            was_mid = False
        else:
            return_visit_long.append(i)

was_mid = True
for i in range(lookback, n):
    if np.isnan(range_pos[i]):
        continue

    if 0.3 < range_pos[i] < 0.7:
        was_mid = True

    if range_pos[i] > 0.9:
        if was_mid:
            first_touch_short.append(i)
            was_mid = False
        else:
            return_visit_short.append(i)

first_touch_long = np.array(first_touch_long)
first_touch_short = np.array(first_touch_short)
return_visit_long = np.array(return_visit_long)
return_visit_short = np.array(return_visit_short)

print(f"\n  LONG:")
print(f"    First touch of 24h low zone: {len(first_touch_long)} ({len(first_touch_long)/days:.1f}/day)")
if len(first_touch_long) > 0:
    ret = forward_returns_array(first_touch_long, 12)
    up = np.sum(ret > 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    → UP after 1h: {up:.1f}%")
    ret4h = forward_returns_array(first_touch_long, 48)
    up4h = np.sum(ret4h > 0) / len(ret4h) * 100 if len(ret4h) > 0 else 0
    print(f"    → UP after 4h: {up4h:.1f}%")

print(f"    Return visits: {len(return_visit_long)} ({len(return_visit_long)/days:.1f}/day)")
if len(return_visit_long) > 0:
    ret = forward_returns_array(return_visit_long, 12)
    up = np.sum(ret > 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    → UP after 1h: {up:.1f}%")

print(f"\n  SHORT:")
print(f"    First touch of 24h high zone: {len(first_touch_short)} ({len(first_touch_short)/days:.1f}/day)")
if len(first_touch_short) > 0:
    ret = forward_returns_array(first_touch_short, 12)
    dn = np.sum(ret < 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    → DOWN after 1h: {dn:.1f}%")
    ret4h = forward_returns_array(first_touch_short, 48)
    dn4h = np.sum(ret4h < 0) / len(ret4h) * 100 if len(ret4h) > 0 else 0
    print(f"    → DOWN after 4h: {dn4h:.1f}%")

print(f"    Return visits: {len(return_visit_short)} ({len(return_visit_short)/days:.1f}/day)")
if len(return_visit_short) > 0:
    ret = forward_returns_array(return_visit_short, 12)
    dn = np.sum(ret < 0) / len(ret) * 100 if len(ret) > 0 else 0
    print(f"    → DOWN after 1h: {dn:.1f}%")


# ======================================================================
print("\n\n" + "=" * 70)
print("5. 10m and 15m COMPARISON")
print("   Same analysis on 10m and 15m for the user's secondary timeframes")
print("=" * 70)

for tf_label, tf_df, bars_per_hour in [("10m", df_10m, 6), ("15m", df_15m, 4)]:
    tf_n = len(tf_df)
    tf_closes = tf_df['close'].values
    tf_highs = tf_df['high'].values
    tf_lows = tf_df['low'].values
    tf_days = tf_n / (bars_per_hour * 24)

    lookback_tf = 24 * bars_per_hour
    rp_tf = np.full(tf_n, np.nan)
    for i in range(lookback_tf, tf_n):
        hi = np.max(tf_highs[i-lookback_tf:i])
        lo = np.min(tf_lows[i-lookback_tf:i])
        if hi > lo:
            rp_tf[i] = (tf_closes[i] - lo) / (hi - lo)

    near_bot_tf = np.where((rp_tf < 0.1) & ~np.isnan(rp_tf))[0]
    near_top_tf = np.where((rp_tf > 0.9) & ~np.isnan(rp_tf))[0]

    # 1h forward = bars_per_hour bars
    horizon_1h = bars_per_hour

    print(f"\n  {tf_label}:")
    for label, idx, direction in [
        (f"Near 24h LOW (<10%)", near_bot_tf, "up"),
        (f"Near 24h HIGH (>90%)", near_top_tf, "down"),
    ]:
        valid = idx[idx + horizon_1h < tf_n]
        if len(valid) == 0:
            continue
        ret = (tf_closes[valid + horizon_1h] - tf_closes[valid]) / tf_closes[valid]
        if direction == "up":
            wr = np.sum(ret > 0) / len(ret) * 100
        else:
            wr = np.sum(ret < 0) / len(ret) * 100

        # 4h
        horizon_4h = bars_per_hour * 4
        valid4 = idx[idx + horizon_4h < tf_n]
        ret4 = (tf_closes[valid4 + horizon_4h] - tf_closes[valid4]) / tf_closes[valid4]
        if direction == "up":
            wr4 = np.sum(ret4 > 0) / len(ret4) * 100
        else:
            wr4 = np.sum(ret4 < 0) / len(ret4) * 100

        # Train/test
        mid_tf = tf_n // 2
        train = idx[idx < mid_tf]
        test = idx[idx >= mid_tf]
        train_ret = (tf_closes[train[train + horizon_1h < tf_n] + horizon_1h] - tf_closes[train[train + horizon_1h < tf_n]]) / tf_closes[train[train + horizon_1h < tf_n]]
        test_ret = (tf_closes[test[test + horizon_1h < tf_n] + horizon_1h] - tf_closes[test[test + horizon_1h < tf_n]]) / tf_closes[test[test + horizon_1h < tf_n]]
        if direction == "up":
            train_wr = np.sum(train_ret > 0) / len(train_ret) * 100 if len(train_ret) > 0 else 0
            test_wr = np.sum(test_ret > 0) / len(test_ret) * 100 if len(test_ret) > 0 else 0
        else:
            train_wr = np.sum(train_ret < 0) / len(train_ret) * 100 if len(train_ret) > 0 else 0
            test_wr = np.sum(test_ret < 0) / len(test_ret) * 100 if len(test_ret) > 0 else 0

        print(f"    {label}: {direction} 1h={wr:.1f}%, 4h={wr4:.1f}% ({len(valid)} signals, {len(valid)/tf_days:.1f}/day) T/T: {train_wr:.1f}%→{test_wr:.1f}%")


print("\n" + "=" * 70)
print("QUALITY PROFILING COMPLETE")
print("=" * 70)
