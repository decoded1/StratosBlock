"""
Deep exploration of consecutive candle streak reversals on BTC/USDT 15m.

No strategy logic — pure data gathering. Every dimension of the pattern:
  1. Streak definition sensitivity (green/red vs up/down vs body-based)
  2. Optimal streak length curve
  3. Reversal magnitude and duration
  4. Volatility context
  5. Time-of-day interaction
  6. Streak candle characteristics (body size, acceleration, total move)
  7. Volume during streaks
  8. What characterizes FALSE signals (continuation instead of reversal)
  9. Monthly stability
  10. Train/test consistency
  11. Asymmetry analysis (green vs red)
  12. Combined signals (streak + volatility regime)
"""
import sys, os
import numpy as np
import pandas as pd
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.data_loader import load_data

filepath = "price_data/BTCUSDT_1m_20250203_20260202.feather"
df = load_data(filepath, timeframe='15min')
n = len(df)

highs = df['high'].values
lows = df['low'].values
closes = df['close'].values
opens = df['open'].values
timestamps = df['timestamp'].values
volumes = df['volume'].values
hours = pd.to_datetime(timestamps).hour
months = pd.to_datetime(timestamps).month

# Precompute
returns = np.diff(closes) / closes[:-1]
candle_green = closes > opens  # green candle
candle_red = closes < opens    # red candle
candle_up = np.zeros(n, dtype=bool)  # close > prev close
candle_down = np.zeros(n, dtype=bool)
candle_up[1:] = closes[1:] > closes[:-1]
candle_down[1:] = closes[1:] < closes[:-1]

# Body sizes
bodies = np.abs(closes - opens)
candle_ranges = highs - lows
body_ratio = np.where(candle_ranges > 0, bodies / candle_ranges, 0)

# ATR
atr_period = 14
tr = np.maximum(highs - lows,
                np.maximum(np.abs(highs - np.roll(closes, 1)),
                           np.abs(lows - np.roll(closes, 1))))
tr[0] = highs[0] - lows[0]
atr = pd.Series(tr).rolling(atr_period).mean().values
atr_pct = atr / closes * 100

# Train/test
mid = n // 2

# ============================================================
# 1. STREAK DEFINITION SENSITIVITY
# ============================================================
print("="*70)
print("1. STREAK DEFINITION SENSITIVITY")
print("   Does it matter HOW we define 'consecutive same direction'?")
print("="*70)

def find_streaks(condition_array, min_len=3, max_len=10):
    """Find all streaks where condition_array is True for >= min_len bars.
    Returns list of (end_index, streak_length)."""
    streaks = []
    current_len = 0
    for i in range(len(condition_array)):
        if condition_array[i]:
            current_len += 1
        else:
            if current_len >= min_len:
                # Record streak ending at i-1
                streaks.append((i - 1, min(current_len, max_len)))
            current_len = 0
    if current_len >= min_len:
        streaks.append((len(condition_array) - 1, min(current_len, max_len)))
    return streaks

def analyze_reversal(streaks, direction_label, bars_ahead_list=[1, 2, 4, 8, 16]):
    """For each streak, measure what happens in the next N bars."""
    results = {}
    for ahead in bars_ahead_list:
        reversals = 0
        continuations = 0
        reversal_sizes = []
        continuation_sizes = []

        for end_idx, slen in streaks:
            if end_idx + ahead >= n:
                continue
            future_ret = (closes[end_idx + ahead] - closes[end_idx]) / closes[end_idx]

            if direction_label == 'GREEN' or direction_label == 'UP':
                # Expecting reversal = price goes DOWN
                if future_ret < 0:
                    reversals += 1
                    reversal_sizes.append(abs(future_ret))
                else:
                    continuations += 1
                    continuation_sizes.append(abs(future_ret))
            else:
                # RED/DOWN: expecting reversal = price goes UP
                if future_ret > 0:
                    reversals += 1
                    reversal_sizes.append(abs(future_ret))
                else:
                    continuations += 1
                    continuation_sizes.append(abs(future_ret))

        total = reversals + continuations
        rev_rate = reversals / total * 100 if total > 0 else 0
        avg_rev = np.mean(reversal_sizes) * 100 if reversal_sizes else 0
        avg_cont = np.mean(continuation_sizes) * 100 if continuation_sizes else 0

        results[ahead] = {
            'total': total, 'rev_rate': rev_rate,
            'avg_rev': avg_rev, 'avg_cont': avg_cont,
        }
    return results

# Definition A: green/red (close vs open)
green_streaks = find_streaks(candle_green, min_len=3)
red_streaks = find_streaks(candle_red, min_len=3)

# Definition B: up/down (close vs prev close)
up_streaks = find_streaks(candle_up, min_len=3)
down_streaks = find_streaks(candle_down, min_len=3)

# Definition C: strong body (green/red AND body_ratio > 0.5)
strong_green = candle_green & (body_ratio > 0.5)
strong_red = candle_red & (body_ratio > 0.5)
strong_green_streaks = find_streaks(strong_green, min_len=3)
strong_red_streaks = find_streaks(strong_red, min_len=3)

print(f"\n  Definition A (close > open = green):")
print(f"    Green streaks (3+): {len(green_streaks)}")
print(f"    Red streaks (3+):   {len(red_streaks)}")

print(f"  Definition B (close > prev close = up):")
print(f"    Up streaks (3+):    {len(up_streaks)}")
print(f"    Down streaks (3+):  {len(down_streaks)}")

print(f"  Definition C (strong body > 0.5 + green/red):")
print(f"    Strong green (3+):  {len(strong_green_streaks)}")
print(f"    Strong red (3+):    {len(strong_red_streaks)}")

# Compare reversal rates for each definition (1-bar ahead)
print(f"\n  1-bar reversal rate comparison:")
print(f"  {'Definition':<30} {'Bull(3+)':>10} {'Bear(3+)':>10}")
print(f"  {'-'*30} {'-'*10} {'-'*10}")

for label, bull_s, bear_s, bull_dir, bear_dir in [
    ('A: green/red', green_streaks, red_streaks, 'GREEN', 'RED'),
    ('B: up/down', up_streaks, down_streaks, 'UP', 'DOWN'),
    ('C: strong body', strong_green_streaks, strong_red_streaks, 'GREEN', 'RED'),
]:
    bull_r = analyze_reversal(bull_s, bull_dir, [1])
    bear_r = analyze_reversal(bear_s, bear_dir, [1])
    bull_pct = bull_r[1]['rev_rate']
    bear_pct = bear_r[1]['rev_rate']
    bull_n = bull_r[1]['total']
    bear_n = bear_r[1]['total']
    print(f"  {label:<30} {bull_pct:.1f}% ({bull_n:>4}n) {bear_pct:.1f}% ({bear_n:>4}n)")


# ============================================================
# 2. OPTIMAL STREAK LENGTH
# ============================================================
print("\n" + "="*70)
print("2. OPTIMAL STREAK LENGTH")
print("   Reversal rate and size by exact streak length")
print("="*70)

# Find streaks of EXACT length (not just >=)
def find_exact_streaks(condition_array, exact_len):
    """Find streaks of exactly N consecutive True values."""
    streaks = []
    current_len = 0
    for i in range(len(condition_array)):
        if condition_array[i]:
            current_len += 1
        else:
            if current_len == exact_len:
                streaks.append((i - 1, exact_len))
            current_len = 0
    if current_len == exact_len:
        streaks.append((len(condition_array) - 1, exact_len))
    return streaks

def find_min_streaks(condition_array, min_len):
    """Find streaks of >= N consecutive True values."""
    streaks = []
    current_len = 0
    for i in range(len(condition_array)):
        if condition_array[i]:
            current_len += 1
        else:
            if current_len >= min_len:
                streaks.append((i - 1, current_len))
            current_len = 0
    if current_len >= min_len:
        streaks.append((len(condition_array) - 1, current_len))
    return streaks

print(f"\n  GREEN streaks (exact length) → 1-bar reversal:")
print(f"  {'Len':>4} | {'Count':>6} | {'Rev%':>6} | {'AvgRev':>8} | {'AvgCont':>8} | {'EdgeR':>8}")
print(f"  {'-'*4}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
for slen in range(3, 9):
    streaks = find_exact_streaks(candle_green, slen)
    r = analyze_reversal(streaks, 'GREEN', [1])
    if r[1]['total'] >= 10:
        edge = r[1]['avg_rev'] * r[1]['rev_rate']/100 - r[1]['avg_cont'] * (100-r[1]['rev_rate'])/100
        print(f"  {slen:>4} | {r[1]['total']:>6} | {r[1]['rev_rate']:>5.1f}% | {r[1]['avg_rev']:>7.4f}% | {r[1]['avg_cont']:>7.4f}% | {edge:>+7.4f}%")

print(f"\n  RED streaks (exact length) → 1-bar reversal:")
print(f"  {'Len':>4} | {'Count':>6} | {'Rev%':>6} | {'AvgRev':>8} | {'AvgCont':>8} | {'EdgeR':>8}")
print(f"  {'-'*4}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
for slen in range(3, 9):
    streaks = find_exact_streaks(candle_red, slen)
    r = analyze_reversal(streaks, 'RED', [1])
    if r[1]['total'] >= 10:
        edge = r[1]['avg_rev'] * r[1]['rev_rate']/100 - r[1]['avg_cont'] * (100-r[1]['rev_rate'])/100
        print(f"  {slen:>4} | {r[1]['total']:>6} | {r[1]['rev_rate']:>5.1f}% | {r[1]['avg_rev']:>7.4f}% | {r[1]['avg_cont']:>7.4f}% | {edge:>+7.4f}%")

# Also: cumulative (>=N)
print(f"\n  GREEN streaks (>= length) → 1-bar reversal:")
for slen in range(3, 9):
    streaks = find_min_streaks(candle_green, slen)
    r = analyze_reversal(streaks, 'GREEN', [1])
    if r[1]['total'] >= 10:
        print(f"    >={slen}: {r[1]['rev_rate']:.1f}% ({r[1]['total']} samples)")

print(f"\n  RED streaks (>= length) → 1-bar reversal:")
for slen in range(3, 9):
    streaks = find_min_streaks(candle_red, slen)
    r = analyze_reversal(streaks, 'RED', [1])
    if r[1]['total'] >= 10:
        print(f"    >={slen}: {r[1]['rev_rate']:.1f}% ({r[1]['total']} samples)")


# ============================================================
# 3. REVERSAL MAGNITUDE AND DURATION
# ============================================================
print("\n" + "="*70)
print("3. REVERSAL MAGNITUDE AND DURATION")
print("   How big is the reversal? How long does it last?")
print("="*70)

# Use green streaks >= 3 as the main signal
green_3plus = find_min_streaks(candle_green, 3)
red_3plus = find_min_streaks(candle_red, 3)

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    r = analyze_reversal(streaks, direction, [1, 2, 4, 8, 16])
    print(f"\n  {label} ({len(streaks)} streaks):")
    print(f"  {'Bars Ahead':>10} | {'Rev%':>6} | {'AvgRev':>8} | {'AvgCont':>8} | {'N':>5}")
    print(f"  {'-'*10}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*5}")
    for ahead in [1, 2, 4, 8, 16]:
        d = r[ahead]
        print(f"  {ahead:>10} | {d['rev_rate']:>5.1f}% | {d['avg_rev']:>7.4f}% | {d['avg_cont']:>7.4f}% | {d['total']:>5}")

# Max favorable excursion for the reversal
print(f"\n  MFE analysis (max move in reversal direction within next N bars):")
for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label}:")
    for window in [4, 8, 16]:
        mfes = []
        for end_idx, slen in streaks:
            if end_idx + window >= n:
                continue
            if direction == 'GREEN':
                # Reversal = drop, MFE = max drop
                mfe = (closes[end_idx] - np.min(lows[end_idx+1:end_idx+1+window])) / closes[end_idx]
            else:
                # Reversal = rally, MFE = max rally
                mfe = (np.max(highs[end_idx+1:end_idx+1+window]) - closes[end_idx]) / closes[end_idx]
            mfes.append(mfe * 100)

        if mfes:
            print(f"    Next {window:>2} bars: mean MFE={np.mean(mfes):.3f}%, "
                  f"median={np.median(mfes):.3f}%, "
                  f"75th={np.percentile(mfes, 75):.3f}%, "
                  f"90th={np.percentile(mfes, 90):.3f}%")

# Max adverse excursion (how far does it go AGAINST the reversal before reversing)
print(f"\n  MAE analysis (max move AGAINST reversal within next N bars):")
for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label}:")
    for window in [4, 8, 16]:
        maes = []
        for end_idx, slen in streaks:
            if end_idx + window >= n:
                continue
            if direction == 'GREEN':
                # Reversal = short, MAE = max rally after entry (adverse)
                mae = (np.max(highs[end_idx+1:end_idx+1+window]) - closes[end_idx]) / closes[end_idx]
            else:
                # Reversal = long, MAE = max drop after entry (adverse)
                mae = (closes[end_idx] - np.min(lows[end_idx+1:end_idx+1+window])) / closes[end_idx]
            maes.append(mae * 100)

        if maes:
            print(f"    Next {window:>2} bars: mean MAE={np.mean(maes):.3f}%, "
                  f"median={np.median(maes):.3f}%, "
                  f"75th={np.percentile(maes, 75):.3f}%, "
                  f"90th={np.percentile(maes, 90):.3f}%")


# ============================================================
# 4. VOLATILITY CONTEXT
# ============================================================
print("\n" + "="*70)
print("4. VOLATILITY CONTEXT")
print("   Does the signal work better in certain volatility regimes?")
print("="*70)

atr_25 = np.nanpercentile(atr_pct, 25)
atr_50 = np.nanpercentile(atr_pct, 50)
atr_75 = np.nanpercentile(atr_pct, 75)

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label} by ATR regime (1-bar reversal):")
    for regime, lo, hi in [('Low (<25th)', 0, atr_25), ('Mid (25-75th)', atr_25, atr_75), ('High (>75th)', atr_75, 100)]:
        filtered = [(end_idx, slen) for end_idx, slen in streaks
                    if not np.isnan(atr_pct[end_idx]) and lo <= atr_pct[end_idx] < hi]
        r = analyze_reversal(filtered, direction, [1, 4])
        if r[1]['total'] >= 20:
            print(f"    {regime:<18}: 1-bar rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n), "
                  f"4-bar rev {r[4]['rev_rate']:.1f}% ({r[4]['total']}n)")

# Streak's own candle avg range vs ATR
print(f"\n  Streak intensity (avg candle range during streak vs ATR):")
for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label}:")
    streak_intensities = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        avg_cr = np.mean(candle_ranges[start:end_idx+1])
        a = atr[end_idx] if not np.isnan(atr[end_idx]) and atr[end_idx] > 0 else 1
        intensity = avg_cr / a
        streak_intensities.append((end_idx, slen, intensity))

    # Split by intensity
    intensities = [s[2] for s in streak_intensities]
    int_med = np.median(intensities)

    low_int = [(e, s) for e, s, i in streak_intensities if i < int_med]
    high_int = [(e, s) for e, s, i in streak_intensities if i >= int_med]

    r_low = analyze_reversal(low_int, direction, [1])
    r_high = analyze_reversal(high_int, direction, [1])
    print(f"    Low intensity (< median): rev {r_low[1]['rev_rate']:.1f}% ({r_low[1]['total']}n)")
    print(f"    High intensity (>= median): rev {r_high[1]['rev_rate']:.1f}% ({r_high[1]['total']}n)")


# ============================================================
# 5. TIME-OF-DAY INTERACTION
# ============================================================
print("\n" + "="*70)
print("5. TIME-OF-DAY INTERACTION")
print("   Does the signal work better at certain hours?")
print("="*70)

# Group hours into sessions
sessions = {
    'Asia (0-7 UTC)': range(0, 8),
    'London (8-12 UTC)': range(8, 13),
    'US (13-17 UTC)': range(13, 18),
    'Evening (18-23 UTC)': range(18, 24),
}

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label} by session:")
    for session_name, hour_range in sessions.items():
        filtered = [(end_idx, slen) for end_idx, slen in streaks
                    if hours[end_idx] in hour_range]
        r = analyze_reversal(filtered, direction, [1, 4])
        if r[1]['total'] >= 20:
            print(f"    {session_name:<22}: 1-bar rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n), "
                  f"4-bar rev {r[4]['rev_rate']:.1f}% ({r[4]['total']}n)")


# ============================================================
# 6. STREAK CANDLE CHARACTERISTICS
# ============================================================
print("\n" + "="*70)
print("6. STREAK CHARACTERISTICS")
print("   Total move size, acceleration, body ratios")
print("="*70)

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label}:")

    # Total cumulative move during the streak
    total_moves = []
    accelerating = []  # last candle bigger than first
    decelerating = []

    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        total_move = abs(closes[end_idx] - opens[start]) / opens[start] * 100
        total_moves.append(total_move)

        first_range = candle_ranges[start]
        last_range = candle_ranges[end_idx]
        if last_range > first_range * 1.2:
            accelerating.append((end_idx, slen))
        elif last_range < first_range * 0.8:
            decelerating.append((end_idx, slen))

    print(f"    Total move during streak:")
    print(f"      Mean: {np.mean(total_moves):.3f}%, Median: {np.median(total_moves):.3f}%, "
          f"90th: {np.percentile(total_moves, 90):.3f}%")

    # Reversal rate for accelerating vs decelerating
    r_acc = analyze_reversal(accelerating, direction, [1])
    r_dec = analyze_reversal(decelerating, direction, [1])
    print(f"    Accelerating (last candle > 1.2x first): rev {r_acc[1]['rev_rate']:.1f}% ({r_acc[1]['total']}n)")
    print(f"    Decelerating (last candle < 0.8x first): rev {r_dec[1]['rev_rate']:.1f}% ({r_dec[1]['total']}n)")

    # Cumulative move size buckets
    print(f"    By total move size:")
    for lo, hi in [(0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 2.0), (2.0, 100)]:
        filtered = [(end_idx, slen) for (end_idx, slen), tm
                    in zip(streaks, total_moves) if lo <= tm < hi]
        r = analyze_reversal(filtered, direction, [1])
        if r[1]['total'] >= 15:
            print(f"      {lo:.1f}-{hi:.1f}%: rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n)")


# ============================================================
# 7. VOLUME DURING STREAKS
# ============================================================
print("\n" + "="*70)
print("7. VOLUME DURING STREAKS")
print("   Does volume confirm or deny the streak?")
print("="*70)

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label}:")
    vol_ratios = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        if start < 20:
            continue
        streak_vol = np.mean(volumes[start:end_idx+1])
        prior_vol = np.mean(volumes[start-20:start])
        if prior_vol > 0:
            vol_ratios.append((end_idx, slen, streak_vol / prior_vol))

    if vol_ratios:
        med_vol = np.median([v[2] for v in vol_ratios])
        low_vol = [(e, s) for e, s, v in vol_ratios if v < med_vol]
        high_vol = [(e, s) for e, s, v in vol_ratios if v >= med_vol]

        r_low = analyze_reversal(low_vol, direction, [1])
        r_high = analyze_reversal(high_vol, direction, [1])
        print(f"    Low volume (< median ratio): rev {r_low[1]['rev_rate']:.1f}% ({r_low[1]['total']}n)")
        print(f"    High volume (>= median):     rev {r_high[1]['rev_rate']:.1f}% ({r_high[1]['total']}n)")

    # Volume trend during streak (increasing vs decreasing)
    vol_increasing = []
    vol_decreasing = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        if slen < 3:
            continue
        first_half_vol = np.mean(volumes[start:start + slen//2])
        second_half_vol = np.mean(volumes[start + slen//2:end_idx+1])
        if first_half_vol > 0:
            if second_half_vol > first_half_vol * 1.1:
                vol_increasing.append((end_idx, slen))
            elif second_half_vol < first_half_vol * 0.9:
                vol_decreasing.append((end_idx, slen))

    r_inc = analyze_reversal(vol_increasing, direction, [1])
    r_dec = analyze_reversal(vol_decreasing, direction, [1])
    if r_inc[1]['total'] >= 20:
        print(f"    Volume increasing during streak: rev {r_inc[1]['rev_rate']:.1f}% ({r_inc[1]['total']}n)")
    if r_dec[1]['total'] >= 20:
        print(f"    Volume decreasing during streak: rev {r_dec[1]['rev_rate']:.1f}% ({r_dec[1]['total']}n)")


# ============================================================
# 8. FALSE SIGNAL ANALYSIS
# ============================================================
print("\n" + "="*70)
print("8. FALSE SIGNAL ANALYSIS")
print("   What's different about streaks that DON'T reverse?")
print("="*70)

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label}:")
    reversed_streaks = []
    continued_streaks = []

    for end_idx, slen in streaks:
        if end_idx + 1 >= n:
            continue
        next_ret = (closes[end_idx + 1] - closes[end_idx]) / closes[end_idx]

        if direction == 'GREEN':
            did_reverse = next_ret < 0
        else:
            did_reverse = next_ret > 0

        start = end_idx - slen + 1
        total_move = abs(closes[end_idx] - opens[start]) / opens[start] * 100
        avg_body = np.mean(body_ratio[start:end_idx+1])
        streak_atr = atr_pct[end_idx] if not np.isnan(atr_pct[end_idx]) else 0
        streak_vol = np.mean(volumes[start:end_idx+1])
        prior_vol = np.mean(volumes[max(0,start-20):start]) if start >= 20 else streak_vol

        record = {
            'slen': slen, 'total_move': total_move,
            'avg_body': avg_body, 'atr': streak_atr,
            'vol_ratio': streak_vol / prior_vol if prior_vol > 0 else 1,
            'hour': hours[end_idx],
        }

        if did_reverse:
            reversed_streaks.append(record)
        else:
            continued_streaks.append(record)

    if reversed_streaks and continued_streaks:
        rev_df = pd.DataFrame(reversed_streaks)
        cont_df = pd.DataFrame(continued_streaks)

        print(f"    {'Property':<20} {'Reversed':>12} {'Continued':>12} {'Delta':>10}")
        print(f"    {'-'*20} {'-'*12} {'-'*12} {'-'*10}")
        for col in ['slen', 'total_move', 'avg_body', 'atr', 'vol_ratio']:
            r_mean = rev_df[col].mean()
            c_mean = cont_df[col].mean()
            print(f"    {col:<20} {r_mean:>12.4f} {c_mean:>12.4f} {r_mean - c_mean:>+10.4f}")


# ============================================================
# 9. MONTHLY STABILITY
# ============================================================
print("\n" + "="*70)
print("9. MONTHLY STABILITY")
print("   Is the edge consistent across months?")
print("="*70)

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label}:")
    print(f"    {'Month':>6} | {'N':>4} | {'1-bar Rev%':>10}")
    print(f"    {'-'*6}-+-{'-'*4}-+-{'-'*10}")

    # Group by month
    month_data = {}
    for end_idx, slen in streaks:
        if end_idx + 1 >= n:
            continue
        m = months[end_idx]
        y = pd.to_datetime(timestamps[end_idx]).year
        key = f"{y}-{m:02d}"
        if key not in month_data:
            month_data[key] = []
        next_ret = (closes[end_idx + 1] - closes[end_idx]) / closes[end_idx]
        if direction == 'GREEN':
            reversed = next_ret < 0
        else:
            reversed = next_ret > 0
        month_data[key].append(reversed)

    for key in sorted(month_data.keys()):
        vals = month_data[key]
        if len(vals) >= 5:
            rev_rate = np.mean(vals) * 100
            print(f"    {key:>6} | {len(vals):>4} | {rev_rate:>9.1f}%")


# ============================================================
# 10. TRAIN/TEST CONSISTENCY
# ============================================================
print("\n" + "="*70)
print("10. TRAIN/TEST CONSISTENCY")
print("="*70)

for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    train_s = [(e, s) for e, s in streaks if e < mid]
    test_s = [(e, s) for e, s in streaks if e >= mid]

    r_train = analyze_reversal(train_s, direction, [1, 4, 8])
    r_test = analyze_reversal(test_s, direction, [1, 4, 8])

    print(f"\n  {label}:")
    print(f"    {'Bars':>6} | {'Train Rev%':>10} ({'N':>4}) | {'Test Rev%':>10} ({'N':>4}) | {'Diff':>6}")
    print(f"    {'-'*6}-+-{'-'*10}-{'-'*7}-+-{'-'*10}-{'-'*7}-+-{'-'*6}")
    for ahead in [1, 4, 8]:
        tr = r_train[ahead]
        te = r_test[ahead]
        diff = te['rev_rate'] - tr['rev_rate']
        print(f"    {ahead:>6} | {tr['rev_rate']:>9.1f}% ({tr['total']:>4}) | {te['rev_rate']:>9.1f}% ({te['total']:>4}) | {diff:>+5.1f}%")


# ============================================================
# 11. GREEN VS RED ASYMMETRY
# ============================================================
print("\n" + "="*70)
print("11. GREEN VS RED ASYMMETRY DEEP DIVE")
print("="*70)

# Market regime context: is BTC trending up or down during each streak?
print(f"\n  Market context when streaks occur:")
for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    uptrend_streaks = []
    downtrend_streaks = []
    flat_streaks = []

    for end_idx, slen in streaks:
        # 50-bar lookback trend
        if end_idx < 50:
            continue
        trend_50 = (closes[end_idx] - closes[end_idx - 50]) / closes[end_idx - 50] * 100
        if trend_50 > 1:
            uptrend_streaks.append((end_idx, slen))
        elif trend_50 < -1:
            downtrend_streaks.append((end_idx, slen))
        else:
            flat_streaks.append((end_idx, slen))

    r_up = analyze_reversal(uptrend_streaks, direction, [1])
    r_dn = analyze_reversal(downtrend_streaks, direction, [1])
    r_fl = analyze_reversal(flat_streaks, direction, [1])

    print(f"\n  {label}:")
    if r_up[1]['total'] >= 20:
        print(f"    In uptrend:   rev {r_up[1]['rev_rate']:.1f}% ({r_up[1]['total']}n)")
    if r_dn[1]['total'] >= 20:
        print(f"    In downtrend: rev {r_dn[1]['rev_rate']:.1f}% ({r_dn[1]['total']}n)")
    if r_fl[1]['total'] >= 20:
        print(f"    In flat:      rev {r_fl[1]['rev_rate']:.1f}% ({r_fl[1]['total']}n)")


# ============================================================
# 12. COMBINED SIGNALS
# ============================================================
print("\n" + "="*70)
print("12. COMBINED SIGNALS")
print("   Streak + additional conditions")
print("="*70)

# Combine streak with: ATR regime, volume, body ratio, session
for label, streaks, direction in [('GREEN 3+', green_3plus, 'GREEN'), ('RED 3+', red_3plus, 'RED')]:
    print(f"\n  {label} + conditions:")

    # High ATR + streak
    high_atr = [(e, s) for e, s in streaks if not np.isnan(atr_pct[e]) and atr_pct[e] > atr_75]
    r = analyze_reversal(high_atr, direction, [1])
    if r[1]['total'] >= 20:
        print(f"    + High ATR (>75th):         rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # Low ATR + streak
    low_atr = [(e, s) for e, s in streaks if not np.isnan(atr_pct[e]) and atr_pct[e] < atr_25]
    r = analyze_reversal(low_atr, direction, [1])
    if r[1]['total'] >= 20:
        print(f"    + Low ATR (<25th):          rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # High volume streak
    high_vol_s = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        if start < 20:
            continue
        streak_vol = np.mean(volumes[start:end_idx+1])
        prior_vol = np.mean(volumes[start-20:start])
        if prior_vol > 0 and streak_vol / prior_vol > 1.3:
            high_vol_s.append((end_idx, slen))
    r = analyze_reversal(high_vol_s, direction, [1])
    if r[1]['total'] >= 20:
        print(f"    + High vol (>1.3x prior):   rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # Large total move
    large_move = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        total_move = abs(closes[end_idx] - opens[start]) / opens[start] * 100
        if total_move > 0.6:
            large_move.append((end_idx, slen))
    r = analyze_reversal(large_move, direction, [1])
    if r[1]['total'] >= 20:
        print(f"    + Large move (>0.6%):       rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # Decelerating (exhaustion)
    decel = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        if slen < 3:
            continue
        if candle_ranges[end_idx] < candle_ranges[start] * 0.8:
            decel.append((end_idx, slen))
    r = analyze_reversal(decel, direction, [1])
    if r[1]['total'] >= 20:
        print(f"    + Decelerating candles:     rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # US session
    us_session = [(e, s) for e, s in streaks if 13 <= hours[e] <= 17]
    r = analyze_reversal(us_session, direction, [1])
    if r[1]['total'] >= 20:
        print(f"    + US session (13-17 UTC):   rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # Combination: High ATR + large move
    combo = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        total_move = abs(closes[end_idx] - opens[start]) / opens[start] * 100
        if (not np.isnan(atr_pct[end_idx]) and atr_pct[end_idx] > atr_75 and total_move > 0.6):
            combo.append((end_idx, slen))
    r = analyze_reversal(combo, direction, [1, 4])
    if r[1]['total'] >= 15:
        print(f"    + High ATR + large move:    rev {r[1]['rev_rate']:.1f}% 1b, {r[4]['rev_rate']:.1f}% 4b ({r[1]['total']}n)")

    # Combination: High ATR + decelerating
    combo2 = []
    for end_idx, slen in streaks:
        start = end_idx - slen + 1
        if slen < 3:
            continue
        if (not np.isnan(atr_pct[end_idx]) and atr_pct[end_idx] > atr_75 and
            candle_ranges[end_idx] < candle_ranges[start] * 0.8):
            combo2.append((end_idx, slen))
    r = analyze_reversal(combo2, direction, [1, 4])
    if r[1]['total'] >= 15:
        print(f"    + High ATR + deceleration:  rev {r[1]['rev_rate']:.1f}% 1b, {r[4]['rev_rate']:.1f}% 4b ({r[1]['total']}n)")


print("\n" + "="*70)
print("DEEP EXPLORATION COMPLETE")
print("="*70)
