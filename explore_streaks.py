"""
Deep exploration of consecutive candle streak reversals on BTC/USDT 15m.

CORRECT METHOD: At each bar i, check if the PRECEDING N bars were all green/red.
Then measure what bar i does. This avoids the streak-ending tautology.

No strategy logic — pure data gathering.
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
candle_green = closes > opens
candle_red = closes < opens
candle_up = np.zeros(n, dtype=bool)
candle_down = np.zeros(n, dtype=bool)
candle_up[1:] = closes[1:] > closes[:-1]
candle_down[1:] = closes[1:] < closes[:-1]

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

mid = n // 2
atr_25 = np.nanpercentile(atr_pct, 25)
atr_50 = np.nanpercentile(atr_pct, 50)
atr_75 = np.nanpercentile(atr_pct, 75)


def get_signal_bars(condition_array, streak_len):
    """Find all bars where the preceding streak_len bars satisfy condition.

    Returns indices of the SIGNAL BAR (the bar AFTER the streak), NOT the streak end.
    This is the bar where we would act.
    """
    indices = []
    for i in range(streak_len, n):
        if all(condition_array[i - j] for j in range(1, streak_len + 1)):
            indices.append(i)
    return np.array(indices)


def measure_outcomes(signal_indices, reversal_direction, bars_ahead_list=[1, 2, 4, 8, 16]):
    """For each signal bar, measure future returns.

    reversal_direction: 'down' (after green streak, expect drop) or 'up' (after red, expect rally)
    """
    results = {}
    for ahead in bars_ahead_list:
        reversals = 0
        continuations = 0
        rev_sizes = []
        cont_sizes = []

        for idx in signal_indices:
            if idx + ahead >= n:
                continue
            future_ret = (closes[idx + ahead] - closes[idx]) / closes[idx]

            if reversal_direction == 'down':
                if future_ret < 0:
                    reversals += 1
                    rev_sizes.append(abs(future_ret))
                else:
                    continuations += 1
                    cont_sizes.append(abs(future_ret))
            else:
                if future_ret > 0:
                    reversals += 1
                    rev_sizes.append(abs(future_ret))
                else:
                    continuations += 1
                    cont_sizes.append(abs(future_ret))

        total = reversals + continuations
        rev_rate = reversals / total * 100 if total > 0 else 0
        avg_rev = np.mean(rev_sizes) * 100 if rev_sizes else 0
        avg_cont = np.mean(cont_sizes) * 100 if cont_sizes else 0
        results[ahead] = {'total': total, 'rev_rate': rev_rate, 'avg_rev': avg_rev, 'avg_cont': avg_cont}
    return results


# ============================================================
# 1. STREAK DEFINITION SENSITIVITY
# ============================================================
print("="*70)
print("1. STREAK DEFINITION SENSITIVITY")
print("   At bar i, preceding 3 bars all same-direction → what does bar i do?")
print("="*70)

SL = 3  # streak length

# Definition A: green/red (close vs open)
green_signals = get_signal_bars(candle_green, SL)
red_signals = get_signal_bars(candle_red, SL)

# Definition B: up/down (close > prev close)
up_signals = get_signal_bars(candle_up, SL)
down_signals = get_signal_bars(candle_down, SL)

# Definition C: strong body green/red (body_ratio > 0.5)
strong_green = candle_green & (body_ratio > 0.5)
strong_red = candle_red & (body_ratio > 0.5)
sg_signals = get_signal_bars(strong_green, SL)
sr_signals = get_signal_bars(strong_red, SL)

print(f"\n  1-bar reversal rate (after 3 consecutive):")
print(f"  {'Definition':<35} {'After Bull':>12} {'After Bear':>12}")
print(f"  {'-'*35} {'-'*12} {'-'*12}")

for label, bull_idx, bear_idx, bull_dir, bear_dir in [
    ('A: green/red (close vs open)', green_signals, red_signals, 'down', 'up'),
    ('B: up/down (close vs prev close)', up_signals, down_signals, 'down', 'up'),
    ('C: strong body (>0.5 ratio)', sg_signals, sr_signals, 'down', 'up'),
]:
    bull_r = measure_outcomes(bull_idx, bull_dir, [1])
    bear_r = measure_outcomes(bear_idx, bear_dir, [1])
    print(f"  {label:<35} {bull_r[1]['rev_rate']:.1f}% ({bull_r[1]['total']:>4}n) {bear_r[1]['rev_rate']:.1f}% ({bear_r[1]['total']:>4}n)")


# ============================================================
# 2. OPTIMAL STREAK LENGTH
# ============================================================
print("\n" + "="*70)
print("2. OPTIMAL STREAK LENGTH")
print("   Varying the required streak length from 2 to 8")
print("="*70)

print(f"\n  GREEN streaks → next bar DOWN probability:")
print(f"  {'Len':>4} | {'Count':>6} | {'Rev%':>6} | {'AvgRev':>8} | {'AvgCont':>8} | {'Edge':>8}")
print(f"  {'-'*4}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
for sl in range(2, 9):
    signals = get_signal_bars(candle_green, sl)
    r = measure_outcomes(signals, 'down', [1])
    d = r[1]
    if d['total'] >= 20:
        edge = d['avg_rev'] * d['rev_rate']/100 - d['avg_cont'] * (100-d['rev_rate'])/100
        print(f"  {sl:>4} | {d['total']:>6} | {d['rev_rate']:>5.1f}% | {d['avg_rev']:>7.4f}% | {d['avg_cont']:>7.4f}% | {edge:>+7.4f}%")

print(f"\n  RED streaks → next bar UP probability:")
print(f"  {'Len':>4} | {'Count':>6} | {'Rev%':>6} | {'AvgRev':>8} | {'AvgCont':>8} | {'Edge':>8}")
print(f"  {'-'*4}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
for sl in range(2, 9):
    signals = get_signal_bars(candle_red, sl)
    r = measure_outcomes(signals, 'up', [1])
    d = r[1]
    if d['total'] >= 20:
        edge = d['avg_rev'] * d['rev_rate']/100 - d['avg_cont'] * (100-d['rev_rate'])/100
        print(f"  {sl:>4} | {d['total']:>6} | {d['rev_rate']:>5.1f}% | {d['avg_rev']:>7.4f}% | {d['avg_cont']:>7.4f}% | {edge:>+7.4f}%")


# ============================================================
# 3. REVERSAL MAGNITUDE AND DURATION
# ============================================================
print("\n" + "="*70)
print("3. REVERSAL MAGNITUDE AND DURATION")
print("   How far does the reversal go? How long does it last?")
print("="*70)

for label, signals, rev_dir in [('GREEN 3', green_signals, 'down'),
                                  ('GREEN 5', get_signal_bars(candle_green, 5), 'down'),
                                  ('RED 3', red_signals, 'up'),
                                  ('RED 5', get_signal_bars(candle_red, 5), 'up')]:
    r = measure_outcomes(signals, rev_dir, [1, 2, 4, 8, 16])
    print(f"\n  {label} ({len(signals)} signals):")
    print(f"  {'Bars Ahead':>10} | {'Rev%':>6} | {'AvgRev':>8} | {'AvgCont':>8} | {'N':>5}")
    print(f"  {'-'*10}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*5}")
    for ahead in [1, 2, 4, 8, 16]:
        d = r[ahead]
        print(f"  {ahead:>10} | {d['rev_rate']:>5.1f}% | {d['avg_rev']:>7.4f}% | {d['avg_cont']:>7.4f}% | {d['total']:>5}")


# MFE and MAE
print(f"\n  MFE (max favorable excursion in reversal direction):")
for label, signals, rev_dir in [('GREEN 3', green_signals, 'down'), ('RED 3', red_signals, 'up')]:
    print(f"\n  {label}:")
    for window in [1, 2, 4, 8, 16]:
        mfes = []
        for idx in signals:
            if idx + window >= n:
                continue
            if rev_dir == 'down':
                mfe = (closes[idx] - np.min(lows[idx:idx+window+1])) / closes[idx]
            else:
                mfe = (np.max(highs[idx:idx+window+1]) - closes[idx]) / closes[idx]
            mfes.append(mfe * 100)
        if mfes:
            print(f"    Next {window:>2}b: mean={np.mean(mfes):.3f}%, med={np.median(mfes):.3f}%, "
                  f"75th={np.percentile(mfes, 75):.3f}%, 90th={np.percentile(mfes, 90):.3f}%")

print(f"\n  MAE (max adverse excursion — how far it goes AGAINST you first):")
for label, signals, rev_dir in [('GREEN 3', green_signals, 'down'), ('RED 3', red_signals, 'up')]:
    print(f"\n  {label}:")
    for window in [1, 2, 4, 8, 16]:
        maes = []
        for idx in signals:
            if idx + window >= n:
                continue
            if rev_dir == 'down':
                mae = (np.max(highs[idx:idx+window+1]) - closes[idx]) / closes[idx]
            else:
                mae = (closes[idx] - np.min(lows[idx:idx+window+1])) / closes[idx]
            maes.append(mae * 100)
        if maes:
            print(f"    Next {window:>2}b: mean={np.mean(maes):.3f}%, med={np.median(maes):.3f}%, "
                  f"75th={np.percentile(maes, 75):.3f}%, 90th={np.percentile(maes, 90):.3f}%")


# ============================================================
# 4. VOLATILITY CONTEXT
# ============================================================
print("\n" + "="*70)
print("4. VOLATILITY CONTEXT")
print("="*70)

for label, signals, rev_dir in [('GREEN 3', green_signals, 'down'), ('RED 3', red_signals, 'up')]:
    print(f"\n  {label} by ATR regime:")
    for regime, lo, hi in [('Low (<25th)', 0, atr_25), ('Mid (25-75th)', atr_25, atr_75), ('High (>75th)', atr_75, 100)]:
        filtered = signals[np.array([not np.isnan(atr_pct[i]) and lo <= atr_pct[i] < hi for i in signals])]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 30:
            print(f"    {regime:<18}: 1b rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n), 4b rev {r[4]['rev_rate']:.1f}%")


# ============================================================
# 5. TIME-OF-DAY INTERACTION
# ============================================================
print("\n" + "="*70)
print("5. TIME-OF-DAY")
print("="*70)

sessions = {
    'Asia (0-7 UTC)': range(0, 8),
    'London (8-12 UTC)': range(8, 13),
    'US (13-17 UTC)': range(13, 18),
    'Evening (18-23 UTC)': range(18, 24),
}

for label, signals, rev_dir in [('GREEN 3', green_signals, 'down'), ('RED 3', red_signals, 'up')]:
    print(f"\n  {label} by session:")
    for session_name, hour_range in sessions.items():
        filtered = signals[np.array([hours[i] in hour_range for i in signals])]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 30:
            print(f"    {session_name:<22}: 1b rev {r[1]['rev_rate']:.1f}% ({r[1]['total']}n), 4b rev {r[4]['rev_rate']:.1f}%")


# ============================================================
# 6. STREAK CHARACTERISTICS
# ============================================================
print("\n" + "="*70)
print("6. STREAK CHARACTERISTICS")
print("   Total move, acceleration, body ratio of preceding streak")
print("="*70)

for label, signals, streak_len, condition, rev_dir in [
    ('GREEN 3', green_signals, 3, candle_green, 'down'),
    ('RED 3', red_signals, 3, candle_red, 'up'),
]:
    print(f"\n  {label}:")

    # Compute streak properties for each signal
    total_moves = []
    for idx in signals:
        start = idx - streak_len
        move = abs(closes[idx-1] - opens[start]) / opens[start] * 100
        total_moves.append(move)
    total_moves = np.array(total_moves)

    print(f"    Preceding streak total move: mean={np.mean(total_moves):.3f}%, "
          f"med={np.median(total_moves):.3f}%, 90th={np.percentile(total_moves, 90):.3f}%")

    # By total move size
    print(f"\n    By streak total move:")
    for lo, hi in [(0, 0.2), (0.2, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 2.0), (2.0, 100)]:
        mask = (total_moves >= lo) & (total_moves < hi)
        filtered = signals[mask]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 20:
            print(f"      {lo:.1f}-{hi:.1f}%: 1b rev {r[1]['rev_rate']:.1f}%, 4b rev {r[4]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # Acceleration: is the last candle of the streak bigger or smaller than the first?
    accel_ratios = []
    for idx in signals:
        first_range = candle_ranges[idx - streak_len]
        last_range = candle_ranges[idx - 1]
        if first_range > 0:
            accel_ratios.append(last_range / first_range)
        else:
            accel_ratios.append(1.0)
    accel_ratios = np.array(accel_ratios)

    print(f"\n    By acceleration (last candle / first candle range):")
    for lo, hi in [(0, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 2.0), (2.0, 100)]:
        mask = (accel_ratios >= lo) & (accel_ratios < hi)
        filtered = signals[mask]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 20:
            label2 = f"{lo:.1f}-{hi:.1f}x"
            print(f"      {label2:<10}: 1b rev {r[1]['rev_rate']:.1f}%, 4b rev {r[4]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # Body ratio of streak candles
    avg_bodies = []
    for idx in signals:
        avg_br = np.mean(body_ratio[idx-streak_len:idx])
        avg_bodies.append(avg_br)
    avg_bodies = np.array(avg_bodies)

    print(f"\n    By avg body ratio of streak candles:")
    for lo, hi in [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)]:
        mask = (avg_bodies >= lo) & (avg_bodies < hi)
        filtered = signals[mask]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 20:
            print(f"      {lo:.1f}-{hi:.1f}: 1b rev {r[1]['rev_rate']:.1f}%, 4b rev {r[4]['rev_rate']:.1f}% ({r[1]['total']}n)")


# ============================================================
# 7. VOLUME ANALYSIS
# ============================================================
print("\n" + "="*70)
print("7. VOLUME DURING STREAK")
print("="*70)

for label, signals, streak_len, rev_dir in [
    ('GREEN 3', green_signals, 3, 'down'),
    ('RED 3', red_signals, 3, 'up'),
]:
    print(f"\n  {label}:")
    vol_ratios = []
    for idx in signals:
        start = idx - streak_len
        if start < 20:
            vol_ratios.append(1.0)
            continue
        streak_vol = np.mean(volumes[start:idx])
        prior_vol = np.mean(volumes[start-20:start])
        vol_ratios.append(streak_vol / prior_vol if prior_vol > 0 else 1.0)
    vol_ratios = np.array(vol_ratios)

    print(f"    By volume ratio (streak vol / prior 20-bar vol):")
    for lo, hi in [(0, 0.7), (0.7, 1.0), (1.0, 1.3), (1.3, 2.0), (2.0, 100)]:
        mask = (vol_ratios >= lo) & (vol_ratios < hi)
        filtered = signals[mask]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 20:
            print(f"      {lo:.1f}-{hi:.1f}x: 1b rev {r[1]['rev_rate']:.1f}%, 4b rev {r[4]['rev_rate']:.1f}% ({r[1]['total']}n)")


# ============================================================
# 8. FALSE SIGNAL ANALYSIS
# ============================================================
print("\n" + "="*70)
print("8. FALSE SIGNAL CHARACTERISTICS")
print("   What's different when the streak CONTINUES instead of reversing?")
print("="*70)

for label, signals, streak_len, rev_dir in [
    ('GREEN 3', green_signals, 3, 'down'),
    ('RED 3', red_signals, 3, 'up'),
]:
    print(f"\n  {label}:")
    records = []
    for idx in signals:
        if idx + 1 >= n:
            continue
        start = idx - streak_len
        next_ret = (closes[idx + 1] - closes[idx]) / closes[idx]
        if rev_dir == 'down':
            reversed = next_ret < 0
        else:
            reversed = next_ret > 0

        streak_move = abs(closes[idx-1] - opens[start]) / opens[start] * 100
        avg_br = np.mean(body_ratio[start:idx])
        streak_atr = atr_pct[idx] if not np.isnan(atr_pct[idx]) else 0
        sv = np.mean(volumes[start:idx])
        pv = np.mean(volumes[max(0,start-20):start]) if start >= 20 else sv
        vr = sv / pv if pv > 0 else 1.0
        accel = candle_ranges[idx-1] / candle_ranges[start] if candle_ranges[start] > 0 else 1.0

        # Signal bar itself
        signal_body = body_ratio[idx]
        signal_green = candle_green[idx]

        records.append({
            'reversed': reversed,
            'streak_move': streak_move,
            'avg_body_ratio': avg_br,
            'atr_pct': streak_atr,
            'vol_ratio': vr,
            'accel': accel,
            'signal_body': signal_body,
            'signal_same_dir': signal_green if rev_dir == 'down' else not signal_green,
        })

    rdf = pd.DataFrame(records)
    rev = rdf[rdf['reversed']]
    cont = rdf[~rdf['reversed']]

    print(f"    Reversed: {len(rev)}, Continued: {len(cont)}")
    print(f"\n    {'Property':<20} {'Reversed':>12} {'Continued':>12} {'Delta':>10}")
    print(f"    {'-'*20} {'-'*12} {'-'*12} {'-'*10}")
    for col in ['streak_move', 'avg_body_ratio', 'atr_pct', 'vol_ratio', 'accel', 'signal_body']:
        r_mean = rev[col].mean()
        c_mean = cont[col].mean()
        print(f"    {col:<20} {r_mean:>12.4f} {c_mean:>12.4f} {r_mean - c_mean:>+10.4f}")

    # Signal bar direction
    r_same = rev['signal_same_dir'].mean() * 100
    c_same = cont['signal_same_dir'].mean() * 100
    print(f"    {'signal_same_dir':<20} {r_same:>11.1f}% {c_same:>11.1f}% {r_same - c_same:>+9.1f}%")


# ============================================================
# 9. MONTHLY STABILITY
# ============================================================
print("\n" + "="*70)
print("9. MONTHLY STABILITY")
print("="*70)

for label, signals, rev_dir in [('GREEN 3', green_signals, 'down'), ('RED 3', red_signals, 'up')]:
    print(f"\n  {label} (1-bar reversal by month):")
    print(f"    {'Month':>8} | {'N':>5} | {'Rev%':>6}")
    print(f"    {'-'*8}-+-{'-'*5}-+-{'-'*6}")

    month_groups = {}
    for idx in signals:
        if idx + 1 >= n:
            continue
        ts = pd.to_datetime(timestamps[idx])
        key = f"{ts.year}-{ts.month:02d}"
        next_ret = (closes[idx + 1] - closes[idx]) / closes[idx]
        if rev_dir == 'down':
            rev = next_ret < 0
        else:
            rev = next_ret > 0
        month_groups.setdefault(key, []).append(rev)

    for key in sorted(month_groups.keys()):
        vals = month_groups[key]
        if len(vals) >= 10:
            print(f"    {key:>8} | {len(vals):>5} | {np.mean(vals)*100:>5.1f}%")


# ============================================================
# 10. TRAIN/TEST CONSISTENCY
# ============================================================
print("\n" + "="*70)
print("10. TRAIN/TEST CONSISTENCY")
print("="*70)

for label, signals, rev_dir in [
    ('GREEN 3', green_signals, 'down'),
    ('GREEN 5', get_signal_bars(candle_green, 5), 'down'),
    ('RED 3', red_signals, 'up'),
    ('RED 5', get_signal_bars(candle_red, 5), 'up'),
]:
    train_s = signals[signals < mid]
    test_s = signals[signals >= mid]

    r_train = measure_outcomes(train_s, rev_dir, [1, 4, 8])
    r_test = measure_outcomes(test_s, rev_dir, [1, 4, 8])

    print(f"\n  {label}:")
    print(f"    {'Ahead':>6} | {'Train':>10} ({'N':>5}) | {'Test':>10} ({'N':>5}) | {'Diff':>6}")
    print(f"    {'-'*6}-+-{'-'*10}-{'-'*8}-+-{'-'*10}-{'-'*8}-+-{'-'*6}")
    for ahead in [1, 4, 8]:
        tr = r_train[ahead]
        te = r_test[ahead]
        diff = te['rev_rate'] - tr['rev_rate']
        print(f"    {ahead:>6} | {tr['rev_rate']:>9.1f}% ({tr['total']:>5}) | {te['rev_rate']:>9.1f}% ({te['total']:>5}) | {diff:>+5.1f}%")


# ============================================================
# 11. ASYMMETRY: GREEN vs RED
# ============================================================
print("\n" + "="*70)
print("11. GREEN VS RED ASYMMETRY")
print("="*70)

# In different market regimes (50-bar trend)
for label, signals, streak_len, rev_dir in [
    ('GREEN 3', green_signals, 3, 'down'),
    ('RED 3', red_signals, 3, 'up'),
]:
    print(f"\n  {label} by 50-bar trend:")
    trends = []
    for idx in signals:
        if idx < 50:
            trends.append(0)
            continue
        trends.append((closes[idx] - closes[idx-50]) / closes[idx-50] * 100)
    trends = np.array(trends)

    for regime, lo, hi in [('Strong down (<-3%)', -100, -3), ('Mild down (-3 to -1%)', -3, -1),
                            ('Flat (-1 to 1%)', -1, 1), ('Mild up (1 to 3%)', 1, 3),
                            ('Strong up (>3%)', 3, 100)]:
        mask = (trends >= lo) & (trends < hi)
        filtered = signals[mask]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 20:
            print(f"    {regime:<25}: 1b rev {r[1]['rev_rate']:.1f}%, 4b rev {r[4]['rev_rate']:.1f}% ({r[1]['total']}n)")


# ============================================================
# 12. COMBINED BEST CONDITIONS
# ============================================================
print("\n" + "="*70)
print("12. COMBINED CONDITIONS")
print("   Stacking multiple favorable conditions")
print("="*70)

for label, signals, streak_len, rev_dir in [
    ('GREEN 3', green_signals, 3, 'down'),
    ('RED 3', red_signals, 3, 'up'),
]:
    print(f"\n  {label}:")

    # Compute features for all signals
    features = {}
    for feat_name, feat_fn in [
        ('high_atr', lambda i: not np.isnan(atr_pct[i]) and atr_pct[i] > atr_75),
        ('low_atr', lambda i: not np.isnan(atr_pct[i]) and atr_pct[i] < atr_25),
        ('large_move', lambda i: abs(closes[i-1] - opens[i-streak_len]) / opens[i-streak_len] > 0.006),
        ('small_move', lambda i: abs(closes[i-1] - opens[i-streak_len]) / opens[i-streak_len] < 0.003),
        ('high_vol', lambda i: i >= streak_len + 20 and np.mean(volumes[i-streak_len:i]) / np.mean(volumes[i-streak_len-20:i-streak_len]) > 1.3 if np.mean(volumes[i-streak_len-20:i-streak_len]) > 0 else False),
        ('us_session', lambda i: 13 <= hours[i] <= 17),
        ('asia_session', lambda i: 0 <= hours[i] <= 7),
        ('decelerating', lambda i: candle_ranges[i-1] < candle_ranges[i-streak_len] * 0.7 if candle_ranges[i-streak_len] > 0 else False),
        ('accelerating', lambda i: candle_ranges[i-1] > candle_ranges[i-streak_len] * 1.5 if candle_ranges[i-streak_len] > 0 else False),
    ]:
        mask = np.array([feat_fn(i) for i in signals])
        features[feat_name] = mask

    # Single conditions
    print(f"    Single conditions:")
    for feat_name, mask in features.items():
        filtered = signals[mask]
        r = measure_outcomes(filtered, rev_dir, [1, 4])
        if r[1]['total'] >= 20:
            print(f"      + {feat_name:<20}: 1b rev {r[1]['rev_rate']:.1f}%, 4b rev {r[4]['rev_rate']:.1f}% ({r[1]['total']}n)")

    # Best pairs
    print(f"\n    Best pairs:")
    feat_names = list(features.keys())
    pairs_results = []
    for i_f in range(len(feat_names)):
        for j_f in range(i_f + 1, len(feat_names)):
            combined = features[feat_names[i_f]] & features[feat_names[j_f]]
            filtered = signals[combined]
            r = measure_outcomes(filtered, rev_dir, [1, 4])
            if r[1]['total'] >= 20:
                pairs_results.append((feat_names[i_f], feat_names[j_f], r[1]['rev_rate'], r[4]['rev_rate'], r[1]['total']))

    pairs_results.sort(key=lambda x: -x[2])
    for f1, f2, rev1, rev4, cnt in pairs_results[:10]:
        print(f"      {f1} + {f2}: 1b rev {rev1:.1f}%, 4b rev {rev4:.1f}% ({cnt}n)")


print("\n" + "="*70)
print("DEEP EXPLORATION COMPLETE")
print("="*70)
