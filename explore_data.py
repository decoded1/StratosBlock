"""
Phase 1: Raw Data Exploration — BTC/USDT 15m

Understand the market's behavior BEFORE designing any strategy.
Questions:
  1. Return distribution — what does "normal" look like?
  2. Big move frequency — how often do tradeable moves happen?
  3. What precedes big moves — consolidation? volatility? volume?
  4. Autocorrelation — do trends persist or mean-revert?
  5. Volatility regimes — calm vs chaotic periods
  6. Time-of-day patterns — are certain hours better?
  7. Train/test split stats — do patterns hold across both halves?
"""
import sys, os
import numpy as np
import pandas as pd
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.data_loader import load_data

filepath = "price_data/BTCUSDT_1m_20250203_20260202.feather"
df = load_data(filepath, timeframe='15min')
n = len(df)
days = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]).days

highs = df['high'].values
lows = df['low'].values
closes = df['close'].values
opens = df['open'].values
timestamps = df['timestamp'].values
volumes = df['volume'].values

# Train/test split at midpoint
mid = n // 2
train_mask = np.arange(n) < mid
test_mask = ~train_mask

print(f"Data: {n} bars, {days} days")
print(f"Train: bars 0-{mid-1} ({timestamps[0]} to {timestamps[mid-1]})")
print(f"Test:  bars {mid}-{n-1} ({timestamps[mid]} to {timestamps[-1]})")
print(f"Price range: ${closes.min():.0f} - ${closes.max():.0f}")

# ============================================================
# 1. RETURN DISTRIBUTION
# ============================================================
print("\n" + "="*70)
print("1. RETURN DISTRIBUTION (bar-to-bar)")
print("="*70)

returns = np.diff(closes) / closes[:-1]  # simple returns
abs_returns = np.abs(returns)

print(f"  Mean return:     {returns.mean()*100:+.4f}%")
print(f"  Std dev:         {returns.std()*100:.4f}%")
print(f"  Skewness:        {pd.Series(returns).skew():.3f}")
print(f"  Kurtosis:        {pd.Series(returns).kurtosis():.3f} (normal=0)")
print(f"  Mean |return|:   {abs_returns.mean()*100:.4f}%")

# Percentiles
pcts = [1, 5, 10, 25, 50, 75, 90, 95, 99]
print(f"\n  Return percentiles:")
for p in pcts:
    val = np.percentile(returns, p)
    print(f"    {p:>3}th: {val*100:+.4f}%")

# Candle range as % of price
candle_ranges = (highs - lows) / closes * 100
print(f"\n  Candle range (H-L as % of price):")
print(f"    Mean:   {candle_ranges.mean():.3f}%")
print(f"    Median: {np.median(candle_ranges):.3f}%")
print(f"    90th:   {np.percentile(candle_ranges, 90):.3f}%")
print(f"    99th:   {np.percentile(candle_ranges, 99):.3f}%")

# ============================================================
# 2. BIG MOVE FREQUENCY
# ============================================================
print("\n" + "="*70)
print("2. BIG MOVE FREQUENCY")
print("="*70)

# Multi-bar moves: max price change over rolling windows
windows = [4, 8, 16, 32, 48, 96]  # 1h, 2h, 4h, 8h, 12h, 24h
thresholds = [0.01, 0.02, 0.03, 0.05]

print(f"\n  Count of moves exceeding threshold (rally OR drop):")
print(f"  {'Window':>8} | " + " | ".join(f"{t:.0%}" for t in thresholds))
print(f"  {'-'*8}-+-" + "-+-".join("-"*6 for _ in thresholds))

for w in windows:
    hours = w * 15 / 60
    counts = []
    for thr in thresholds:
        rally_count = 0
        drop_count = 0
        for i in range(n - w):
            window_max = np.max(highs[i:i+w+1])
            window_min = np.min(lows[i:i+w+1])
            rally = (window_max - closes[i]) / closes[i]
            drop = (closes[i] - window_min) / closes[i]
            if rally >= thr:
                rally_count += 1
            if drop >= thr:
                drop_count += 1
        total = rally_count + drop_count
        per_day = total / days
        counts.append(f"{per_day:>5.1f}/d")
    label = f"{hours:.0f}h ({w}b)"
    print(f"  {label:>8} | " + " | ".join(counts))

# ============================================================
# 3. WHAT PRECEDES BIG MOVES?
# ============================================================
print("\n" + "="*70)
print("3. WHAT PRECEDES BIG MOVES?")
print("="*70)

# Define "big move" as 2%+ over 16 bars (4h)
# For each big move, measure what the preceding 16 bars looked like
W = 16
THRESHOLD = 0.02
LOOKBACK = 16

big_rallies = []
big_drops = []

for i in range(LOOKBACK, n - W):
    future_max = np.max(highs[i:i+W+1])
    future_min = np.min(lows[i:i+W+1])
    rally = (future_max - closes[i]) / closes[i]
    drop = (closes[i] - future_min) / closes[i]

    if rally >= THRESHOLD:
        big_rallies.append(i)
    if drop >= THRESHOLD:
        big_drops.append(i)

# Deduplicate (keep first in each cluster)
def dedup(indices, gap=8):
    if not indices:
        return []
    result = [indices[0]]
    for idx in indices[1:]:
        if idx - result[-1] >= gap:
            result.append(idx)
    return result

big_rallies = dedup(sorted(big_rallies))
big_drops = dedup(sorted(big_drops))
big_moves = [(i, 'RALLY') for i in big_rallies] + [(i, 'DROP') for i in big_drops]

print(f"  Big rallies (>={THRESHOLD:.0%} in {W} bars): {len(big_rallies)} events")
print(f"  Big drops   (>={THRESHOLD:.0%} in {W} bars): {len(big_drops)} events")

# For each big move, compute preceding metrics
def compute_preceding_metrics(bar_idx, lookback):
    start = max(0, bar_idx - lookback)
    window = slice(start, bar_idx + 1)

    # Volatility: average candle range
    avg_range = np.mean((highs[window] - lows[window]) / closes[window]) * 100

    # Consolidation: (highest - lowest) / avg_range
    price_range = (np.max(highs[window]) - np.min(lows[window])) / closes[bar_idx] * 100
    consolidation_ratio = price_range / (avg_range * lookback) if avg_range > 0 else 0

    # Volume: current vs average
    avg_vol = np.mean(volumes[window])
    recent_vol = np.mean(volumes[max(0, bar_idx-3):bar_idx+1])
    vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1

    # Trend: direction of preceding bars
    if bar_idx >= lookback:
        preceding_return = (closes[bar_idx] - closes[bar_idx - lookback]) / closes[bar_idx - lookback] * 100
    else:
        preceding_return = 0

    # Range compression: ratio of last 4 bars range vs lookback range
    recent_range = np.mean((highs[bar_idx-3:bar_idx+1] - lows[bar_idx-3:bar_idx+1]) / closes[bar_idx-3:bar_idx+1]) * 100
    range_compression = recent_range / avg_range if avg_range > 0 else 1

    return {
        'avg_range': avg_range,
        'price_range': price_range,
        'consolidation_ratio': consolidation_ratio,
        'vol_ratio': vol_ratio,
        'preceding_return': preceding_return,
        'range_compression': range_compression,
    }

# Compute for big moves vs random bars
big_move_metrics = [compute_preceding_metrics(i, LOOKBACK) for i, _ in big_moves]
random_indices = np.random.choice(range(LOOKBACK, n - W), size=min(len(big_moves) * 3, 3000), replace=False)
random_metrics = [compute_preceding_metrics(i, LOOKBACK) for i in random_indices]

print(f"\n  Preceding conditions (lookback={LOOKBACK} bars):")
print(f"  {'Metric':<25} {'Big Moves':>12} {'Random':>12} {'Ratio':>8}")
print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*8}")

for key in ['avg_range', 'price_range', 'consolidation_ratio', 'vol_ratio', 'preceding_return', 'range_compression']:
    bm_vals = [m[key] for m in big_move_metrics]
    rn_vals = [m[key] for m in random_metrics]
    bm_mean = np.mean(bm_vals)
    rn_mean = np.mean(rn_vals)
    ratio = bm_mean / rn_mean if rn_mean != 0 else 0
    print(f"  {key:<25} {bm_mean:>12.4f} {rn_mean:>12.4f} {ratio:>7.2f}x")

# ============================================================
# 4. AUTOCORRELATION — TREND PERSISTENCE
# ============================================================
print("\n" + "="*70)
print("4. AUTOCORRELATION — DO TRENDS PERSIST?")
print("="*70)

# Bar-to-bar return autocorrelation
ret_series = pd.Series(returns)
print(f"\n  Return autocorrelation (lag → correlation):")
for lag in [1, 2, 3, 4, 8, 16, 32]:
    ac = ret_series.autocorr(lag=lag)
    bar = "+" * int(abs(ac) * 50) if ac > 0 else "-" * int(abs(ac) * 50)
    print(f"    Lag {lag:>2}: {ac:+.4f}  {bar}")

# Directional persistence: if last N bars were up, what's P(next bar up)?
print(f"\n  Directional persistence (streak → P(continue)):")
for streak_len in [1, 2, 3, 4, 5]:
    continue_count = 0
    reverse_count = 0
    for i in range(streak_len, len(returns)):
        # Check if last streak_len bars all positive
        all_up = all(returns[i-j-1] > 0 for j in range(streak_len))
        all_down = all(returns[i-j-1] < 0 for j in range(streak_len))

        if all_up:
            if returns[i] > 0:
                continue_count += 1
            else:
                reverse_count += 1
        elif all_down:
            if returns[i] < 0:
                continue_count += 1
            else:
                reverse_count += 1

    total = continue_count + reverse_count
    if total > 0:
        pct = continue_count / total * 100
        print(f"    {streak_len} bars same dir → {pct:.1f}% continue ({total} samples)")

# Multi-bar momentum: if price moved X% in last N bars, what happens next?
print(f"\n  Momentum signal (past return → future return):")
for lookback_bars in [4, 8, 16]:
    for direction in ['up', 'down']:
        past_returns = []
        future_returns = []
        for i in range(lookback_bars, n - lookback_bars):
            past_ret = (closes[i] - closes[i - lookback_bars]) / closes[i - lookback_bars]
            future_ret = (closes[i + lookback_bars] - closes[i]) / closes[i]

            if direction == 'up' and past_ret > 0.01:
                past_returns.append(past_ret)
                future_returns.append(future_ret)
            elif direction == 'down' and past_ret < -0.01:
                past_returns.append(past_ret)
                future_returns.append(future_ret)

        if past_returns:
            avg_future = np.mean(future_returns) * 100
            win_rate = np.mean([1 if (r > 0 and direction == 'up') or (r < 0 and direction == 'down')
                               else 0 for r in future_returns]) * 100
            print(f"    {lookback_bars:>2}b {direction:>4} >1% ({len(past_returns):>4} cases) → next {lookback_bars}b: {avg_future:+.3f}%, same-dir WR: {win_rate:.1f}%")

# ============================================================
# 5. VOLATILITY REGIMES
# ============================================================
print("\n" + "="*70)
print("5. VOLATILITY REGIMES")
print("="*70)

# ATR-based regime detection
atr_period = 14
tr = np.maximum(highs - lows,
                np.maximum(np.abs(highs - np.roll(closes, 1)),
                           np.abs(lows - np.roll(closes, 1))))
tr[0] = highs[0] - lows[0]
atr = pd.Series(tr).rolling(atr_period).mean().values
atr_pct = atr / closes * 100

# Classify regimes by ATR percentile
atr_low = np.nanpercentile(atr_pct, 25)
atr_mid = np.nanpercentile(atr_pct, 75)

print(f"  ATR (% of price) distribution:")
print(f"    25th: {atr_low:.3f}%")
print(f"    50th: {np.nanpercentile(atr_pct, 50):.3f}%")
print(f"    75th: {atr_mid:.3f}%")

# For each regime, what's the average next-bar return?
print(f"\n  Regime behavior (next 16 bars):")
for label, lo, hi in [('Low vol', 0, atr_low), ('Mid vol', atr_low, atr_mid), ('High vol', atr_mid, 100)]:
    mask = (atr_pct >= lo) & (atr_pct < hi)
    indices = np.where(mask)[0]
    indices = indices[(indices >= atr_period) & (indices < n - 16)]

    if len(indices) < 50:
        continue

    future_moves = []
    for idx in indices:
        max_rally = (np.max(highs[idx:idx+17]) - closes[idx]) / closes[idx]
        max_drop = (closes[idx] - np.min(lows[idx:idx+17])) / closes[idx]
        future_moves.append((max_rally, max_drop))

    avg_rally = np.mean([m[0] for m in future_moves]) * 100
    avg_drop = np.mean([m[1] for m in future_moves]) * 100
    big_move_pct = np.mean([1 if m[0] >= 0.02 or m[1] >= 0.02 else 0 for m in future_moves]) * 100

    print(f"    {label:<10} ({len(indices):>5} bars): avg rally {avg_rally:.2f}%, avg drop {avg_drop:.2f}%, P(2%+ move) {big_move_pct:.1f}%")

# Volatility contraction → expansion
print(f"\n  Volatility contraction/expansion cycles:")
# Compare current ATR to ATR 16 bars ago
for lookback in [8, 16, 32]:
    contracting = 0
    expanding = 0
    contracting_big_move = 0
    expanding_big_move = 0

    for i in range(lookback + atr_period, n - 16):
        if np.isnan(atr_pct[i]) or np.isnan(atr_pct[i - lookback]):
            continue
        ratio = atr_pct[i] / atr_pct[i - lookback] if atr_pct[i - lookback] > 0 else 1

        max_rally = (np.max(highs[i:i+17]) - closes[i]) / closes[i]
        max_drop = (closes[i] - np.min(lows[i:i+17])) / closes[i]
        is_big = max_rally >= 0.02 or max_drop >= 0.02

        if ratio < 0.7:  # ATR contracted by 30%+
            contracting += 1
            if is_big:
                contracting_big_move += 1
        elif ratio > 1.3:  # ATR expanded by 30%+
            expanding += 1
            if is_big:
                expanding_big_move += 1

    c_pct = contracting_big_move / contracting * 100 if contracting > 0 else 0
    e_pct = expanding_big_move / expanding * 100 if expanding > 0 else 0
    print(f"    {lookback}b lookback: Contracting→big: {c_pct:.1f}% ({contracting} samples), Expanding→big: {e_pct:.1f}% ({expanding} samples)")

# ============================================================
# 6. TIME-OF-DAY PATTERNS
# ============================================================
print("\n" + "="*70)
print("6. TIME-OF-DAY PATTERNS")
print("="*70)

hours = pd.to_datetime(timestamps).hour
# Compute stats by hour
print(f"\n  {'Hour':>4} | {'Bars':>5} | {'Avg Range%':>10} | {'Avg |Ret|%':>10} | {'Up%':>5} | {'Avg Vol':>10}")
print(f"  {'-'*4}-+-{'-'*5}-+-{'-'*10}-+-{'-'*10}-+-{'-'*5}-+-{'-'*10}")

for h in range(24):
    mask = hours == h
    if mask.sum() < 10:
        continue
    h_ranges = candle_ranges[mask]
    h_returns = returns[mask[:-1]]  # returns is 1 shorter
    h_volumes = volumes[mask]
    up_pct = np.mean(h_returns > 0) * 100
    print(f"  {h:>4} | {mask.sum():>5} | {h_ranges.mean():>10.4f} | {np.abs(h_returns).mean()*100:>10.4f} | {up_pct:>4.1f} | {h_volumes.mean():>10.0f}")

# ============================================================
# 7. TRAIN/TEST CONSISTENCY
# ============================================================
print("\n" + "="*70)
print("7. TRAIN/TEST CONSISTENCY")
print("="*70)

for label, mask in [('Train', train_mask), ('Test', test_mask)]:
    m_returns = returns[mask[:-1]]
    m_ranges = candle_ranges[mask]
    m_atr = atr_pct[mask]

    print(f"\n  {label}:")
    print(f"    Mean return:   {m_returns.mean()*100:+.4f}%")
    print(f"    Std return:    {m_returns.std()*100:.4f}%")
    print(f"    Mean range:    {m_ranges.mean():.4f}%")
    print(f"    Mean ATR%:     {np.nanmean(m_atr):.4f}%")
    print(f"    Up bar %:      {(m_returns > 0).mean()*100:.1f}%")

    # Autocorrelation
    ac1 = pd.Series(m_returns).autocorr(lag=1)
    ac4 = pd.Series(m_returns).autocorr(lag=4)
    print(f"    Autocorr(1):   {ac1:+.4f}")
    print(f"    Autocorr(4):   {ac4:+.4f}")

# ============================================================
# 8. CONSECUTIVE CANDLE PATTERNS
# ============================================================
print("\n" + "="*70)
print("8. CONSECUTIVE CANDLE PATTERNS")
print("="*70)

# What happens after N consecutive same-direction candles?
print(f"\n  After N consecutive green/red candles → next bar stats:")
for streak_target in [3, 4, 5, 6]:
    green_streaks = []
    red_streaks = []
    for i in range(streak_target, n - 1):
        all_green = all(closes[i-j] > opens[i-j] for j in range(1, streak_target + 1))
        all_red = all(closes[i-j] < opens[i-j] for j in range(1, streak_target + 1))

        next_ret = (closes[i] - closes[i-1]) / closes[i-1]

        if all_green:
            green_streaks.append(next_ret)
        if all_red:
            red_streaks.append(next_ret)

    if green_streaks:
        avg = np.mean(green_streaks) * 100
        up_pct = np.mean([1 if r > 0 else 0 for r in green_streaks]) * 100
        print(f"    {streak_target} green → next: {avg:+.4f}%, up {up_pct:.1f}% ({len(green_streaks)} cases)")
    if red_streaks:
        avg = np.mean(red_streaks) * 100
        up_pct = np.mean([1 if r > 0 else 0 for r in red_streaks]) * 100
        print(f"    {streak_target} red   → next: {avg:+.4f}%, up {up_pct:.1f}% ({len(red_streaks)} cases)")

# ============================================================
# 9. SUPPORT/RESISTANCE: PRICE LEVEL CLUSTERING
# ============================================================
print("\n" + "="*70)
print("9. PRICE REVISIT PATTERNS")
print("="*70)

# When price returns to a level it was at N bars ago, what happens?
print(f"\n  Price revisit: when close returns within 0.1% of close from N bars ago:")
for N in [16, 32, 48, 96]:
    revisits = 0
    bounce_count = 0
    break_count = 0

    for i in range(N, n - 16):
        old_close = closes[i - N]
        curr_close = closes[i]

        # Within 0.1% of old price
        if abs(curr_close - old_close) / old_close < 0.001:
            revisits += 1
            # What happens next 16 bars?
            future_ret = (closes[min(i+16, n-1)] - curr_close) / curr_close

            # Did it bounce (move away) or break through?
            # Bounce = moved > 0.5% away from the level
            max_away = max(
                (np.max(highs[i:min(i+17, n)]) - curr_close) / curr_close,
                (curr_close - np.min(lows[i:min(i+17, n)])) / curr_close
            )
            if max_away > 0.005:
                bounce_count += 1
            else:
                break_count += 1

    if revisits > 0:
        print(f"    {N:>3} bars ago: {revisits:>5} revisits, {bounce_count/revisits*100:.1f}% bounced 0.5%+")

print("\n" + "="*70)
print("EXPLORATION COMPLETE")
print("="*70)
