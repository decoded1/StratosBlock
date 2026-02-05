"""
A/B Testing Round 3 — Deep Refinement of Top Strategies

Focus on G3 (trend+RSI) and G5 (strong trend+pullback) from Round 2.
Test:
  1. Fine-tune RSI thresholds and trend strength
  2. SL/TP optimization for each strategy
  3. Monthly stability
  4. Drawdown analysis
  5. Cross-strategy combinations
  6. Hybrid I-group as "bonus" overlay
"""

import numpy as np
import pandas as pd
from src.data_loader import load_data
from dataclasses import dataclass

DATA_PATH = "price_data/BTCUSDT_1m_20250203_20260202.feather"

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

# --- Indicators (same as R2) ---
print("  Computing indicators...")
atr14 = np.full(n, np.nan)
for i in range(1, n):
    tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    if i < 14: continue
    elif i == 14:
        atr14[i] = np.mean([max(highs[j] - lows[j], abs(highs[j] - closes[j-1]), abs(lows[j] - closes[j-1])) for j in range(1, 15)])
    else:
        atr14[i] = (atr14[i-1] * 13 + tr) / 14

gains_5m = np.zeros(n)
losses_5m = np.zeros(n)
for i in range(1, n):
    c = closes[i] - closes[i-1]
    if c > 0: gains_5m[i] = c
    else: losses_5m[i] = -c
avg_g = np.full(n, np.nan); avg_l = np.full(n, np.nan); rsi_5m = np.full(n, np.nan)
avg_g[14] = np.mean(gains_5m[1:15]); avg_l[14] = np.mean(losses_5m[1:15])
if avg_l[14] > 0: rsi_5m[14] = 100 - 100 / (1 + avg_g[14] / avg_l[14])
for i in range(15, n):
    avg_g[i] = (avg_g[i-1] * 13 + gains_5m[i]) / 14
    avg_l[i] = (avg_l[i-1] * 13 + losses_5m[i]) / 14
    if avg_l[i] > 0: rsi_5m[i] = 100 - 100 / (1 + avg_g[i] / avg_l[i])
    else: rsi_5m[i] = 100

ema20_5m = np.full(n, np.nan)
ema20_5m[19] = np.mean(closes[:20])
for i in range(20, n): ema20_5m[i] = closes[i] * (2/21) + ema20_5m[i-1] * (19/21)

ema50_5m = np.full(n, np.nan)
ema50_5m[49] = np.mean(closes[:50])
for i in range(50, n): ema50_5m[i] = closes[i] * (2/51) + ema50_5m[i-1] * (49/51)

closes_1h = df_1h['close'].values; n_1h = len(closes_1h)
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

# Range position 24h
lb = 288
rp24 = np.full(n, np.nan)
for i in range(lb, n):
    hi = np.max(highs[i-lb:i])
    lo = np.min(lows[i-lb:i])
    if hi > lo: rp24[i] = (closes[i] - lo) / (hi - lo)

# 1m lookup
ts_1m = df_1m['timestamp'].values
closes_1m = df_1m['close'].values
highs_1m = df_1m['high'].values
lows_1m = df_1m['low'].values
ts_1m_lookup = {ts: i for i, ts in enumerate(ts_1m)}

# Hours
hours = pd.to_datetime(timestamps).hour

print("  Ready.\n")


# --- Trade Engine ---
@dataclass
class Trade:
    bar: int; direction: str; entry: float; sl: float; tp: float
    exit_bar: int = -1; exit_price: float = 0.0; result: str = ''; pnl_pct: float = 0.0

def resolve(trade, max_bars=48):
    for offset in range(1, max_bars + 1):
        b5 = trade.bar + offset
        if b5 >= n: break
        bts = timestamps[b5]
        for m in range(5):
            t1 = bts + np.timedelta64(m, 'm')
            if t1 not in ts_1m_lookup: continue
            ix = ts_1m_lookup[t1]
            if trade.direction == 'LONG':
                if lows_1m[ix] <= trade.sl:
                    trade.exit_bar, trade.exit_price, trade.result = b5, trade.sl, 'LOSS'
                    trade.pnl_pct = (trade.sl - trade.entry) / trade.entry * 100; return trade
                if highs_1m[ix] >= trade.tp:
                    trade.exit_bar, trade.exit_price, trade.result = b5, trade.tp, 'WIN'
                    trade.pnl_pct = (trade.tp - trade.entry) / trade.entry * 100; return trade
            else:
                if highs_1m[ix] >= trade.sl:
                    trade.exit_bar, trade.exit_price, trade.result = b5, trade.sl, 'LOSS'
                    trade.pnl_pct = (trade.entry - trade.sl) / trade.entry * 100; return trade
                if lows_1m[ix] <= trade.tp:
                    trade.exit_bar, trade.exit_price, trade.result = b5, trade.tp, 'WIN'
                    trade.pnl_pct = (trade.entry - trade.tp) / trade.entry * 100; return trade
    lb = min(trade.bar + max_bars, n - 1)
    trade.exit_bar, trade.exit_price, trade.result = lb, closes[lb], 'TIMEOUT'
    trade.pnl_pct = ((closes[lb] - trade.entry) / trade.entry * 100) if trade.direction == 'LONG' else ((trade.entry - closes[lb]) / trade.entry * 100)
    return trade

def run(entry_fn, sl_mult=1.5, rr=2.0, max_hold=48, gap=12, start=0, end=-1):
    if end == -1: end = n
    trades = []; last_bar = -999; active_end = -1
    for i in range(max(300, start), end):
        if i < active_end or i - last_bar < gap: continue
        if np.isnan(atr14[i]): continue
        d = entry_fn(i)
        if d is None: continue
        e = closes[i]
        sl = e - atr14[i] * sl_mult if d == 'LONG' else e + atr14[i] * sl_mult
        dist = abs(e - sl)
        tp = e + dist * rr if d == 'LONG' else e - dist * rr
        if d == 'LONG' and (sl >= e or tp <= e): continue
        if d == 'SHORT' and (sl <= e or tp >= e): continue
        t = resolve(Trade(bar=i, direction=d, entry=e, sl=sl, tp=tp), max_hold)
        trades.append(t); last_bar = i; active_end = t.exit_bar
    return trades

def stats(trades, label=""):
    if not trades:
        print(f"  {label:55s} | NO TRADES"); return None
    total = len(trades)
    w = [t for t in trades if t.result == 'WIN']
    l = [t for t in trades if t.result == 'LOSS']
    to = [t for t in trades if t.result == 'TIMEOUT']
    wr = len(w) / total * 100
    gw = sum(t.pnl_pct for t in w) if w else 0
    gl = abs(sum(t.pnl_pct for t in l)) if l else 0.001
    pf = gw / gl
    net = sum(t.pnl_pct for t in trades) - total * 0.08
    aw = np.mean([t.pnl_pct for t in w]) if w else 0
    al = np.mean([t.pnl_pct for t in l]) if l else 0
    hold = np.mean([t.exit_bar - t.bar for t in trades]) * 5
    pd_ = total / days
    print(f"  {label:55s} | {total:4d} ({pd_:4.1f}/d) | WR {wr:5.1f}% | PF {pf:5.2f} | Net {net:+8.1f}% | "
          f"AvgW {aw:+.3f}% L {al:+.3f}% | TO {len(to):3d} | {hold:.0f}m")
    return {'label': label, 'trades': total, 'per_day': pd_, 'wr': wr, 'pf': pf, 'net_pnl': net,
            'avg_win': aw, 'avg_loss': al, 'timeouts': len(to), 'hold': hold}


# ======================================================================
print("=" * 160)
print("1. G3 REFINEMENT — RSI Threshold Sweep")
print("=" * 160)

for rsi_long_thresh in [25, 30, 35, 40, 45, 50]:
    rsi_short_thresh = 100 - rsi_long_thresh
    def make_entry(rlt, rst):
        def fn(i):
            if np.isnan(trend_1h[i]) or np.isnan(rsi_5m[i]): return None
            if trend_1h[i] > 0.3 and rsi_5m[i] < rlt: return 'LONG'
            if trend_1h[i] < -0.3 and rsi_5m[i] > rst: return 'SHORT'
            return None
        return fn
    entry = make_entry(rsi_long_thresh, rsi_short_thresh)
    trades = run(entry, sl_mult=1.5, rr=2.0, gap=12)
    stats(trades, f"G3: RSI<{rsi_long_thresh}/{rsi_short_thresh}>")

# With SL/RR variations on best RSI
print("\n  --- G3 RSI<40/>60 with SL/RR sweep ---")
def g3_40(i):
    if np.isnan(trend_1h[i]) or np.isnan(rsi_5m[i]): return None
    if trend_1h[i] > 0.3 and rsi_5m[i] < 40: return 'LONG'
    if trend_1h[i] < -0.3 and rsi_5m[i] > 60: return 'SHORT'
    return None

for sl in [1.0, 1.25, 1.5, 2.0]:
    for rr in [1.5, 2.0, 2.5, 3.0]:
        trades = run(g3_40, sl_mult=sl, rr=rr, gap=12)
        stats(trades, f"G3-40: SL={sl} RR={rr}")


# ======================================================================
print("\n\n" + "=" * 160)
print("2. G5 REFINEMENT — Trend Strength Sweep")
print("=" * 160)

for trend_thresh in [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
    def make_g5(tt):
        def fn(i):
            if np.isnan(trend_1h[i]) or np.isnan(ema20_5m[i]): return None
            if trend_1h[i] > tt and closes[i] < ema20_5m[i]: return 'LONG'
            if trend_1h[i] < -tt and closes[i] > ema20_5m[i]: return 'SHORT'
            return None
        return fn
    entry = make_g5(trend_thresh)
    trades = run(entry, sl_mult=1.5, rr=2.0, gap=12)
    stats(trades, f"G5: trend>{trend_thresh}")

# G5 with SL/RR sweep at best trend threshold
print("\n  --- G5 trend>0.5 with SL/RR sweep ---")
def g5_05(i):
    if np.isnan(trend_1h[i]) or np.isnan(ema20_5m[i]): return None
    if trend_1h[i] > 0.5 and closes[i] < ema20_5m[i]: return 'LONG'
    if trend_1h[i] < -0.5 and closes[i] > ema20_5m[i]: return 'SHORT'
    return None

for sl in [1.0, 1.25, 1.5, 2.0]:
    for rr in [1.5, 2.0, 2.5, 3.0]:
        trades = run(g5_05, sl_mult=sl, rr=rr, gap=12)
        stats(trades, f"G5-05: SL={sl} RR={rr}")


# ======================================================================
print("\n\n" + "=" * 160)
print("3. NEW: G3+G5 HYBRID — Trend + RSI + EMA Pullback")
print("=" * 160)

# Triple condition: 1h trend + RSI pullback + below EMA
def g35_hybrid(rsi_thresh, trend_thresh):
    def fn(i):
        if np.isnan(trend_1h[i]) or np.isnan(rsi_5m[i]) or np.isnan(ema20_5m[i]): return None
        if trend_1h[i] > trend_thresh and rsi_5m[i] < rsi_thresh and closes[i] < ema20_5m[i]: return 'LONG'
        if trend_1h[i] < -trend_thresh and rsi_5m[i] > (100-rsi_thresh) and closes[i] > ema20_5m[i]: return 'SHORT'
        return None
    return fn

for rsi_t in [35, 40, 45]:
    for trend_t in [0.3, 0.5]:
        entry = g35_hybrid(rsi_t, trend_t)
        trades = run(entry, sl_mult=1.5, rr=2.0, gap=12)
        stats(trades, f"G35: RSI<{rsi_t} trend>{trend_t} EMA pullback")

# Best G35 with SL/RR sweep
print("\n  --- Best G35 with SL/RR sweep ---")
entry_best = g35_hybrid(40, 0.3)
for sl in [1.0, 1.25, 1.5, 2.0]:
    for rr in [1.5, 2.0, 2.5, 3.0]:
        trades = run(entry_best, sl_mult=sl, rr=rr, gap=12)
        stats(trades, f"G35-best: SL={sl} RR={rr}")


# ======================================================================
print("\n\n" + "=" * 160)
print("4. TIME-OF-DAY FILTER")
print("=" * 160)

# Test if excluding certain hours improves results
def g3_40_hours(exclude_start, exclude_end):
    def fn(i):
        h = hours[i]
        if exclude_start <= h <= exclude_end: return None
        if np.isnan(trend_1h[i]) or np.isnan(rsi_5m[i]): return None
        if trend_1h[i] > 0.3 and rsi_5m[i] < 40: return 'LONG'
        if trend_1h[i] < -0.3 and rsi_5m[i] > 60: return 'SHORT'
        return None
    return fn

print("\n  G3-40 excluding various sessions:")
for name, s, e in [("no Asia(0-7)", 0, 7), ("no London(8-12)", 8, 12),
                     ("no US(13-17)", 13, 17), ("no Evening(18-23)", 18, 23),
                     ("no Night(0-3)", 0, 3), ("no Early Asia(0-5)", 0, 5)]:
    entry = g3_40_hours(s, e)
    trades = run(entry, sl_mult=1.5, rr=2.0, gap=12)
    stats(trades, f"G3-40 {name}")


# ======================================================================
print("\n\n" + "=" * 160)
print("5. MAX HOLD TIME SWEEP")
print("=" * 160)

for max_hold in [12, 24, 36, 48, 72, 96]:
    hold_min = max_hold * 5
    trades = run(g3_40, sl_mult=1.5, rr=2.0, max_hold=max_hold, gap=12)
    stats(trades, f"G3-40: max hold={hold_min}m")


# ======================================================================
print("\n\n" + "=" * 160)
print("6. TRAIN/TEST + MONTHLY BREAKDOWN — TOP 5")
print("=" * 160)

top_configs = [
    ("G3 RSI<40, SL=1.5, RR=2.0", g3_40, 1.5, 2.0, 12),
    ("G5 trend>0.5, SL=1.5, RR=2.0", g5_05, 1.5, 2.0, 12),
    ("G35 RSI<40 trend>0.3 EMA", entry_best, 1.5, 2.0, 12),
    ("G3 RSI<40, SL=2.0, RR=3.0", g3_40, 2.0, 3.0, 12),
    ("G5 trend>0.5, SL=2.0, RR=2.5", g5_05, 2.0, 2.5, 12),
]

for name, entry_fn, sl, rr, gap in top_configs:
    trades = run(entry_fn, sl_mult=sl, rr=rr, gap=gap)
    if not trades: continue

    print(f"\n  === {name} ===")

    # Overall
    stats(trades, "FULL")

    # Train/Test
    train = [t for t in trades if t.bar < mid]
    test = [t for t in trades if t.bar >= mid]
    if train and test:
        train_wr = len([t for t in train if t.result == 'WIN']) / len(train) * 100
        test_wr = len([t for t in test if t.result == 'WIN']) / len(test) * 100
        train_pnl = sum(t.pnl_pct for t in train) - len(train) * 0.08
        test_pnl = sum(t.pnl_pct for t in test) - len(test) * 0.08
        print(f"    Train: {train_wr:.1f}% WR ({len(train)} trades), Net {train_pnl:+.1f}%")
        print(f"    Test:  {test_wr:.1f}% WR ({len(test)} trades), Net {test_pnl:+.1f}%")
        print(f"    Gap:   {test_wr - train_wr:+.1f}%")

    # Monthly
    months = {}
    for t in trades:
        m = pd.Timestamp(timestamps[t.bar]).strftime('%Y-%m')
        if m not in months: months[m] = []
        months[m].append(t)

    print(f"    {'Month':>8s} | {'N':>4s} | {'WR':>6s} | {'PnL':>8s} | {'W':>3s}/{'-':>3s}/{'TO':>3s}")
    winning_months = 0
    for m in sorted(months.keys()):
        mt = months[m]
        w = len([t for t in mt if t.result == 'WIN'])
        l = len([t for t in mt if t.result == 'LOSS'])
        to = len([t for t in mt if t.result == 'TIMEOUT'])
        wr = w / len(mt) * 100
        pnl = sum(t.pnl_pct for t in mt) - len(mt) * 0.08
        if pnl > 0: winning_months += 1
        print(f"    {m:>8s} | {len(mt):4d} | {wr:5.1f}% | {pnl:+7.2f}% | {w:3d}/{l:3d}/{to:3d}")
    print(f"    Winning months: {winning_months}/{len(months)}")

    # Max drawdown (cumulative PnL)
    cum_pnl = 0
    peak = 0
    max_dd = 0
    for t in trades:
        cum_pnl += t.pnl_pct - 0.08
        if cum_pnl > peak: peak = cum_pnl
        dd = peak - cum_pnl
        if dd > max_dd: max_dd = dd
    print(f"    Max drawdown: {max_dd:.2f}%")


# ======================================================================
print("\n\n" + "=" * 160)
print("7. LONG vs SHORT BREAKDOWN")
print("=" * 160)

for name, entry_fn, sl, rr, gap in top_configs[:3]:
    trades = run(entry_fn, sl_mult=sl, rr=rr, gap=gap)
    if not trades: continue

    longs = [t for t in trades if t.direction == 'LONG']
    shorts = [t for t in trades if t.direction == 'SHORT']

    print(f"\n  {name}:")
    stats(longs, "  LONG only")
    stats(shorts, "  SHORT only")


print("\n" + "=" * 160)
print("ROUND 3 A/B TESTING COMPLETE")
print("=" * 160)
