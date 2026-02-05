"""
A/B Testing Round 2 — Focused on insights from Round 1

Round 1 finding: 1h trend is the only profitable signal with 2:1 R:R.
Range position needs different exit mechanics.

This round tests:
  GROUP G: 1h trend filtered to 2-3 trades/day
  GROUP H: Range position with mean-reversion exits (1:1, 0.5:1, time-based)
  GROUP I: Hybrid — trend + range confluence
  GROUP J: Adaptive SL/TP based on ATR
  GROUP K: Pure time-based exits
"""

import numpy as np
import pandas as pd
from src.data_loader import load_data
from dataclasses import dataclass
from typing import Optional

DATA_PATH = "price_data/BTCUSDT_1m_20250203_20260202.feather"

# ======================================================================
# DATA LOADING (reuse ab_test.py precomputation logic)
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

print("  Computing indicators...")

# ATR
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

# RSI 5m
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

# EMA50 on 5m
ema50_5m = np.full(n, np.nan)
ema50_5m[49] = np.mean(closes[:50])
for i in range(50, n): ema50_5m[i] = closes[i] * (2/51) + ema50_5m[i-1] * (49/51)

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

# Range position (24h and 48h)
print("  Computing range positions...")
range_data = {}
for lb_hours in [24, 48]:
    lb = lb_hours * 12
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
    range_data[lb_hours] = {'pos': rp, 'hi': rhi, 'lo': rlo}

# Extreme ages
extreme_age_lo = {}
extreme_age_hi = {}
for lb_hours in [24, 48]:
    lb = lb_hours * 12
    age_lo = np.full(n, np.nan)
    age_hi = np.full(n, np.nan)
    for i in range(lb, n):
        lo_idx = np.argmin(lows[i-lb:i])
        hi_idx = np.argmax(highs[i-lb:i])
        age_lo[i] = (lb - lo_idx) / 12
        age_hi[i] = (lb - hi_idx) / 12
    extreme_age_lo[lb_hours] = age_lo
    extreme_age_hi[lb_hours] = age_hi

# Bars in zone
bars_in_lo_zone = {}
bars_in_hi_zone = {}
for lb_hours in [24, 48]:
    rp = range_data[lb_hours]['pos']
    biz_lo = np.zeros(n, dtype=int)
    biz_hi = np.zeros(n, dtype=int)
    for i in range(1, n):
        if not np.isnan(rp[i]):
            if rp[i] < 0.1: biz_lo[i] = biz_lo[i-1] + 1
            if rp[i] > 0.9: biz_hi[i] = biz_hi[i-1] + 1
    bars_in_lo_zone[lb_hours] = biz_lo
    bars_in_hi_zone[lb_hours] = biz_hi

# 5m EMA crossover (EMA20 vs EMA50 on 5m)
ema_cross_bull = np.zeros(n, dtype=bool)
ema_cross_bear = np.zeros(n, dtype=bool)
for i in range(51, n):
    if not np.isnan(ema20_5m[i]) and not np.isnan(ema50_5m[i]):
        if not np.isnan(ema20_5m[i-1]) and not np.isnan(ema50_5m[i-1]):
            if ema20_5m[i] > ema50_5m[i] and ema20_5m[i-1] <= ema50_5m[i-1]:
                ema_cross_bull[i] = True
            elif ema20_5m[i] < ema50_5m[i] and ema20_5m[i-1] >= ema50_5m[i-1]:
                ema_cross_bear[i] = True

# Consecutive candles
consec_green = np.zeros(n, dtype=int)
consec_red = np.zeros(n, dtype=int)
for i in range(1, n):
    if green[i]:
        consec_green[i] = consec_green[i-1] + 1
    else:
        consec_red[i] = consec_red[i-1] + 1

# 1m lookup
ts_1m = df_1m['timestamp'].values
closes_1m = df_1m['close'].values
highs_1m = df_1m['high'].values
lows_1m = df_1m['low'].values
opens_1m = df_1m['open'].values
ts_1m_lookup = {}
for i, ts in enumerate(ts_1m):
    ts_1m_lookup[ts] = i

print("  Data ready.\n")


# ======================================================================
# FLEXIBLE TRADE ENGINE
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


def resolve_trade(trade, max_bars=48, use_1m=True):
    """Resolve trade using 1m data."""
    for offset in range(1, max_bars + 1):
        bar_5m = trade.bar + offset
        if bar_5m >= n:
            break

        if use_1m:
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
        else:
            # Use 5m bars
            if trade.direction == 'LONG':
                if lows[bar_5m] <= trade.sl:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.sl
                    trade.result = 'LOSS'
                    trade.pnl_pct = (trade.sl - trade.entry) / trade.entry * 100
                    return trade
                if highs[bar_5m] >= trade.tp:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.tp
                    trade.result = 'WIN'
                    trade.pnl_pct = (trade.tp - trade.entry) / trade.entry * 100
                    return trade
            else:
                if highs[bar_5m] >= trade.sl:
                    trade.exit_bar = bar_5m
                    trade.exit_price = trade.sl
                    trade.result = 'LOSS'
                    trade.pnl_pct = (trade.entry - trade.sl) / trade.entry * 100
                    return trade
                if lows[bar_5m] <= trade.tp:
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


def evaluate(trades, label="", days_total=None):
    if days_total is None:
        days_total = days
    if not trades:
        print(f"  {label:50s} | NO TRADES")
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
    timeout_pnl = sum(t.pnl_pct for t in timeouts) if timeouts else 0

    fee = 0.08
    net_pnl = sum(t.pnl_pct for t in trades) - total * fee
    hold = np.mean([t.exit_bar - t.bar for t in trades]) * 5

    print(f"  {label:50s} | {total:4d} ({per_day:4.1f}/d) | WR {wr:5.1f}% | PF {pf:5.2f} | "
          f"Net {net_pnl:+8.1f}% | AvgW {avg_win:+.3f}% AvgL {avg_loss:+.3f}% | "
          f"TO {len(timeouts):3d} ({timeout_pnl:+.1f}%) | Hold {hold:.0f}m")

    return {
        'label': label, 'trades': total, 'per_day': per_day, 'wr': wr,
        'pf': pf, 'net_pnl': net_pnl, 'avg_win': avg_win, 'avg_loss': avg_loss,
        'timeouts': len(timeouts), 'timeout_pnl': timeout_pnl, 'avg_hold_min': hold,
    }


# ======================================================================
# STRATEGY RUNNER (more flexible than Round 1)
# ======================================================================

def run_strat(entry_fn, sl_fn, tp_fn, max_hold=48, min_gap=6, start=0, end=-1):
    """
    Generic strategy runner.
    entry_fn(i) -> 'LONG', 'SHORT', or None
    sl_fn(i, direction, entry) -> sl_price
    tp_fn(i, direction, entry, sl) -> tp_price
    """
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

        # Sanity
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


# ======================================================================
# GROUP G: 1H TREND FILTERED TO 2-3/DAY
# ======================================================================

print("=" * 150)
print("GROUP G: 1h Trend Filtered to 2-3 Trades/Day")
print("=" * 150)

# G1: Base — 1h trend, larger gap between trades
def g1_entry(i):
    if np.isnan(trend_1h[i]): return None
    if trend_1h[i] > 0.3: return 'LONG'
    if trend_1h[i] < -0.3: return 'SHORT'
    return None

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

print("\n  --- Varying min gap between trades ---")
for gap_bars in [6, 12, 24, 36, 48, 72]:
    gap_min = gap_bars * 5
    trades = run_strat(g1_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap_bars)
    evaluate(trades, f"G1: 1h trend, gap={gap_min}m")

# G2: 1h trend + pullback (price below 5m EMA20 for longs)
def g2_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(ema20_5m[i]): return None
    if trend_1h[i] > 0.3 and closes[i] < ema20_5m[i]: return 'LONG'
    if trend_1h[i] < -0.3 and closes[i] > ema20_5m[i]: return 'SHORT'
    return None

print("\n  --- 1h trend + 5m EMA pullback ---")
for gap in [6, 12, 24, 36]:
    trades = run_strat(g2_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap)
    evaluate(trades, f"G2: 1h trend+pullback, gap={gap*5}m")

# G3: 1h trend + RSI confirmation
def g3_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(rsi_5m[i]): return None
    if trend_1h[i] > 0.3 and rsi_5m[i] < 40: return 'LONG'
    if trend_1h[i] < -0.3 and rsi_5m[i] > 60: return 'SHORT'
    return None

print("\n  --- 1h trend + RSI pullback confirmation ---")
for gap in [6, 12, 24]:
    trades = run_strat(g3_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap)
    evaluate(trades, f"G3: 1h trend+RSI, gap={gap*5}m")

# G4: 1h trend + deeper RSI
def g4_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(rsi_5m[i]): return None
    if trend_1h[i] > 0.3 and rsi_5m[i] < 30: return 'LONG'
    if trend_1h[i] < -0.3 and rsi_5m[i] > 70: return 'SHORT'
    return None

print("\n  --- 1h trend + deep RSI (<30/>70) ---")
for gap in [6, 12, 24]:
    trades = run_strat(g4_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap)
    evaluate(trades, f"G4: 1h trend+deepRSI, gap={gap*5}m")

# G5: Strong 1h trend (>0.5%) + any pullback
def g5_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(ema20_5m[i]): return None
    if trend_1h[i] > 0.5 and closes[i] < ema20_5m[i]: return 'LONG'
    if trend_1h[i] < -0.5 and closes[i] > ema20_5m[i]: return 'SHORT'
    return None

print("\n  --- Strong 1h trend (>0.5%) + pullback ---")
for gap in [6, 12, 24]:
    trades = run_strat(g5_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap)
    evaluate(trades, f"G5: strong trend+pullback, gap={gap*5}m")

# G6: 1h trend + EMA cross on 5m (trend resumption)
def g6_entry(i):
    if np.isnan(trend_1h[i]): return None
    if trend_1h[i] > 0.3 and ema_cross_bull[i]: return 'LONG'
    if trend_1h[i] < -0.3 and ema_cross_bear[i]: return 'SHORT'
    return None

print("\n  --- 1h trend + 5m EMA cross ---")
trades = run_strat(g6_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=6)
evaluate(trades, "G6: 1h trend + EMA cross")

# G7: 1h trend + no Asia
def g7_entry(i):
    if np.isnan(trend_1h[i]): return None
    hour = pd.Timestamp(timestamps[i]).hour
    if hour < 8: return None
    if trend_1h[i] > 0.3: return 'LONG'
    if trend_1h[i] < -0.3: return 'SHORT'
    return None

print("\n  --- 1h trend + no Asia session ---")
for gap in [12, 24, 36]:
    trades = run_strat(g7_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap)
    evaluate(trades, f"G7: 1h trend+noAsia, gap={gap*5}m")

# G8: 1h trend + consecutive candle streak (momentum continuation)
def g8_entry(i):
    if np.isnan(trend_1h[i]): return None
    if trend_1h[i] > 0.3 and consec_red[i-1] >= 3 and green[i]: return 'LONG'  # trend up, red streak ends
    if trend_1h[i] < -0.3 and consec_green[i-1] >= 3 and not green[i]: return 'SHORT'
    return None

print("\n  --- 1h trend + streak reversal (3 counter-trend then flip) ---")
trades = run_strat(g8_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=6)
evaluate(trades, "G8: trend + streak reversal")

# G8b with 15m RSI momentum
def g8b_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(rsi_15m_at_5m[i]): return None
    # 15m RSI < 30 means price is selling off on 15m → momentum continuation
    # But if 1h trend is UP, this is a pullback → potential long
    if trend_1h[i] > 0.3 and rsi_15m_at_5m[i] < 35: return 'LONG'
    if trend_1h[i] < -0.3 and rsi_15m_at_5m[i] > 65: return 'SHORT'
    return None

print("\n  --- 1h trend + 15m RSI pullback ---")
for gap in [6, 12, 24]:
    trades = run_strat(g8b_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap)
    evaluate(trades, f"G8b: 1h trend+15mRSI, gap={gap*5}m")


# ======================================================================
print("\n\n" + "=" * 150)
print("GROUP H: Range Position with Mean-Reversion Exits")
print("=" * 150)

rp24 = range_data[24]['pos']
rhi24 = range_data[24]['hi']
rlo24 = range_data[24]['lo']

def range_entry(i):
    if np.isnan(rp24[i]): return None
    if rp24[i] < 0.1: return 'LONG'
    if rp24[i] > 0.9: return 'SHORT'
    return None

# H1: Range with 1:1 R:R
print("\n  --- Range position with various R:R ---")
for rr in [0.5, 0.75, 1.0, 1.5, 2.0]:
    trades = run_strat(range_entry, atr_sl(1.5), rr_tp(rr), max_hold=48, min_gap=6)
    evaluate(trades, f"H1: Range 24h, RR {rr}")

# H2: Range with tighter SL + lower RR
print("\n  --- Range with tighter SL ---")
for sl_mult in [0.5, 0.75, 1.0, 1.5]:
    for rr in [0.75, 1.0, 1.5]:
        trades = run_strat(range_entry, atr_sl(sl_mult), rr_tp(rr), max_hold=48, min_gap=6)
        evaluate(trades, f"H2: Range, SL={sl_mult}ATR, RR={rr}")

# H3: Range with range-boundary SL (very wide) + 1:1
def range_boundary_sl(i, d, e):
    if np.isnan(atr14[i]): return None
    if d == 'LONG':
        return rlo24[i] - atr14[i] * 0.2
    else:
        return rhi24[i] + atr14[i] * 0.2

print("\n  --- Range boundary SL + various RR ---")
for rr in [0.5, 0.75, 1.0, 1.5, 2.0]:
    trades = run_strat(range_entry, range_boundary_sl, rr_tp(rr), max_hold=48, min_gap=6)
    evaluate(trades, f"H3: Range boundary SL, RR {rr}")

# H4: Time-based exit (no TP, just SL + timeout)
def no_tp(i, d, e, sl):
    """TP so far away it never hits — rely on timeout."""
    if d == 'LONG': return e * 1.10  # 10% above
    else: return e * 0.90

print("\n  --- Time-based exit (SL only, timeout at N bars) ---")
for max_hold in [6, 12, 24, 48]:
    for sl_mult in [1.0, 1.5, 2.0]:
        trades = run_strat(range_entry, atr_sl(sl_mult), no_tp, max_hold=max_hold, min_gap=6)
        evaluate(trades, f"H4: Range, SL={sl_mult}ATR, timeout={max_hold*5}m")

# H5: Range + old support filter with mean-reversion exit
def range_old_support_entry(i):
    if np.isnan(rp24[i]): return None
    if rp24[i] < 0.1 and not np.isnan(extreme_age_lo[24][i]) and extreme_age_lo[24][i] > 8:
        return 'LONG'
    return None

print("\n  --- Old support (>8h) with various exits ---")
for sl_mult in [1.0, 1.5, 2.0]:
    for rr in [0.75, 1.0, 1.5, 2.0]:
        trades = run_strat(range_old_support_entry, atr_sl(sl_mult), rr_tp(rr), max_hold=48, min_gap=6)
        if trades:
            evaluate(trades, f"H5: Old support, SL={sl_mult}ATR, RR={rr}")

# H5b: time-based
for max_hold in [12, 24, 48]:
    for sl_mult in [1.5, 2.0, 3.0]:
        trades = run_strat(range_old_support_entry, atr_sl(sl_mult), no_tp, max_hold=max_hold, min_gap=6)
        if trades:
            evaluate(trades, f"H5b: Old support, SL={sl_mult}ATR, timeout={max_hold*5}m")


# ======================================================================
print("\n\n" + "=" * 150)
print("GROUP I: Hybrid — Trend + Range Confluence")
print("=" * 150)

# I1: 1h trend UP + price near 24h low (pullback to support in uptrend)
def i1_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(rp24[i]): return None
    if trend_1h[i] > 0.3 and rp24[i] < 0.2: return 'LONG'
    if trend_1h[i] < -0.3 and rp24[i] > 0.8: return 'SHORT'
    return None

print("\n  --- 1h trend + range extreme (top 20%) ---")
for gap in [6, 12, 24]:
    for rr in [1.5, 2.0, 3.0]:
        trades = run_strat(i1_entry, atr_sl(1.5), rr_tp(rr), max_hold=48, min_gap=gap)
        evaluate(trades, f"I1: trend+range20%, gap={gap*5}m, RR={rr}")

# I2: 1h trend + range extreme (top 10%) — tighter
def i2_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(rp24[i]): return None
    if trend_1h[i] > 0.3 and rp24[i] < 0.1: return 'LONG'
    if trend_1h[i] < -0.3 and rp24[i] > 0.9: return 'SHORT'
    return None

print("\n  --- 1h trend + range extreme (top 10%) ---")
for gap in [6, 12]:
    for rr in [1.0, 1.5, 2.0]:
        trades = run_strat(i2_entry, atr_sl(1.5), rr_tp(rr), max_hold=48, min_gap=gap)
        evaluate(trades, f"I2: trend+range10%, gap={gap*5}m, RR={rr}")

# I3: Strong 1h trend + pullback to 5m EMA + near range low
def i3_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(rp24[i]) or np.isnan(ema20_5m[i]): return None
    if trend_1h[i] > 0.3 and rp24[i] < 0.3 and closes[i] < ema20_5m[i]: return 'LONG'
    if trend_1h[i] < -0.3 and rp24[i] > 0.7 and closes[i] > ema20_5m[i]: return 'SHORT'
    return None

print("\n  --- 1h trend + range 30% + EMA pullback ---")
for gap in [6, 12, 24]:
    trades = run_strat(i3_entry, atr_sl(1.5), rr_tp(2.0), max_hold=48, min_gap=gap)
    evaluate(trades, f"I3: trend+range30%+EMA, gap={gap*5}m")

# I4: 1h trend + RSI pullback + range position
def i4_entry(i):
    if np.isnan(trend_1h[i]) or np.isnan(rp24[i]) or np.isnan(rsi_5m[i]): return None
    if trend_1h[i] > 0.3 and rp24[i] < 0.3 and rsi_5m[i] < 40: return 'LONG'
    if trend_1h[i] < -0.3 and rp24[i] > 0.7 and rsi_5m[i] > 60: return 'SHORT'
    return None

print("\n  --- 1h trend + range 30% + RSI pullback ---")
for gap in [6, 12]:
    for rr in [1.5, 2.0]:
        trades = run_strat(i4_entry, atr_sl(1.5), rr_tp(rr), max_hold=48, min_gap=gap)
        evaluate(trades, f"I4: trend+range+RSI, gap={gap*5}m, RR={rr}")


# ======================================================================
print("\n\n" + "=" * 150)
print("GROUP J: Varying SL/TP on Best Strategies")
print("=" * 150)

# Best from Round 1 was E1 (1h trend). Let's do a full SL/TP sweep.
print("\n  --- 1h trend: SL/TP sweep ---")
for sl_mult in [0.75, 1.0, 1.25, 1.5, 2.0]:
    for rr in [1.0, 1.5, 2.0, 2.5, 3.0]:
        trades = run_strat(g1_entry, atr_sl(sl_mult), rr_tp(rr), max_hold=48, min_gap=12)
        if trades and len(trades) > 100:
            evaluate(trades, f"J: trend, SL={sl_mult}ATR, RR={rr}, gap=60m")


# ======================================================================
# TRAIN/TEST ON TOP PERFORMERS
# ======================================================================

print("\n\n" + "=" * 150)
print("TRAIN/TEST ON SELECTED STRATEGIES")
print("=" * 150)

selected = [
    ("G1: gap=120m", g1_entry, atr_sl(1.5), rr_tp(2.0), 48, 24),
    ("G2: trend+pullback, gap=120m", g2_entry, atr_sl(1.5), rr_tp(2.0), 48, 24),
    ("G3: trend+RSI, gap=60m", g3_entry, atr_sl(1.5), rr_tp(2.0), 48, 12),
    ("G4: trend+deepRSI, gap=60m", g4_entry, atr_sl(1.5), rr_tp(2.0), 48, 12),
    ("G5: strong+pullback, gap=60m", g5_entry, atr_sl(1.5), rr_tp(2.0), 48, 12),
    ("G8: trend+streak, gap=30m", g8_entry, atr_sl(1.5), rr_tp(2.0), 48, 6),
    ("G8b: trend+15mRSI, gap=60m", g8b_entry, atr_sl(1.5), rr_tp(2.0), 48, 12),
    ("I1: trend+range20%, gap=60m, RR2", i1_entry, atr_sl(1.5), rr_tp(2.0), 48, 12),
    ("I3: trend+range+EMA, gap=60m", i3_entry, atr_sl(1.5), rr_tp(2.0), 48, 12),
    ("I4: trend+range+RSI, gap=60m, RR2", i4_entry, atr_sl(1.5), rr_tp(2.0), 48, 12),
]

print(f"\n  {'Strategy':50s} | {'Train WR':>9s} {'(N)':>6s} | {'Test WR':>9s} {'(N)':>6s} | {'Gap':>6s} | {'Tr PnL':>8s} | {'Te PnL':>8s}")
print(f"  {'-'*50}-+-{'-'*16}-+-{'-'*16}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}")

for name, entry_fn, sl_fn, tp_fn, max_hold, gap in selected:
    all_trades = run_strat(entry_fn, sl_fn, tp_fn, max_hold=max_hold, min_gap=gap)
    if len(all_trades) < 30:
        continue

    train = [t for t in all_trades if t.bar < mid]
    test = [t for t in all_trades if t.bar >= mid]
    if len(train) < 10 or len(test) < 10:
        continue

    train_wr = len([t for t in train if t.result == 'WIN']) / len(train) * 100
    test_wr = len([t for t in test if t.result == 'WIN']) / len(test) * 100
    gap_pct = test_wr - train_wr

    train_pnl = sum(t.pnl_pct for t in train) - len(train) * 0.08
    test_pnl = sum(t.pnl_pct for t in test) - len(test) * 0.08

    print(f"  {name:50s} | {train_wr:8.1f}% ({len(train):4d}) | {test_wr:8.1f}% ({len(test):4d}) | {gap_pct:+5.1f}% | {train_pnl:+7.1f}% | {test_pnl:+7.1f}%")


print("\n" + "=" * 150)
print("ROUND 2 A/B TESTING COMPLETE")
print("=" * 150)
