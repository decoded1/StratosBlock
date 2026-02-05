"""
Live G3 Strategy Check — Fetch today's BTC/USDT data from Phemex and run the strategy.

G3 Logic:
  LONG:  1h trend > +0.3% AND 5m RSI < 40
  SHORT: 1h trend < -0.3% AND 5m RSI > 60
  SL:    1.5x ATR(14) on 5m
  TP:    2:1 R:R
  Hold:  max 4 hours (48 x 5m bars)
  Gap:   min 60 minutes between signals
"""

import requests
import numpy as np
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass
from typing import Optional

# ======================================================================
# PHEMEX API (direct, no proxy needed from Python)
# ======================================================================

REST_URL = "https://api.phemex.com"

def fetch_klines(symbol="BTCUSDT", resolution=60, hours_back=192):
    """Fetch klines from Phemex. resolution=60 means 1min. Paginates to get full range."""
    now = int(datetime.now(timezone.utc).timestamp())
    start = now - hours_back * 3600

    all_rows = []
    # Phemex limits from-to window; chunk into ~16h windows (960 bars at 1m)
    chunk_secs = 960 * resolution
    cursor_from = start

    while cursor_from < now:
        chunk_to = min(cursor_from + chunk_secs, now)
        url = f"{REST_URL}/exchange/public/md/v2/kline/list"
        params = {
            "symbol": symbol,
            "from": cursor_from,
            "to": chunk_to,
            "resolution": resolution,
        }

        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") != 0 or not data.get("data", {}).get("rows"):
            cursor_from = chunk_to
            continue

        rows = data["data"]["rows"]
        all_rows.extend(rows)
        cursor_from = chunk_to

    if not all_rows:
        raise ValueError(f"Phemex API returned no data")

    # rows: [timestamp, interval, lastClose, open, high, low, close, volume, turnover, symbol]
    # REST v2 returns prices as strings (not scaled integers like WS)
    # Deduplicate by timestamp
    seen = set()
    unique_rows = []
    for row in all_rows:
        if row[0] not in seen:
            seen.add(row[0])
            unique_rows.append(row)

    candles = []
    for row in unique_rows:
        t = row[0]
        if t > 2_000_000_000:
            t = t // 1000  # ms -> s
        candles.append({
            "time": t,
            "open": float(row[3]),
            "high": float(row[4]),
            "low": float(row[5]),
            "close": float(row[6]),
            "volume": float(row[7]),
        })

    # Phemex returns newest-first; reverse to oldest-first
    candles.sort(key=lambda c: c["time"])
    return candles


def resample(candles_1m, tf_minutes):
    """Resample 1m candles to higher TF."""
    if tf_minutes == 1:
        return candles_1m

    result = []
    bucket = None
    bucket_start = None

    for c in candles_1m:
        # Align to TF boundary
        aligned = c["time"] - (c["time"] % (tf_minutes * 60))
        if aligned != bucket_start:
            if bucket is not None:
                result.append(bucket)
            bucket_start = aligned
            bucket = {
                "time": aligned,
                "open": c["open"],
                "high": c["high"],
                "low": c["low"],
                "close": c["close"],
                "volume": c["volume"],
            }
        else:
            bucket["high"] = max(bucket["high"], c["high"])
            bucket["low"] = min(bucket["low"], c["low"])
            bucket["close"] = c["close"]
            bucket["volume"] += c["volume"]

    if bucket is not None:
        result.append(bucket)

    return result


# ======================================================================
# INDICATOR COMPUTATION
# ======================================================================

def compute_ema(values, period):
    ema = np.full(len(values), np.nan)
    if len(values) < period:
        return ema
    ema[period - 1] = np.mean(values[:period])
    k = 2 / (period + 1)
    for i in range(period, len(values)):
        ema[i] = values[i] * k + ema[i - 1] * (1 - k)
    return ema


def compute_rsi(closes, period=14):
    n = len(closes)
    rsi = np.full(n, np.nan)
    gains = np.zeros(n)
    losses = np.zeros(n)
    for i in range(1, n):
        change = closes[i] - closes[i - 1]
        if change > 0:
            gains[i] = change
        else:
            losses[i] = -change

    if n <= period:
        return rsi

    avg_g = np.mean(gains[1:period + 1])
    avg_l = np.mean(losses[1:period + 1])
    if avg_l > 0:
        rsi[period] = 100 - 100 / (1 + avg_g / avg_l)
    else:
        rsi[period] = 100

    for i in range(period + 1, n):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        if avg_l > 0:
            rsi[i] = 100 - 100 / (1 + avg_g / avg_l)
        else:
            rsi[i] = 100

    return rsi


def compute_atr(highs, lows, closes, period=14):
    n = len(closes)
    atr = np.full(n, np.nan)
    trs = np.zeros(n)
    for i in range(1, n):
        trs[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
    if n <= period:
        return atr
    atr[period] = np.mean(trs[1:period + 1])
    for i in range(period + 1, n):
        atr[i] = (atr[i - 1] * (period - 1) + trs[i]) / period
    return atr


# ======================================================================
# G3 STRATEGY
# ======================================================================

@dataclass
class Signal:
    bar: int
    time_utc: str
    direction: str
    entry: float
    sl: float
    tp: float
    rsi: float
    trend: float
    atr: float
    result: Optional[str] = None
    exit_price: Optional[float] = None
    exit_time: Optional[str] = None
    pnl_pct: Optional[float] = None


def run_g3(candles_1m, sl_mult=1.5, rr=2.0, max_hold_bars=48, min_gap_bars=12,
           trend_thresh=0.3, rsi_long=40, rsi_short=60):
    """
    Run G3 on fetched data.
    Returns list of Signal objects.
    """
    # Resample
    c5m = resample(candles_1m, 5)
    c1h = resample(candles_1m, 60)

    if len(c5m) < 50 or len(c1h) < 25:
        print(f"Not enough data: {len(c5m)} 5m bars, {len(c1h)} 1h bars")
        return []

    # Arrays
    closes_5m = np.array([c["close"] for c in c5m])
    highs_5m = np.array([c["high"] for c in c5m])
    lows_5m = np.array([c["low"] for c in c5m])
    times_5m = [c["time"] for c in c5m]

    closes_1h = np.array([c["close"] for c in c1h])
    times_1h = [c["time"] for c in c1h]

    # 1m arrays for trade resolution
    closes_1m = np.array([c["close"] for c in candles_1m])
    highs_1m = np.array([c["high"] for c in candles_1m])
    lows_1m = np.array([c["low"] for c in candles_1m])
    times_1m = [c["time"] for c in candles_1m]

    # Build 1m timestamp lookup
    ts_1m_lookup = {t: i for i, t in enumerate(times_1m)}

    # Indicators
    rsi_5m = compute_rsi(closes_5m)
    atr_5m = compute_atr(highs_5m, lows_5m, closes_5m)
    ema20_1h = compute_ema(closes_1h, 20)

    # Map 1h trend to 5m bars
    trend_at_5m = np.full(len(c5m), np.nan)
    for i, t5 in enumerate(times_5m):
        # Find the 1h bar that contains this 5m bar
        aligned_1h = t5 - (t5 % 3600)
        for j in range(len(times_1h) - 1, -1, -1):
            if times_1h[j] <= aligned_1h:
                if not np.isnan(ema20_1h[j]):
                    trend_at_5m[i] = (closes_1h[j] - ema20_1h[j]) / ema20_1h[j] * 100
                break

    # Find signals
    signals = []
    last_signal_bar = -999
    active_exit_bar = -1

    n5 = len(c5m)

    for i in range(20, n5):
        # Skip if still in active trade
        if i <= active_exit_bar:
            continue
        # Min gap
        if i - last_signal_bar < min_gap_bars:
            continue

        t = trend_at_5m[i]
        r = rsi_5m[i]
        a = atr_5m[i]
        if np.isnan(t) or np.isnan(r) or np.isnan(a):
            continue

        direction = None
        if t > trend_thresh and r < rsi_long:
            direction = "LONG"
        elif t < -trend_thresh and r > rsi_short:
            direction = "SHORT"

        if direction is None:
            continue

        entry_price = closes_5m[i]
        if direction == "LONG":
            sl_price = entry_price - a * sl_mult
            tp_price = entry_price + a * sl_mult * rr
        else:
            sl_price = entry_price + a * sl_mult
            tp_price = entry_price - a * sl_mult * rr

        # Sanity
        if direction == "LONG" and (sl_price >= entry_price or tp_price <= entry_price):
            continue
        if direction == "SHORT" and (sl_price <= entry_price or tp_price >= entry_price):
            continue

        time_utc = datetime.fromtimestamp(times_5m[i], tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

        sig = Signal(
            bar=i,
            time_utc=time_utc,
            direction=direction,
            entry=entry_price,
            sl=sl_price,
            tp=tp_price,
            rsi=r,
            trend=t,
            atr=a,
        )

        # Resolve using 1m data
        resolved = False
        for offset in range(1, max_hold_bars + 1):
            future_bar = i + offset
            if future_bar >= n5:
                break
            # Walk the 5 x 1m candles inside this 5m bar
            bar_ts = times_5m[future_bar]
            for minute in range(5):
                ts_target = bar_ts + minute * 60
                if ts_target not in ts_1m_lookup:
                    continue
                idx = ts_1m_lookup[ts_target]

                if direction == "LONG":
                    if lows_1m[idx] <= sl_price:
                        sig.result = "LOSS"
                        sig.exit_price = sl_price
                        sig.pnl_pct = (sl_price - entry_price) / entry_price * 100
                        sig.exit_time = datetime.fromtimestamp(ts_target, tz=timezone.utc).strftime("%H:%M")
                        active_exit_bar = future_bar
                        resolved = True
                        break
                    if highs_1m[idx] >= tp_price:
                        sig.result = "WIN"
                        sig.exit_price = tp_price
                        sig.pnl_pct = (tp_price - entry_price) / entry_price * 100
                        sig.exit_time = datetime.fromtimestamp(ts_target, tz=timezone.utc).strftime("%H:%M")
                        active_exit_bar = future_bar
                        resolved = True
                        break
                else:
                    if highs_1m[idx] >= sl_price:
                        sig.result = "LOSS"
                        sig.exit_price = sl_price
                        sig.pnl_pct = (entry_price - sl_price) / entry_price * 100
                        sig.exit_time = datetime.fromtimestamp(ts_target, tz=timezone.utc).strftime("%H:%M")
                        active_exit_bar = future_bar
                        resolved = True
                        break
                    if lows_1m[idx] <= tp_price:
                        sig.result = "WIN"
                        sig.exit_price = tp_price
                        sig.pnl_pct = (entry_price - tp_price) / entry_price * 100
                        sig.exit_time = datetime.fromtimestamp(ts_target, tz=timezone.utc).strftime("%H:%M")
                        active_exit_bar = future_bar
                        resolved = True
                        break
                if resolved:
                    break
            if resolved:
                break

        if not resolved:
            # Still open or timed out
            last_5m = min(i + max_hold_bars, n5 - 1)
            if last_5m > i + 1:
                # Timed out
                sig.result = "TIMEOUT"
                sig.exit_price = closes_5m[last_5m]
                sig.exit_time = datetime.fromtimestamp(times_5m[last_5m], tz=timezone.utc).strftime("%H:%M")
                if direction == "LONG":
                    sig.pnl_pct = (closes_5m[last_5m] - entry_price) / entry_price * 100
                else:
                    sig.pnl_pct = (entry_price - closes_5m[last_5m]) / entry_price * 100
                active_exit_bar = last_5m
            else:
                sig.result = "OPEN"

        signals.append(sig)
        last_signal_bar = i

    return signals


# ======================================================================
# MAIN
# ======================================================================

if __name__ == "__main__":
    import sys

    # Default 7 days + 2 days warmup for indicators
    lookback_days = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    warmup_hours = 48
    total_hours = lookback_days * 24 + warmup_hours

    print(f"Fetching BTC/USDT 1m data from Phemex (last {lookback_days} days + {warmup_hours}h warmup)...")
    candles_1m = fetch_klines("BTCUSDT", resolution=60, hours_back=total_hours)
    print(f"  Got {len(candles_1m)} 1m candles")

    first_ts = datetime.fromtimestamp(candles_1m[0]["time"], tz=timezone.utc)
    last_ts = datetime.fromtimestamp(candles_1m[-1]["time"], tz=timezone.utc)
    print(f"  Range: {first_ts.strftime('%Y-%m-%d %H:%M')} to {last_ts.strftime('%Y-%m-%d %H:%M')} UTC")
    print(f"  Current price: ${candles_1m[-1]['close']:,.2f}")

    print("\nRunning G3 strategy (1h trend + RSI pullback)...")
    signals = run_g3(candles_1m, sl_mult=1.5, rr=2.0, max_hold_bars=48, min_gap_bars=12)

    # Determine the start of the reporting window (exclude warmup)
    report_start = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    report_start = report_start.replace(hour=0, minute=0, second=0, microsecond=0)

    # Filter signals to reporting window
    report_signals = []
    for s in signals:
        sig_ts = datetime.strptime(s.time_utc, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        if sig_ts >= report_start:
            report_signals.append(s)

    # Print all trades
    print(f"\n{'='*120}")
    print(f"G3 Signals — Last {lookback_days} days ({report_start.strftime('%Y-%m-%d')} to now)")
    print(f"{'='*120}")
    print(f"  {'Time UTC':>16s} | {'Dir':>5s} | {'Entry':>10s} | {'SL':>10s} | {'TP':>10s} | "
          f"{'RSI':>5s} | {'Trend':>6s} | {'Result':>7s} | {'Exit':>10s} | {'PnL':>7s}")
    print(f"  {'-'*16} | {'-'*5} | {'-'*10} | {'-'*10} | {'-'*10} | "
          f"{'-'*5} | {'-'*6} | {'-'*7} | {'-'*10} | {'-'*7}")

    for s in report_signals:
        result_str = s.result or "PENDING"
        exit_str = f"${s.exit_price:,.2f}" if s.exit_price else "—"
        pnl_str = f"{s.pnl_pct:+.3f}%" if s.pnl_pct is not None else "—"

        print(f"  {s.time_utc:>16s} | {s.direction:>5s} | ${s.entry:>9,.2f} | ${s.sl:>9,.2f} | "
              f"${s.tp:>9,.2f} | {s.rsi:>5.1f} | {s.trend:>+5.2f}% | {result_str:>7s} | "
              f"{exit_str:>10s} | {pnl_str:>7s}")

    # ---- Daily breakdown ----
    print(f"\n{'='*120}")
    print(f"DAILY BREAKDOWN")
    print(f"{'='*120}")
    print(f"  {'Date':>12s} | {'Trades':>6s} | {'W':>3s} | {'L':>3s} | {'TO':>3s} | {'WR':>6s} | {'Gross PnL':>10s} | {'Fees':>6s} | {'Net PnL':>10s}")
    print(f"  {'-'*12} | {'-'*6} | {'-'*3} | {'-'*3} | {'-'*3} | {'-'*6} | {'-'*10} | {'-'*6} | {'-'*10}")

    # Group by day
    from collections import defaultdict
    daily = defaultdict(list)
    for s in report_signals:
        day = s.time_utc[:10]
        daily[day].append(s)

    total_net = 0
    total_trades = 0
    total_wins = 0
    total_losses = 0

    for day in sorted(daily.keys()):
        day_signals = daily[day]
        w = sum(1 for s in day_signals if s.result == "WIN")
        l = sum(1 for s in day_signals if s.result == "LOSS")
        to = sum(1 for s in day_signals if s.result == "TIMEOUT")
        gross = sum(s.pnl_pct for s in day_signals if s.pnl_pct is not None)
        closed = len([s for s in day_signals if s.result != "OPEN"])
        fees = closed * 0.08
        net = gross - fees
        wr = f"{w/(w+l)*100:.0f}%" if w + l > 0 else "—"

        total_net += net
        total_trades += len(day_signals)
        total_wins += w
        total_losses += l

        print(f"  {day:>12s} | {len(day_signals):>6d} | {w:>3d} | {l:>3d} | {to:>3d} | {wr:>6s} | {gross:>+9.3f}% | {fees:>5.2f}% | {net:>+9.3f}%")

    total_wr = f"{total_wins/(total_wins+total_losses)*100:.1f}%" if total_wins + total_losses > 0 else "—"
    print(f"  {'-'*12} | {'-'*6} | {'-'*3} | {'-'*3} | {'-'*3} | {'-'*6} | {'-'*10} | {'-'*6} | {'-'*10}")
    print(f"  {'TOTAL':>12s} | {total_trades:>6d} | {total_wins:>3d} | {total_losses:>3d} |     | {total_wr:>6s} |            |       | {total_net:>+9.3f}%")

    # ---- P&L simulation: $1000 at 10x leverage ----
    print(f"\n{'='*120}")
    print(f"P&L SIMULATION — $1,000 starting capital, 10x leverage")
    print(f"{'='*120}")

    capital = 1000.0
    leverage = 10
    fee_pct = 0.08 / 100  # 0.08% as decimal

    print(f"\n  {'#':>3s} | {'Time':>16s} | {'Dir':>5s} | {'Result':>7s} | {'Price PnL':>9s} | "
          f"{'Position':>10s} | {'$ PnL':>9s} | {'Fee':>7s} | {'Balance':>10s}")
    print(f"  {'-'*3} | {'-'*16} | {'-'*5} | {'-'*7} | {'-'*9} | "
          f"{'-'*10} | {'-'*9} | {'-'*7} | {'-'*10}")

    closed_signals = [s for s in report_signals if s.result in ("WIN", "LOSS", "TIMEOUT")]
    for idx, s in enumerate(closed_signals, 1):
        position = capital * leverage
        pnl_dollar = position * (s.pnl_pct / 100)
        fee_dollar = position * fee_pct
        capital += pnl_dollar - fee_dollar

        print(f"  {idx:>3d} | {s.time_utc:>16s} | {s.direction:>5s} | {s.result:>7s} | {s.pnl_pct:>+8.3f}% | "
              f"${position:>9,.2f} | ${pnl_dollar:>+8.2f} | -${fee_dollar:>5.2f} | ${capital:>9,.2f}")

    print(f"\n  Starting capital:  $1,000.00")
    print(f"  Ending capital:    ${capital:,.2f}")
    print(f"  Net profit:        ${capital - 1000:+,.2f} ({(capital - 1000) / 10:+.1f}%)")
    print(f"  Trades taken:      {len(closed_signals)}")
    print(f"  Avg trades/day:    {len(closed_signals) / lookback_days:.1f}")
