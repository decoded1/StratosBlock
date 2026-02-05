# Data-Driven Strategy Research Findings

## Dataset
- **Pair**: BTC/USDT
- **Source**: 1-minute candles, 525,600 bars
- **Period**: Feb 2025 – Feb 2026 (365 days)
- **Primary TF**: 5-minute (105,120 bars)
- **Secondary TFs**: 10-minute, 15-minute
- **Train/Test split**: First half / second half (midpoint bar)

---

## Phase 1: Broad 15m Exploration (`explore_data.py`)

Explored return distributions, autocorrelation, volatility regimes, time-of-day, and basic patterns on 15-minute data.

### Key findings:
- **Fat-tailed returns**: Kurtosis 15.3 — extreme moves far more common than normal distribution
- **Zero autocorrelation**: Single-bar momentum is useless
- **Volatility clusters**: High ATR regime → 22.4% chance of 2%+ move in 4h (vs 2% in low vol)
- **Time-of-day**: 13:00–17:00 UTC (US session) has 2x candle range, 2.7x volume, but NO directional bias
- **Consecutive candle streaks**: Appeared to show 55.9% reversal — later debunked (see Phase 2)

---

## Phase 2: Streak Deep Dive (`explore_streaks.py`)

Corrected a tautological bug in streak analysis. The original method found where streaks END, making reversal rates ~100% by definition. Fixed with forward-looking methodology.

### Corrected results:
| Streak | Rev% (1 bar) | Edge vs 50% | Signals |
|--------|-------------|-------------|---------|
| GREEN 3 | 52.4% | +2.4% | 3,900 |
| GREEN 4 | 54.0% | +4.0% | 1,716 |
| GREEN 7 | 58.9% | +8.9% | 129 |
| RED 3 | 51.9% | +1.9% | 3,928 |
| RED 7 | 48.9% | -1.1% | 184 |

### Verdict: NOT TRADEABLE
- Edge is 2–4% above 50% — consumed by fees
- Red streaks have essentially no edge
- Edge dies by 8–16 bars
- MFE ≈ MAE (no systematic profit opportunity)

---

## Phase 3: Broad Pattern Exploration on 15m (`explore_patterns.py`)

Tested 10 pattern families across 35,000 15m bars.

### Pattern Rankings:

#### Tier 1 — Strong + Train/Test Consistent:
| Pattern | Direction | 1-bar | 8-bar | 16-bar | N | T/T Gap |
|---------|-----------|-------|-------|--------|------|---------|
| Near 24h LOW (<10%) | UP | 55.6% | 57.0% | 56.8% | 2,387 | +1.5% |
| Near 24h HIGH (>90%) | DOWN | 55.4% | 55.5% | 58.2% | 3,039 | -3.0% |

#### Tier 2 — Interesting but limited:
- Volume spike 1-bar reversal: consistent but ~2% edge, 1-bar only
- Huge red candle (>3x ATR): 57.1% continuation at 4 bars (161 signals)

#### Tier 3 — FAILED Validation:
- **RSI extremes**: 51.3% train → 42.2% test (completely unreliable)
- **EMA distance**: 65.1% train → 45.6% test (massive overfit)
- **Candle morphology** (hammer, doji, engulfing): all near 50%
- **Volatility squeeze**: no directional power
- **Round numbers**: no meaningful effect
- **MTF trend confluence (1h+4h)**: only 51.1% directional

---

## Phase 4: 5-Minute Exploration (`explore_5m.py`)

Re-tested all patterns on the primary 5m timeframe.

### Signal 1: 24h Range Position (Mean Reversion at Extremes)
| Lookback | Signal | 5m | 15m | 30m | 1h | 4h | N | T/T |
|----------|--------|-----|-----|-----|-----|-----|------|-----|
| 24h | LOW <10% | 52.0% | 54.2% | 55.4% | 56.0% | 56.7% | 6,802 | 55.2→56.6 |
| 24h | HIGH >90% | 53.2% | 54.3% | 55.1% | 55.8% | 58.2% | 8,689 | 54.5→57.3 |
| 48h | LOW <10% | 51.8% | 53.5% | 55.2% | 56.5% | 58.6% | 6,391 | 57.1→56.0 |
| 48h | HIGH >90% | 52.8% | 53.4% | 54.1% | 54.7% | 55.4% | 9,188 | 52.1→57.8 |

**Edge grows with holding time** — peaks at 2–4 hours. This is a slower signal, not a scalp.

### Signal 2: 1h Trend Context (Strongest Raw Signal)
| Condition | 15m | 30m | 1h | N |
|-----------|-----|-----|-----|------|
| 1h bullish (close > EMA20+0.3%) | 55.3% | 57.0% | 55.8% | 33,576 |
| 1h bearish (close < EMA20-0.3%) | 55.6% | 56.6% | 55.5% | 31,992 |

Massive sample, strong edge. Trade with the 1h trend.

### Signal 3: 15m RSI Momentum (CONTINUATION, not reversal!)
| Condition | 5m | 15m | Implication |
|-----------|-----|-----|-------------|
| 15m RSI > 70 | 57.9% UP | 56.1% UP | Momentum continues |
| 15m RSI < 30 | 61.4% DOWN | 58.3% DOWN | Momentum continues |

This is counterintuitive — extreme RSI predicts CONTINUATION on 5m, not reversal. Fades after ~30m.

### Signal 4: Displacement Candle Reversal
| Candle | 5m reversal | 15m reversal | N |
|--------|-------------|-------------|-----|
| Huge green (>3x ATR) | 56.7% down | 58.5% down | 547 |
| Huge red (>3x ATR) | 56.1% up | 56.3% up | 551 |

Strong 1-bar reversal after extreme candles. 75% retrace into body within 1 hour.

### Cross-Timeframe Consistency (24h range position):
| TF | LOW 1h | LOW 4h | HIGH 1h | HIGH 4h |
|----|--------|--------|---------|---------|
| 5m | 56.0% | 56.7% | 55.8% | 58.2% |
| 10m | 56.1% | 57.0% | 55.7% | 57.9% |
| 15m | 55.5% | 56.8% | 55.4% | 58.2% |

Rock-solid across all three timeframes.

---

## Phase 5: Quality Profiling (`explore_5m_quality.py`)

Deep analysis of what differentiates winning vs losing signals within the range-position signal set. Targeting 2–3 trades/day.

### Winner vs Loser Properties:

**LONG winners (near 24h low):**
- 1h trend less bearish (–1.32% vs –1.64%) (***)
- Extreme set longer ago (3.27h vs 2.89h) (***)

**SHORT winners (near 24h high):**
- 1h trend less bullish (+1.10% vs +1.34%) (***)
- Extreme set more recently (2.99h vs 3.44h) (***)
- Slower approach to resistance (***)
- More bars consolidating in zone (8.3 vs 7.1) (***)

### Best Individual Filters:

**LONG:**
| Filter | WR | /day | Train | Test | Gap |
|--------|-----|------|-------|------|-----|
| extreme > 8h old | 59.6% | 2.4 | 59.2% | 59.9% | +0.6% |
| extreme > 12h old | 60.1% | 1.8 | 60.4% | 59.9% | -0.5% |
| range_width > 1.5% | 56.6% | 17.0 | 56.6% | 56.5% | -0.1% |
| London session | 57.0% | 3.2 | 54.8% | 59.7% | +5.0% |
| NOT Asia | 56.7% | 13.8 | 54.9% | 58.5% | +3.6% |

**SHORT:**
| Filter | WR | /day | Train | Test | Gap |
|--------|-----|------|-------|------|-----|
| bars_in_zone >= 12 | 58.2% | 5.4 | 57.6% | 58.9% | +1.3% |
| extreme < 4h old | 57.0% | 18.7 | 56.3% | 57.8% | +1.5% |
| slow approach (<-0.1%) | 57.2% | 1.7 | 57.9% | 56.6% | -1.3% |
| signal red confirmation | 56.5% | 8.6 | 54.7% | 58.6% | +3.9% |

### Key Insight: Long/Short Asymmetry
- **LONGS work best at OLD support** (low set 8+ hours ago → "validated" level)
- **SHORTS work best at FRESH resistance + consolidation** (sitting at high 12+ bars)
- These are different market dynamics — accumulation vs distribution

### Filter Stacking Paradox
Combining multiple filters almost always HURTS WR compared to using the single best filter. This suggests the signals are capturing overlapping information and splitting them further just reduces sample size without improving quality.

### Entry Timing
First touch vs return visits to the extreme zone shows NO meaningful difference (~55–56% both). The sequence position within a visit episode doesn't matter.

---

## MFE/MAE Profile (5m entries)

| Signal | Horizon | MFE mean | MAE mean | MFE/MAE |
|--------|---------|----------|----------|---------|
| 24h LOW long | 1h | 0.420% | 0.458% | 0.92 |
| 24h LOW long | 4h | 0.758% | 0.899% | 0.84 |
| 24h HIGH short | 1h | 0.317% | 0.327% | 0.97 |
| 24h HIGH short | 4h | 0.644% | 0.639% | 1.01 |

**The edge is thin** — MFE barely exceeds MAE. This means:
- Risk management is critical
- Need favorable R:R setup (not just WR)
- SL placement matters enormously

---

## Summary of Exploitable Edges

1. **24h Range Position** — strongest, most robust, best train/test
2. **1h Trend Context** — strongest raw signal by sample size
3. **Old Support Retest (Longs)** — 60% WR at 2/day, train/test consistent
4. **Resistance Consolidation (Shorts)** — 58% WR at 5/day
5. **15m RSI Momentum** — counterintuitive continuation signal
6. **Displacement Reversal** — 1-bar only, useful for timing

---

## What DOESN'T Work on BTC 5m/15m

- Consecutive candle streak reversal (2–4% edge, consumed by fees)
- RSI overbought/oversold reversal (fails train/test)
- EMA distance mean reversion (fails train/test)
- Candle pattern recognition (hammer, engulfing, doji — all ~50%)
- Bollinger Band squeeze (no directional power)
- Round number support/resistance (no effect)
- Multi-timeframe trend stacking (1h+4h aligned = 51%, useless)
- Volume dry-up/spike as standalone (1-bar effect only)
- **Range position mean-reversion as standalone entry** (55-58% directional accuracy does NOT survive any SL/TP configuration — path too noisy, SL gets eaten before edge materializes)

---

## Phase 6: A/B Testing — Strategy Logic Combinations

### Round 1 (`ab_test.py`) — 28 strategy configs

**Critical discovery**: The 55-58% directional accuracy from range position does NOT translate to profitable trades with fixed SL/TP. Every range-position configuration loses money regardless of:
- R:R ratio (0.5 to 3.0)
- SL method (ATR, range boundary, fixed %)
- Exit type (TP, time-based, timeout)
- Filters (old support, zone consolidation, etc.)

**Only profitable strategy**: 1h trend following (E1) — 45.5% WR, PF 1.62, Net +48.5% over 365 days.

### Round 2 (`ab_test_r2.py`) — 100+ configs across 5 groups

#### Top Strategies (targeting 2-3 trades/day):

| Strategy | Logic | /day | WR | PF | Net PnL | Train→Test Gap |
|----------|-------|------|-----|-----|---------|---------------|
| **G3** | 1h trend + RSI<40 pullback | **2.3** | 51.4% | **2.24** | +57.4% | -2.5% |
| **G5** | Strong trend(>0.5%) + EMA pullback | **3.8** | 49.6% | 2.03 | **+92.3%** | -3.7% |
| **G2** | 1h trend + EMA pullback | 5.6 | 47.8% | 1.84 | +66.7% | **-1.4%** |
| G1 (gap=360m) | Pure 1h trend, wide gap | 3.2 | 54.9% | 1.98 | +45.6% | — |
| G4 | Trend + deep RSI(<30) | 0.3 | 55.0% | 2.71 | +9.8% | +1.6% |

#### SL/TP Optimization (Group J):
- **Wider SL (2.0 ATR) + higher R:R (2.0-3.0)** is optimal for trend-following
- Best raw PnL: SL=2.0ATR, RR=3.0 → Net +172.2% (but 8.3/day, 589 timeouts)
- Trends need room to breathe; tight SL kills the edge

#### Hybrid Confluence (Group I) — Incredible but rare:
| Hybrid | WR | PF | Trades/year |
|--------|-----|-----|------------|
| 1h trend + range 20% + RR 3.0 | 86.7% | 44.9 | 30 |
| 1h trend + range 30% + EMA pullback | 92.2% | 28.6 | 64 |
| 1h trend + range 30% + RSI pullback | 93.1% | 21.0 | 28 |

These fire only 0.1-0.2/day but have 86-93% WR. Represent "perfect storm" confluence.

### The Winning Formula

**G3: 1h Trend + RSI Pullback**
```
LONG:  1h trend > +0.3% AND 5m RSI < 40
SHORT: 1h trend < -0.3% AND 5m RSI > 60
SL:    1.5x ATR
TP:    2:1 R:R
Hold:  max 4 hours
Gap:   min 60 minutes between trades
```
- 2.3 trades/day, 51.4% WR, PF 2.24, Net +57.4%/year
- Avg win: +0.49%, Avg loss: -0.25%
- Train WR 52.7% → Test WR 50.2% (stable)

### Round 3 (`ab_test_r3.py`) — Deep Parameter Refinement

Swept RSI thresholds (25-50), trend strengths (0.3-1.0%), SL/TP combinations, time-of-day filters, and max hold times across G3 and G5 strategies. Full monthly breakdown, drawdown, and long/short analysis.

#### Top Configurations (2-3 trades/day target):

| Config | /day | WR | PF | Net PnL | Win Months | Max DD |
|--------|------|-----|-----|---------|------------|--------|
| **G3 RSI<40 SL=1.5 RR=2.0** | 2.3 | 51.4% | 2.24 | +57.4% | 12/13 | 3.98% |
| **G3 RSI<40 SL=2.0 RR=3.0** | 2.1 | 31.0% | 1.85 | +99.1% | **13/13** | 6.26% |
| **G5 trend>0.5 SL=2.0 RR=2.5** | 3.9 | 36.4% | 1.75 | +150.8% | **13/13** | 5.51% |

#### Key Refinement Findings:
- **RSI threshold**: RSI<40 is the sweet spot — tighter (RSI<30) kills frequency, looser (RSI<50) dilutes quality
- **Trend strength**: 0.3% minimum works; 0.5%+ gives fewer but higher-quality signals
- **Time-of-day**: Excluding Asia session (0-7 UTC) improves G3 WR from 51.4% to 54.8%
- **Long/Short asymmetry**: Shorts slightly outperform longs across all strategies
- **Max hold**: 4h is optimal; shorter holds miss trend extensions, longer adds noise

#### Strategy Tradeoff:
- **G3 Conservative** (SL=1.5, RR=2.0): Best risk-adjusted — lowest drawdown, highest WR, most consistent
- **G3 Aggressive** (SL=2.0, RR=3.0): Best for compounding — 13/13 months profitable, nearly 2x returns
- **G5** (SL=2.0, RR=2.5): Highest raw PnL — more trades, more exposure, highest returns

---

### Round 4: Live Forward Test (`live_check.py`) — 7 days (Jan 29 – Feb 5 2026)

Fetched live 1m data from Phemex API and ran G3 Conservative (SL=1.5, RR=2.0) on the most recent 7 days.

#### Results:
| Metric | Backtest (365d) | Live (7d) |
|--------|----------------|-----------|
| Trades/day | 2.3 | 3.9 |
| Win Rate | 51.4% | 48.0% (12W/13L) |
| Profit Factor | 2.24 | ~1.2 |
| Net PnL (1x) | +57.4%/yr | +1.97%/wk |
| Net PnL ($1k @ 10x) | — | +$132 (+13.2%) |
| Max drawdown | 3.98% | ~5% |

#### Concerns:
1. **Profit concentrated in 1 trade** — Feb 4 short (+$199) accounts for ~150% of total profit. Without it, essentially flat.
2. **Sub-50% WR in practice** — 48% over 7 days vs backtested 51.4%. Small sample, but not confidence-inspiring.
3. **More trades than expected** — 3.9/day vs 2-3/day target. More exposure for marginal returns.
4. **Crash week underperformance** — BTC dropped from $88k to $64k. A predominantly short strategy should have printed harder during this. +13% at 10x during a 27% crash is underwhelming.
5. **Overfitting risk confirmed** — Parameter sweeps were done on full dataset before train/test split. The specific parameter values (RSI<40, trend>0.3%, SL=1.5 ATR, RR=2.0) may be overfit to the backtest period.

#### Verdict:
Strategy has a real directional edge (trend-following works) but the specific parameterization doesn't hold up convincingly on fresh data. Worth keeping as a building block but not production-ready as-is.

---

### Why Trend-Following Beats Mean-Reversion on 5m BTC:
1. **Trends extend** — when 1h is trending, 5m moves in that direction can exceed 2-3x ATR
2. **Mean-reversion caps out** — range-extreme bounces are real but magnitude is tiny (~0.3% MFE at 1h)
3. **SL tolerance** — trend-following can use wider SL because the direction is persistent; mean-reversion signals are too noisy for any fixed SL
4. **R:R alignment** — 2:1+ R:R naturally suits trend-following (few big wins > many small losses)
