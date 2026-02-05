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
