# MSB + Order Block Trading Strategy

This document outlines the "Market Structure Break (MSB) + Order Block" trading strategy. This strategy combines structural analysis with supply/demand zones to identify high-probability entries.

## Strategy Overview
- **Timeframe:** 15 Minute (M15)
- **Primary Asset:** Tested on ETH/USDT
- **Performance:** 76% Win Rate (Improved Version)
- **Risk/Reward:** 1:1.5

## Required Indicators
- **Name:** Market Structure Break and Order Block
- **Author:** EmreKb
- **Source:** [MSB_OB_Indicator.pine](./MSB_OB_Indicator.pine)
- **Components:**
    - **MSB Labels:** Red/Green labels indicating Market Structure Breaks.
    - **Order Blocks:** Red (Bearish) and Green (Bullish) boxes representing support/resistance zones.
    - **Zigzag:** Used to identify swing highs and swing lows for structural confirmation.

---

## 1. The Base Strategy (54% Win Rate)

### Long Entry Rules
1. **Zone Entry:** Price must cross and close *into* a Bullish Order Block (Green box).
2. **Trigger:** A subsequent candlestick must cross and close *above* the Bullish Order Block.
3. **Execution:** Place a buy order at the close of the trigger candle.

### Short Entry Rules
1. **Zone Entry:** Price must cross and close *into* a Bearish Order Block (Red box).
2. **Trigger:** A subsequent candlestick must cross and close *below* the Bearish Order Block.
3. **Execution:** Place a sell order at the close of the trigger candle.

### Risk Management (Base)
- **Stop Loss:** Set at the recent swing low (Long) or swing high (Short).
- **Take Profit:** 1.5x the risk (1:1.5 RRR).

---

## 2. The Improved Strategy (76% Win Rate)

The major flaw in the base strategy is taking trades against the prevailing trend. The improved version adds a **Trend Confirmation** rule using the Zigzag component.

### Improved Long Entry Rules
1. **Zone Entry:** Price action must enter the Bullish Order Block zone.
2. **Trend Confirmation (Crucial):** Before the breakout, the price action must form at least **two higher highs and two higher lows**. This confirms an established uptrend.
3. **Breakout:** Candlestick must cross and close above the zone.
4. **Invalidation:** If the price breaks below the most recent higher low during a pullback, the setup is automatically invalid.
5. **Clear Path:** Ensure there is enough "room" for the Take Profit to be hit before price reaches the next Bearish Order Block.

### Improved Short Entry Rules
1. **Zone Entry:** Price action must enter the Bearish Order Block zone.
2. **Trend Confirmation (Crucial):** Before the breakout, the price action must form at least **two lower lows and two lower highs**. This confirms an established downtrend.
3. **Breakout:** Candlestick must cross and close below the zone.
4. **Invalidation:** If the price breaks above the most recent lower high before the signal, the setup is automatically invalid.

### Risk Management (Improved)
- **Stop Loss:** Slightly below the recent swing low (Long) or slightly above the recent swing high (Short).
- **Take Profit:** Maintain the 1.5x risk target.

---

## Backtesting Results Comparison

| Metric | Base Strategy | Improved Strategy |
| :--- | :--- | :--- |
| **Win Rate** | 54% | 76% |
| **Profit Factor** | 1.76 | 4.75 |
| **Max Drawdown** | 13.32% | Significantly Reduced |
| **Consecutive Wins** | 6 | 16 |

## Final Notes on Execution
- **Patience:** The improved version requires more confirmation, meaning fewer trades but significantly higher quality.
- **Market Structure:** Always analyze the market structure (higher highs/lower lows) using the Zigzag before looking for the Order Block entry.
- **Trend Strength:** If the price action breaks the previous structure (e.g., breaks a lower high in a downtrend), the trend is deemed weak, and the trade should be avoided.
