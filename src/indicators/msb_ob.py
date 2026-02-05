import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
from .zigzag import ZigzagPoint

@dataclass
class OrderBlock:
    type: str  # 'BULL' or 'BEAR'
    top: float
    bottom: float
    creation_index: int
    ob_candle_index: int  # The specific candle forming the OB
    broken_index: Optional[int] = None

class MSBOBDetector:
    def __init__(self, fib_factor: float = 0.33):
        self.fib_factor = fib_factor
        self.order_blocks: List[OrderBlock] = []

    def detect(self, df: pd.DataFrame, trend: pd.Series,
               high_points: List[ZigzagPoint], low_points: List[ZigzagPoint]) -> List[OrderBlock]:
        """
        Detects Order Blocks based on MSB logic.
        """

        # We need to reconstruct the state of h0/h1/l0/l1 as we iterate
        # high_points/low_points are lists. We can pop them or use index pointers.
        # But we need to know WHICH point matches the current trend change.
        # Zigzag points are added when trend changes.

        # Let's map trend change indices to the points.
        # When trend -1 -> 1: A Low Point was just finalized (l0).
        # When trend 1 -> -1: A High Point was just finalized (h0).

        # To do this safely, we can iterate through the points and the trend changes together.
        # Or easier: iterate trend changes, and pull from the lists.

        trend_diff = trend.diff()
        change_indices = trend_diff[trend_diff != 0].index.tolist()

        # We need efficient access to OHLC
        opens = df['open'].values
        closes = df['close'].values
        highs = df['high'].values
        lows = df['low'].values

        # Pointers to the points lists
        # Assuming high_points/low_points are sorted by index
        # But wait, Zigzag detector appends them in chronological order of DETECTION.
        # Which is chronological order of trend flips.

        h_ptr = 0
        l_ptr = 0

        # We need history of points: l0 (curr), l1 (prev), h0 (curr), h1 (prev)
        # Lists store them.
        # l_points_seen = []
        # h_points_seen = []

        # Initial State
        market = 1 # Default

        # Active OBs tracking for invalidation
        # We can verify invalidation after detection or during the loop?
        # Doing it bar-by-bar is best for accuracy but slow in Python loop.
        # Hybrid: Detect all OBs first, then run a pass for invalidation?
        # Or just return all created OBs, and let the Strategy Engine handle invalidation?
        # The Strategy Engine iterates bar-by-bar anyway.
        # So providing a list of "Created OBs" is sufficient.
        # The Strategy can check "is this OB broken?" at current bar.

        # However, to match 'market' logic correctly, we need to track 'market' state accurately.

        detected_obs = []

        # Helper to get safe history
        # We need l0, l1.
        # If we just added a low, that is l0. The one before is l1.

        # Lists to store the points that have been "revealed" so far
        current_highs = []
        current_lows = []

        # We iterate through the trend changes.
        # BUT, wait. Order Block creation scans candles.
        # And Strategy Engine needs to know about OBs immediately.
        # I will return the list of OBs with their 'creation_index'.

        for idx in change_indices:
            if pd.isna(trend_diff[idx]): continue
            idx = int(idx)

            new_trend = trend[idx]

            # Update Points
            # If new_trend == 1 (Up), we just finished a Down move.
            # A Low Point was formed.
            if new_trend == 1:
                # Consume one low point
                if l_ptr < len(low_points):
                    current_lows.append(low_points[l_ptr])
                    l_ptr += 1
            elif new_trend == -1:
                # Consume one high point
                if h_ptr < len(high_points):
                    current_highs.append(high_points[h_ptr])
                    h_ptr += 1

            # Need at least 2 highs and 2 lows to do logic properly?
            # Logic: l0, l1, h0, h1.
            if len(current_lows) < 2 or len(current_highs) < 2:
                continue

            l0 = current_lows[-1]
            l1 = current_lows[-2]
            h0 = current_highs[-1]
            h1 = current_highs[-2]

            # Logic for Market State
            # market := market == 1 and l0 < l1 and l0 < l1 - math.abs(h0 - l1) * fib_factor ? -1 : ...

            # Note: The Pine script compares VALUES.
            # l0 < l1 (current low lower than previous low)

            l0_val = l0.value
            l1_val = l1.value
            h0_val = h0.value
            h1_val = h1.value

            # Check for Bearish MSB (1 -> -1)
            if market == 1:
                # Condition: Lower Low AND significantly lower
                diff = abs(h0_val - l1_val) * self.fib_factor
                if l0_val < l1_val and l0_val < (l1_val - diff):
                    market = -1
                    # Create Bearish OB (Be-OB)
                    # Range: l1i to h0i
                    # Pine: for i=l1i to h0i.
                    # Finds last Green Candle (open < close).

                    start_search = min(l1.index, h0.index) # Should be l1.index usually?
                    end_search = max(l1.index, h0.index)

                    # Actually structure is h1 -> l1 -> h0 -> l0
                    # l1 is the low that got broken. h0 is the peak before the break.
                    # Range should be l1 to h0.
                    # l1 happened before h0.

                    # Search range [l1.index, h0.index]
                    # We want the LAST Green candle (closest to h0).

                    candidate_idx = -1
                    # Iterate backwards from h0.index to l1.index
                    for k in range(h0.index, l1.index - 1, -1):
                        if opens[k] < closes[k]: # Green
                            candidate_idx = k
                            break # Found the last one

                    if candidate_idx != -1:
                        # Create Be-OB
                        # Box top=high, bottom=low of that candle
                        ob = OrderBlock(
                            type='BEAR',
                            top=highs[candidate_idx],
                            bottom=lows[candidate_idx],
                            creation_index=idx, # Created NOW (at trend flip)
                            ob_candle_index=candidate_idx
                        )
                        detected_obs.append(ob)

            # Check for Bullish MSB (-1 -> 1)
            elif market == -1:
                # Condition: Higher High AND significantly higher
                diff = abs(h1_val - l0_val) * self.fib_factor
                if h0_val > h1_val and h0_val > (h1_val + diff):
                    market = 1
                    # Create Bullish OB (Bu-OB)
                    # Range: h1i to l0i
                    # Structure: l1 -> h1 -> l0 -> h0 (breakout)
                    # h1 is the high broken. l0 is the low before breakout.
                    # Range h1 to l0.

                    # Search last Red Candle (open > close)

                    start_search = min(h1.index, l0.index)
                    end_search = max(h1.index, l0.index)

                    candidate_idx = -1
                    # Iterate backwards from l0.index to h1.index
                    for k in range(l0.index, h1.index - 1, -1):
                        if opens[k] > closes[k]: # Red
                            candidate_idx = k
                            break

                    if candidate_idx != -1:
                        # Create Bu-OB
                        ob = OrderBlock(
                            type='BULL',
                            top=highs[candidate_idx],
                            bottom=lows[candidate_idx],
                            creation_index=idx,
                            ob_candle_index=candidate_idx
                        )
                        detected_obs.append(ob)

        return detected_obs
