import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class ZigzagPoint:
    index: int
    value: float
    type: str  # 'high' or 'low'
    confirmation_index: int  # Index where this point was confirmed (trend flip)

class ZigzagIndicator:
    def __init__(self, length: int = 9):
        self.length = length
        self.high_points: List[ZigzagPoint] = []
        self.low_points: List[ZigzagPoint] = []

    def calculate(self, df: pd.DataFrame) -> Tuple[pd.Series, List[ZigzagPoint], List[ZigzagPoint]]:
        """
        Calculates Zigzag trend and swing points.

        Returns:
            trend (pd.Series): 1 for up, -1 for down
            high_points (List[ZigzagPoint]): List of swing highs
            low_points (List[ZigzagPoint]): List of swing lows
        """
        # Ensure df has required columns
        high = df['high'].values
        low = df['low'].values
        n = len(df)

        high_s = pd.Series(high)
        low_s = pd.Series(low)

        highest_high = high_s.rolling(window=self.length, min_periods=1).max().values
        lowest_low = low_s.rolling(window=self.length, min_periods=1).min().values

        to_up = high >= highest_high
        to_down = low <= lowest_low

        trend = np.ones(n, dtype=int)

        last_to_up_idx = -1
        last_to_down_idx = -1

        self.high_points = []
        self.low_points = []

        curr_trend = 1

        for i in range(n):
            is_to_up = to_up[i]
            is_to_down = to_down[i]

            prev_trend = curr_trend

            if curr_trend == 1 and is_to_down:
                curr_trend = -1
            elif curr_trend == -1 and is_to_up:
                curr_trend = 1

            trend[i] = curr_trend

            if curr_trend != prev_trend:
                if curr_trend == 1:
                    # Trend changed from -1 to 1 (Down to Up)
                    # We need lowest low since last to_up
                    if last_to_up_idx != -1:
                        start_search = last_to_up_idx
                        if start_search < 0: start_search = 0

                        window_lows = low[start_search : i+1]
                        min_val = np.min(window_lows)
                        min_rel_idx = np.argmin(window_lows)
                        min_abs_idx = start_search + min_rel_idx

                        # Confirmed at i
                        self.low_points.append(ZigzagPoint(min_abs_idx, min_val, 'low', confirmation_index=i))

                elif curr_trend == -1:
                    # Trend changed from 1 to -1 (Up to Down)
                    # We need highest high since last to_down
                    if last_to_down_idx != -1:
                        start_search = last_to_down_idx
                        if start_search < 0: start_search = 0

                        window_highs = high[start_search : i+1]
                        max_val = np.max(window_highs)
                        max_rel_idx = np.argmax(window_highs)
                        max_abs_idx = start_search + max_rel_idx

                        # Confirmed at i
                        self.high_points.append(ZigzagPoint(max_abs_idx, max_val, 'high', confirmation_index=i))

            if is_to_up:
                last_to_up_idx = i
            if is_to_down:
                last_to_down_idx = i

        return pd.Series(trend, index=df.index), self.high_points, self.low_points
