import pandas as pd
import numpy as np
from typing import List, Optional
from dataclasses import dataclass
from ..indicators.zigzag import ZigzagPoint
from ..indicators.msb_ob import OrderBlock

class ImprovedStrategy:
    """
    Implements the Improved MSB + OB Strategy logic.
    """

    @staticmethod
    def check_trend_confirmation(ob: OrderBlock,
                                 high_points: List[ZigzagPoint],
                                 low_points: List[ZigzagPoint],
                                 current_index: int) -> bool:
        """
        Checks if the trend is confirmed (2 HH and 2 HL for Bullish, 2 LL and 2 LH for Bearish).
        We check the Zigzag history up to `current_index`.
        Uses `confirmation_index` to prevent lookahead bias.

        Args:
            ob: The Order Block.
            high_points: List of all high points.
            low_points: List of all low points.
            current_index: The current bar index.

        Returns:
            bool: True if trend is confirmed.
        """

        # Filter points that were CONFIRMED at or before current_index
        valid_highs = [p for p in high_points if p.confirmation_index <= current_index]
        valid_lows = [p for p in low_points if p.confirmation_index <= current_index]

        if ob.type == 'BULL':
            if len(valid_highs) < 3 or len(valid_lows) < 3:
                return False

            h0 = valid_highs[-1]
            h1 = valid_highs[-2]
            h2 = valid_highs[-3]

            l0 = valid_lows[-1]
            l1 = valid_lows[-2]
            l2 = valid_lows[-3]

            cond1 = (h0.value > h1.value) and (l0.value > l1.value)
            cond2 = (h1.value > h2.value) and (l1.value > l2.value)

            return cond1 and cond2

        elif ob.type == 'BEAR':
            if len(valid_highs) < 3 or len(valid_lows) < 3:
                return False

            l0 = valid_lows[-1]
            l1 = valid_lows[-2]
            l2 = valid_lows[-3]

            h0 = valid_highs[-1]
            h1 = valid_highs[-2]
            h2 = valid_highs[-3]

            cond1 = (l0.value < l1.value) and (h0.value < h1.value)
            cond2 = (l1.value < l2.value) and (h1.value < h2.value)

            return cond1 and cond2

        return False
