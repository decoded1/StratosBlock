import sys
import os
import pandas as pd
from dataclasses import dataclass

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.indicators.zigzag import ZigzagPoint
from src.indicators.msb_ob import OrderBlock
from src.strategy.improved_strategy import ImprovedStrategy

def test_trend_confirmation():
    print("Testing Trend Confirmation Logic...")

    # We need to provide confirmation_index.
    # Assume points confirmed immediately for simple logic test,
    # but we will test filtering.

    highs = [
        ZigzagPoint(0, 100, 'high', 5),
        ZigzagPoint(20, 110, 'high', 25),
        ZigzagPoint(40, 120, 'high', 45)
    ]
    lows = [
        ZigzagPoint(10, 80, 'low', 15),
        ZigzagPoint(30, 90, 'low', 35),
        ZigzagPoint(50, 100, 'low', 55)
    ]

    ob_bull = OrderBlock('BULL', 100, 99, creation_index=60, ob_candle_index=55)

    # Test valid case at index 60 (All confirmed)
    is_valid = ImprovedStrategy.check_trend_confirmation(ob_bull, highs, lows, 60)
    print(f"Case 1 (Valid Bull): Expected True, Got {is_valid}")

    # Test filtering: Look at index 40.
    # Confirmed points:
    # Highs: (0, 100, 5), (20, 110, 25). (40, 120, 45) -> NOT confirmed yet at 40.
    # Lows: (10, 80, 15), (30, 90, 35).
    # So we have 2 Highs, 2 Lows.
    # We need 3 of each for the logic (l2, h2, l1, h1, l0, h0).
    # Wait, my logic checks indices -1, -2, -3.
    # If len < 3, returns False.
    # So at index 40, we have 2 Highs. Should return False.

    is_valid_early = ImprovedStrategy.check_trend_confirmation(ob_bull, highs, lows, 40)
    print(f"Case 2 (Early Check): Expected False (Not enough points), Got {is_valid_early}")

    highs_bad = [
        ZigzagPoint(0, 110, 'high', 5),
        ZigzagPoint(20, 100, 'high', 25),
        ZigzagPoint(40, 110, 'high', 45)
    ]
    lows_bad = [
        ZigzagPoint(10, 90, 'low', 15),
        ZigzagPoint(30, 80, 'low', 35),
        ZigzagPoint(50, 90, 'low', 55)
    ]

    is_valid_bad = ImprovedStrategy.check_trend_confirmation(ob_bull, highs_bad, lows_bad, 60)
    print(f"Case 3 (Broken Trend): Expected False, Got {is_valid_bad}")

if __name__ == "__main__":
    test_trend_confirmation()
