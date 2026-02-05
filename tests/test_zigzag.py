import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.indicators.zigzag import ZigzagIndicator

def test_zigzag_synthetic():
    indices = range(60)
    highs = []
    lows = []

    for i in indices:
        if i < 20:
            # Up
            base = 100 + i
        elif i < 40:
            # Down
            base = 120 - (i - 20)
        else:
            # Up
            base = 100 + (i - 40)

        highs.append(base + 1)
        lows.append(base - 1)

    df = pd.DataFrame({
        'high': highs,
        'low': lows
    })

    zz = ZigzagIndicator(length=5)
    trend, high_points, low_points = zz.calculate(df)

    print("Trend changes:")
    print(trend.diff()[trend.diff() != 0])

    print("\nHigh Points detected:")
    for p in high_points:
        print(f"Index: {p.index}, Value: {p.value}, Confirmed at: {p.confirmation_index}")

    print("\nLow Points detected:")
    for p in low_points:
        print(f"Index: {p.index}, Value: {p.value}, Confirmed at: {p.confirmation_index}")

    # Validation
    # High at 20. Confirmed at trend flip to down.
    # Trend flips down at 25? (See prev run: Trend diff at 22 is -2.0)
    # Wait, Trend diff at 22. So trend flip happened at 22.
    # So Confirmation Index should be 22.

    # Low at 40. Confirmed at trend flip to up.
    # Trend diff at 42. Confirmation Index 42.

if __name__ == "__main__":
    test_zigzag_synthetic()
