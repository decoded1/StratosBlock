import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.indicators.zigzag import ZigzagIndicator, ZigzagPoint
from src.indicators.msb_ob import MSBOBDetector

def test_msb_ob_synthetic():
    indices = np.arange(70)
    prices = np.full(70, 100.0)

    # 0..10: Up to 110
    prices[0:11] = np.linspace(100, 110, 11)
    # 10..20: Down to 100
    prices[10:21] = np.linspace(110, 100, 11)
    # 20..30: Up to 105
    prices[20:31] = np.linspace(100, 105, 11)
    # 30..40: Down to 90
    prices[30:41] = np.linspace(105, 90, 11)
    # 40..60: Up to 115
    prices[40:61] = np.linspace(90, 115, 21)

    opens = prices.copy()
    highs = prices.copy()
    lows = prices.copy()
    closes = prices.copy()

    # Bearish OB candidate at 25 (Green: Open < Close)
    opens[25] = 102.0
    closes[25] = 103.0
    highs[25] = 103.5
    lows[25] = 101.5

    # Bullish OB candidate at 35 (Red: Open > Close)
    opens[35] = 98.0
    closes[35] = 97.0
    highs[35] = 98.5
    lows[35] = 96.5

    df = pd.DataFrame({
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes
    })

    zz = ZigzagIndicator(length=3)
    trend, highs, lows_pts = zz.calculate(df)

    msb = MSBOBDetector(fib_factor=0.33)
    obs = msb.detect(df, trend, highs, lows_pts)

    print("\nDetected Order Blocks:")
    for ob in obs:
        print(ob)

    found_bear = False
    for ob in obs:
        if ob.type == 'BEAR' and ob.ob_candle_index == 25:
            found_bear = True

    found_bull = False
    for ob in obs:
        if ob.type == 'BULL' and ob.ob_candle_index == 35:
            found_bull = True

    if found_bear and found_bull:
        print("SUCCESS: Both OBs detected.")
    else:
        print("FAILURE: Missing OBs.")

if __name__ == "__main__":
    test_msb_ob_synthetic()
