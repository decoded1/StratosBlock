import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.backtester import Backtester

def test_backtester_synthetic():
    # ...
    indices = np.arange(150)
    prices = np.full(150, 100.0)

    # ... (same structure) ...
    # OB at [83.5, 86.5]

    prices[0:11] = np.linspace(120, 100, 11)
    prices[10:21] = np.linspace(100, 110, 11)
    prices[20:31] = np.linspace(110, 70, 11)
    prices[30:41] = np.linspace(70, 90, 11)
    prices[40:51] = np.linspace(90, 80, 11)
    prices[50:61] = np.linspace(80, 100, 11)
    prices[60:71] = np.linspace(100, 85, 11)
    prices[70:81] = np.linspace(85, 105, 11)

    # Pullback to 85 (Deep into OB [83.5, 86.5])
    prices[80:91] = np.linspace(105, 85, 11)

    # Trigger (Close > 86.5)
    prices[90:101] = np.linspace(85, 95, 11)

    # Win
    prices[100:150] = np.linspace(95, 130, 50)

    opens = prices.copy()
    highs = prices.copy()
    lows = prices.copy()
    closes = prices.copy()

    # Red Candle for OB in 40..50
    opens[45] = 86.0
    closes[45] = 84.0
    highs[45] = 86.5
    lows[45] = 83.5

    timestamps = pd.date_range(start='2025-01-01', periods=150, freq='15min')

    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes
    })

    bt = Backtester(df)
    bt.run()

    stats = bt.get_stats()
    print("Backtest Stats:", stats)

    if stats['total_trades'] == 1 and stats['wins'] == 1:
        print("SUCCESS: Trade executed and won.")
    else:
        print("FAILURE.")

if __name__ == "__main__":
    test_backtester_synthetic()
