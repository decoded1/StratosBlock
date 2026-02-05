import sys
import os
import pandas as pd

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_data

def test_load_resampled_data():
    filepath = "price_data/BTCUSDT_1m_20250203_20260202.feather"
    print(f"Loading and resampling: {filepath}")

    try:
        df_15m = load_data(filepath, timeframe='15min')
        print("Successfully loaded 15m data.")
        print(f"Shape: {df_15m.shape}")
        print("Head:\n", df_15m.head())

        # Verification
        # Check first candle
        # 1m data start: 00:00.
        # 15m candle 00:00 should cover 00:00 to 00:14 1m bars? Or 00:00 to 00:15 (exclusive).
        # Yes, 00:00, 00:01, ... 00:14.

        # Let's double check with raw load
        df_raw = load_data(filepath, timeframe=None)

        # Manual check of first 15 mins
        chunk = df_raw.iloc[0:15]
        expected_open = chunk.iloc[0]['open']
        expected_close = chunk.iloc[-1]['close']
        expected_high = chunk['high'].max()
        expected_low = chunk['low'].min()
        expected_vol = chunk['volume'].sum()

        actual = df_15m.iloc[0]

        print("\nVerification (First Candle):")
        print(f"Open: Expected {expected_open}, Got {actual['open']}")
        print(f"Close: Expected {expected_close}, Got {actual['close']}")
        print(f"High: Expected {expected_high}, Got {actual['high']}")
        print(f"Low: Expected {expected_low}, Got {actual['low']}")
        print(f"Volume: Expected {expected_vol}, Got {actual['volume']}")

        if (actual['open'] == expected_open and
            actual['close'] == expected_close and
            actual['high'] == expected_high and
            actual['low'] == expected_low):
            print("SUCCESS: Resampling accurate.")
        else:
            print("FAILURE: Resampling mismatch.")

    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    test_load_resampled_data()
