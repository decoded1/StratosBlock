import sys
import os
import pandas as pd

# Add src to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.data_loader import load_data
from src.backtester import Backtester

def main():
    filepath = "price_data/BTCUSDT_1m_20250203_20260202.feather"
    print(f"Loading data from {filepath}...")

    try:
        # Load and Resample to 15m
        df = load_data(filepath, timeframe='15min')
        print(f"Data Loaded. Shape: {df.shape}")

        # Run Backtest
        print("Initializing Backtester...")
        bt = Backtester(df)

        print("Running Simulation... (This may take a moment)")
        bt.run()

        # Get Stats
        stats = bt.get_stats()

        print("\n" + "="*30)
        print("BACKTEST RESULTS (Improved Strategy)")
        print("="*30)
        print(f"Total Trades: {stats['total_trades']}")
        print(f"Win Rate:     {stats['win_rate']:.2%}")
        print(f"Profit Factor:{stats['profit_factor']:.2f}")
        print(f"Wins:         {stats['wins']}")
        print(f"Losses:       {stats['losses']}")
        print("="*30)

        # Save Trades
        if bt.trades:
            trades_df = pd.DataFrame([t.__dict__ for t in bt.trades])
            output_file = "backtest_trades.csv"
            trades_df.to_csv(output_file, index=False)
            print(f"\nTrades saved to {output_file}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
