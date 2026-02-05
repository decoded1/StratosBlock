import pandas as pd
import os

def load_data(filepath: str, timeframe: str = '15min') -> pd.DataFrame:
    """
    Loads price data from a feather file and resamples it to the target timeframe.

    Args:
        filepath (str): Path to the feather file.
        timeframe (str): Pandas offset alias for resampling (e.g., '15min').
                         If None, returns original data.

    Returns:
        pd.DataFrame: DataFrame containing the price data (OHLCV).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    try:
        df = pd.read_feather(filepath)

        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        else:
            raise ValueError("Data missing 'timestamp' column")

        # If resampling is needed
        if timeframe:
            agg_dict = {
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum'
            }
            # Add turnover if present
            if 'turnover' in df.columns:
                agg_dict['turnover'] = 'sum'

            # Resample
            # on='timestamp' uses the column. label='left', closed='left' is standard for financial candles
            # (00:00 candle covers 00:00 to 00:15)
            df_resampled = df.resample(timeframe, on='timestamp', label='left', closed='left').agg(agg_dict)

            # Drop NaN rows (e.g., gaps in data where no 1m bars existed)
            df_resampled.dropna(inplace=True)

            # Reset index to make timestamp a column again if preferred, or keep as index
            # Strategy prefers accessible columns usually.
            df_resampled.reset_index(inplace=True)

            return df_resampled

        return df
    except Exception as e:
        raise Exception(f"Error loading/processing data: {e}")
