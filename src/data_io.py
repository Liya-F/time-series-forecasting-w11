import pandas as pd
from pathlib import Path

def load_price_series_csv(ticker: str, data_dir: str = "../data", price_col: str = "Adj Close") -> pd.Series:
    path = Path(data_dir) / f"{ticker}.csv"
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()
    if price_col not in df.columns:
        raise ValueError(f"{price_col} not found in {ticker}.csv. Available: {list(df.columns)}")
    return df[price_col].asfreq("B").ffill()  # business days, forward-fill holidays
