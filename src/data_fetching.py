import yfinance as yf
import os

def download_data(tickers, start_date, end_date, save_path='../data'):
    os.makedirs(save_path, exist_ok=True)
    data = {}
    for ticker in tickers:
        print(f"Downloading {ticker} data...")
        df = yf.download(ticker, start=start_date, end=end_date)
        data[ticker] = df
        df.to_csv(f"{save_path}/{ticker}.csv")
    print("Download completed.")
    return data
