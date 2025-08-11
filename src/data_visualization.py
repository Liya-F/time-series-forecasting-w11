import matplotlib.pyplot as plt
import seaborn as sns

def plot_closing_prices(data_dict):
    plt.figure(figsize=(14,7))
    for ticker, df in data_dict.items():
        plt.plot(df.index, df['Close'], label=ticker)
    plt.title("Closing Prices Over Time")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.show()

def plot_daily_returns(data_dict):
    plt.figure(figsize=(14,7))
    for ticker, df in data_dict.items():
        returns = df['Close'].pct_change() * 100
        plt.plot(df.index, returns, label=f"{ticker} Daily % Change")
    plt.title("Daily Percentage Change (Returns)")
    plt.xlabel("Date")
    plt.ylabel("Daily Return (%)")
    plt.legend()
    plt.show()

def plot_rolling_volatility(data_dict, window=30):
    plt.figure(figsize=(14,7))
    for ticker, df in data_dict.items():
        returns = df['Close'].pct_change()
        rolling_std = returns.rolling(window=window).std()
        plt.plot(df.index, rolling_std, label=f"{ticker} Rolling Volatility ({window}d)")
    plt.title(f"Rolling Volatility ({window}-day STD of Daily Returns)")
    plt.xlabel("Date")
    plt.ylabel("Volatility")
    plt.legend()
    plt.show()

def plot_rolling_mean_std(data_dict, window=30):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14,7))
    for ticker, df in data_dict.items():
        rolling_mean = df['Close'].rolling(window).mean()
        rolling_std = df['Close'].rolling(window).std()
        plt.plot(df.index, rolling_mean, label=f'{ticker} Rolling Mean')
        plt.plot(df.index, rolling_std, label=f'{ticker} Rolling Std Dev')
    plt.title(f'Rolling Mean and Std Dev ({window} days)')
    plt.xlabel('Date')
    plt.ylabel('Price / Std Dev')
    plt.legend()
    plt.show()

def plot_outliers(returns, ticker):
    import matplotlib.pyplot as plt

    mean = returns.mean()
    std = returns.std()
    outliers = returns[(returns > mean + 3*std) | (returns < mean - 3*std)]

    plt.figure(figsize=(14,5))
    plt.plot(returns.index, returns, label='Returns')
    plt.scatter(outliers.index, outliers, color='red', label='Outliers')
    plt.title(f'Outliers in Daily Returns for {ticker}')
    plt.xlabel('Date')
    plt.ylabel('Daily Return')
    plt.legend()
    plt.show()

    return outliers

