# src/backtest.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional

def compute_daily_returns(price_series: pd.Series) -> pd.Series:
    """Simple pct-change daily returns (decimal) with NaNs dropped."""
    return price_series.pct_change().dropna()

def portfolio_daily_returns_from_weights(price_df: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """
    Given a DataFrame of prices for assets (columns aligned) and a static weights array,
    compute daily portfolio returns assuming weights apply to each day's prices (hold until rebalance).
    price_df: columns order must match weights order.
    returns = sum(weights * daily_returns_of_each_asset)
    """
    daily_rets = price_df.pct_change().dropna()
    # ensure numpy array
    w = np.array(weights).reshape(1, -1)
    port_daily = daily_rets.values.dot(w.T).squeeze()
    return pd.Series(port_daily, index=daily_rets.index)

def monthly_rebalance_returns(price_df: pd.DataFrame, initial_weights: np.ndarray, rebalance_freq: str = "M") -> pd.Series:
    """
    Simulate simple monthly rebalancing:
      - Start at first available date with given weights (weights on dollar exposure)
      - For each rebalance date, compute weights based on current portfolio value then reapply target weights
    rebalance_freq: "M" (month end), "Q" (quarter end), or any pandas freq accepted by .resample
    This implementation assumes no transaction costs or slippage.
    """
    # initialize series of daily portfolio values
    price_df = price_df.dropna(how="all")
    # start with $1 notional
    dates = price_df.index
    n_assets = price_df.shape[1]
    # initial holdings given initial_weights and starting prices
    start_prices = price_df.iloc[0].values
    portfolio_value = 1.0
    holdings = (initial_weights * portfolio_value) / start_prices  # units of each asset

    port_values = []
    rebal_dates = list(price_df.resample(rebalance_freq).last().index)
    # ensure first date included
    rebal_index = set(rebal_dates)

    for d in dates:
        prices = price_df.loc[d].values
        # compute current portfolio value (units * price)
        portfolio_value = float((holdings * prices).sum())
        port_values.append(portfolio_value)

        # if today is a rebalance date, reset holdings to target weights based on current portfolio value
        if d in rebal_index:
            holdings = (initial_weights * portfolio_value) / prices

    port_values = pd.Series(port_values, index=dates)
    daily_returns = port_values.pct_change().dropna()
    return daily_returns

def run_backtest(strategy_weights: np.ndarray,
                 price_series_dict: Dict[str, pd.Series],
                 backtest_start: str,
                 backtest_end: str,
                 rebalance: Optional[str] = None) -> Dict:
    """
    Backtest a static or periodically-rebalanced portfolio.
    - strategy_weights: array-like weights [TSLA, BND, SPY] that sum to 1
    - price_series_dict: {"TSLA": Series, "BND": Series, "SPY": Series}
    - rebalance: None => hold initial weights for full period;
                 "M" => monthly rebalance; "Q" => quarterly, etc. (pandas resample freq)
    Returns dictionary with:
      - daily_returns (Series)
      - cumulative_returns (Series)
      - total_return (float)
      - annualized_return (float)
      - annualized_volatility (float)
      - sharpe (float)  # rf=0
      - drawdown_series (Series)
      - max_drawdown (float)
    """
    # Align price series on intersection of dates
    df = pd.concat([price_series_dict["TSLA"], price_series_dict["BND"], price_series_dict["SPY"]], axis=1)
    df.columns = ["TSLA", "BND", "SPY"]
    df = df.loc[backtest_start:backtest_end].dropna(how="all").ffill()
    if rebalance is None:
        daily_rets = portfolio_daily_returns_from_weights(df, np.array(strategy_weights))
    else:
        daily_rets = monthly_rebalance_returns(df, np.array(strategy_weights), rebalance_freq=rebalance)

    # cumulative returns (start at 1)
    cum = (1 + daily_rets).cumprod()
    total_return = float(cum.iloc[-1] - 1.0)
    # annualized return and volatility
    trading_days = 252
    ann_return = (cum.iloc[-1]) ** (trading_days / len(daily_rets)) - 1 if len(daily_rets) > 0 else np.nan
    ann_vol = daily_rets.std() * np.sqrt(trading_days)
    sharpe = ann_return / ann_vol if ann_vol != 0 else np.nan

    # drawdowns
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())

    return {
        "daily_returns": daily_rets,
        "cumulative_returns": cum,
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe": sharpe,
        "drawdown_series": drawdown,
        "max_drawdown": max_dd
    }

def create_benchmark(price_series_dict: Dict[str, pd.Series], weights: Dict[str, float]):
    """
    Build a benchmark daily returns series given weights keyed by asset tickers:
    Example weights: {"SPY":0.6, "BND":0.4}. TSLA not included if weight 0.
    """
    # Align
    df = pd.concat(price_series_dict.values(), axis=1)
    df.columns = list(price_series_dict.keys())
    # compute daily returns for each
    daily = df.pct_change().dropna()
    # compute weighted portfolio daily returns
    w = np.array([weights.get(col, 0.0) for col in df.columns])
    port_daily = daily.values.dot(w.reshape(-1,1)).squeeze()
    return pd.Series(port_daily, index=daily.index)

def plot_backtest_results(strategy_results: Dict, benchmark_results: Dict, title: str = "Backtest"):
    """
    Plot cumulative returns and drawdowns side-by-side.
    """
    plt.figure(figsize=(12,6))
    plt.plot(strategy_results["cumulative_returns"].index, strategy_results["cumulative_returns"].values, label="Strategy")
    plt.plot(benchmark_results["cumulative_returns"].index, benchmark_results["cumulative_returns"].values, label="Benchmark")
    plt.title(title + " - Cumulative Returns")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Drawdowns
    plt.figure(figsize=(12,4))
    plt.plot(strategy_results["drawdown_series"].index, strategy_results["drawdown_series"].values, label="Strategy Drawdown")
    plt.plot(benchmark_results["drawdown_series"].index, benchmark_results["drawdown_series"].values, label="Benchmark Drawdown")
    plt.title(title + " - Drawdowns")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.legend()
    plt.grid(True)
    plt.show()
