import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

def adf_test(series, title=''):
    print(f'Augmented Dickey-Fuller Test: {title}')
    result = adfuller(series.dropna(), autolag='AIC')
    labels = ['Test Statistic','p-value','#Lags Used','Number of Observations Used']
    for value, label in zip(result[:4], labels):
        print(f'{label} : {value}')
    if result[1] <= 0.05:
        print("=> The series is stationary.")
    else:
        print("=> The series is non-stationary.")
    print('\n')

def detect_outliers(returns):
    mean = returns.mean()
    std = returns.std()
    outliers = returns[(returns > mean + 3*std) | (returns < mean - 3*std)]
    return outliers

def calculate_var(returns, confidence_level=0.05):
    var = np.percentile(returns.dropna(), confidence_level*100)
    print(f"Value at Risk (VaR) at {int(confidence_level*100)}% confidence level: {var:.4f}")
    return var

def calculate_sharpe_ratio(returns, trading_days=252):
    if isinstance(returns, pd.DataFrame):
        returns = returns.iloc[:, 0]  # take first column if dataframe
    sharpe = (returns.mean() / returns.std()) * np.sqrt(trading_days)
    print(f"Sharpe Ratio (annualized): {sharpe:.4f}")
    return sharpe

def adf_test_summary(series, series_name):
    from statsmodels.tsa.stattools import adfuller

    print(f"ADF Test for {series_name}")
    result = adfuller(series.dropna())
    print(f"Test Statistic: {result[0]:.4f}")
    print(f"P-value: {result[1]:.4f}")

    if result[1] <= 0.05:
        print("Series is stationary - good for modeling.")
    else:
        print("Series is non-stationary - differencing required.")
    print("\n")
