import matplotlib.pyplot as plt
import pandas as pd

def plot_actual_vs_pred(actual: pd.Series, pred: pd.Series, title: str):
    actual, pred = actual.align(pred, join="inner")
    plt.figure(figsize=(12,6))
    plt.plot(actual.index, actual.values, label="Actual")
    plt.plot(pred.index, pred.values, label="Prediction")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

def plot_history_with_forecast(history: pd.Series,
                               point_forecast: pd.Series,
                               conf_int: pd.DataFrame,
                               title: str):
    plt.figure(figsize=(12,6))
    plt.plot(history.index, history.values, label="Historical")
    plt.plot(point_forecast.index, point_forecast.values, label="Forecast")
    if conf_int is not None:
        plt.fill_between(point_forecast.index,
                         conf_int.iloc[:, 0].values,
                         conf_int.iloc[:, 1].values,
                         alpha=0.25, label="Confidence Interval")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()
