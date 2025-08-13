import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true_aligned, y_pred_aligned = y_true.align(y_pred, join="inner")
    mae = mean_absolute_error(y_true_aligned, y_pred_aligned)
    rmse = mean_squared_error(y_true_aligned, y_pred_aligned, squared=False)
    mape_val = mape(y_true_aligned.values, y_pred_aligned.values)
    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape_val}
