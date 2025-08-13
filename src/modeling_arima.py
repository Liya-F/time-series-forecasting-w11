import numpy as np
import pandas as pd
import pmdarima as pm
from pathlib import Path
from typing import Tuple


def train_auto_arima(train: pd.Series, seasonal=False, m=1, trace=False):
    """
    Uses auto_arima to pick (p,d,q)[(P,D,Q),m].
    """
    model = pm.auto_arima(
        train,
        seasonal=seasonal,
        m=m,
        stepwise=True,
        suppress_warnings=True,
        trace=trace,
        error_action="ignore",
        information_criterion="aic"
    )
    return model

def forecast_to_index(model, horizon: int, index: pd.DatetimeIndex) -> pd.Series:
    preds = model.predict(n_periods=horizon)
    return pd.Series(preds, index=index, name="ARIMA_pred")

def fit_and_forecast(train: pd.Series, test: pd.Series, seasonal=False, m=1, save_path="../models/arima_tsla.pkl"):
    model = train_auto_arima(train, seasonal=seasonal, m=m, trace=False)
    preds = forecast_to_index(model, len(test), test.index)
    # optional: save
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        import joblib
        joblib.dump(model, save_path)
    except Exception:
        pass
    return model, preds

def arima_forecast_future(model, horizon: int, future_index: pd.DatetimeIndex) -> Tuple[pd.Series, pd.DataFrame]:
    fc, conf = model.predict(n_periods=horizon, return_conf_int=True)
    preds = pd.Series(fc, index=future_index, name="ARIMA_forecast")
    conf_df = pd.DataFrame(conf, index=future_index, columns=["lower", "upper"])
    return preds, conf_df

def load_arima_and_forecast(model_path: str, horizon: int, future_index: pd.DatetimeIndex):
    import joblib
    model = joblib.load(model_path)
    return arima_forecast_future(model, horizon, future_index)

