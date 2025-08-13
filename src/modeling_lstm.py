import numpy as np
import pandas as pd
from typing import Tuple
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, callbacks, models
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf

def set_seeds(seed=42):
    import random, os
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def make_supervised(arr_1d: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(window, len(arr_1d)):
        X.append(arr_1d[i-window:i])
        y.append(arr_1d[i])
    X = np.array(X)
    y = np.array(y)
    return X[..., np.newaxis], y  # add feature dim

def build_lstm_model(window: int, units1=64, units2=32, dropout=0.2) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(window,1)),
        layers.LSTM(units1, return_sequences=True),
        layers.Dropout(dropout),
        layers.LSTM(units2),
        layers.Dropout(dropout),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def train_and_predict_lstm(train: pd.Series, test: pd.Series, window=60,
                           epochs=50, batch_size=32, model_path="../models/lstm_tsla.h5"):
    """
    1) Fit MinMaxScaler on train only
    2) Create supervised sequences
    3) Train LSTM
    4) Predict test period (sliding window from end of train)
    5) Inverse transform predictions
    """
    set_seeds(42)

    scaler = MinMaxScaler()
    train_vals = train.values.reshape(-1,1)
    test_vals  = test.values.reshape(-1,1)

    scaler.fit(train_vals)
    train_scaled = scaler.transform(train_vals)

    # sequences for training
    X_train, y_train = make_supervised(train_scaled.squeeze(), window)

    model = build_lstm_model(window)
    es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    rl = callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5)
    hist = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs, batch_size=batch_size, verbose=0,
        callbacks=[es, rl]
    )

    # Build test windows from concat(train tail, test)
    concat_scaled = np.concatenate([train_scaled, scaler.transform(test_vals)], axis=0).squeeze()
    X_test = []
    # first test point index in concat_scaled (after len(train))
    start = len(train)
    for i in range(start, start + len(test)):
        window_slice = concat_scaled[i-window:i]
        X_test.append(window_slice)
    X_test = np.array(X_test)[..., np.newaxis]

    test_pred_scaled = model.predict(X_test, verbose=0)
    test_pred = scaler.inverse_transform(test_pred_scaled)

    # Save
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    preds = pd.Series(test_pred.flatten(), index=test.index, name="LSTM_pred")
    return model, preds

def mc_dropout_predict_one_step(model, x_window):
    # Ensure dropout active at inference
    pred = model(x_window, training=True).numpy()
    return pred

def lstm_recursive_mc_forecast(model: tf.keras.Model,
                               history_series: pd.Series,
                               train_end: str,
                               window: int,
                               horizon: int,
                               n_samples: int = 200,
                               price_col_name: str = "LSTM_forecast",
                               ci_low: float = 0.05,
                               ci_high: float = 0.95) -> Tuple[pd.Series, pd.DataFrame]:
    # Fit scaler on train only
    train_vals = history_series.loc[:train_end].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaler.fit(train_vals)

    full_scaled = scaler.transform(history_series.values.reshape(-1, 1)).squeeze()
    last_window_scaled = full_scaled[-window:]

    # MC rollouts: shape (n_samples, horizon)
    samples = np.zeros((n_samples, horizon), dtype=np.float32)

    for s in range(n_samples):
        window_buf = last_window_scaled.copy()
        preds_scaled = []
        for h in range(horizon):
            x = window_buf[-window:].reshape(1, window, 1)
            yhat_scaled = mc_dropout_predict_one_step(model, x).flatten()[0]
            preds_scaled.append(yhat_scaled)
            window_buf = np.append(window_buf, yhat_scaled)
        preds_scaled = np.array(preds_scaled).reshape(-1, 1)
        preds_inv = scaler.inverse_transform(preds_scaled).flatten()
        samples[s, :] = preds_inv

    # Aggregate to median and intervals
    med = np.median(samples, axis=0)
    low = np.quantile(samples, ci_low, axis=0)
    high = np.quantile(samples, ci_high, axis=0)

    # Build outputs with future index handled in the notebook
    return med, low, high
