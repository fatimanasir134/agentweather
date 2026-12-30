import numpy as np
import pandas as pd
import tensorflow as tf
from prophet import Prophet


def rmse(target, truth, guess):
    if target in ("precipitation", "uv_index", "rain"):
        guess = np.clip(guess, 0, 1 if target == "rain" else None)
    return float(np.sqrt(np.mean((truth - guess) ** 2)))


def compare_deep(df, split, targets):
    df = df.copy()
    wet = df["precipitation"]
    df["rain"] = (wet >= 0.1).astype(float).where(wet.notna())
    day = pd.Timedelta(hours=24)
    scores = {t: {} for t in targets}

    history = df[df["time"] <= split]
    for t in targets:
        val = df[(df["time"] > split) & df[f"target_{t}"].notna()]
        model = Prophet(yearly_seasonality=True)
        model.fit(pd.DataFrame({"ds": history["time"].dt.tz_localize(None), "y": history[t]}))
        future = pd.DataFrame({"ds": (val["time"] + day).dt.tz_localize(None)})
        scores[t]["prophet"] = rmse(t, val[f"target_{t}"].to_numpy(),
                                    model.predict(future)["yhat"].to_numpy())

    tf.keras.utils.set_random_seed(42)
    inputs = targets + ["hour_sin", "hour_cos", "month_sin", "month_cos"]
    outputs = [f"target_{t}" for t in targets]
    x = df[inputs].ffill().bfill().to_numpy("float32")
    y = df[outputs].to_numpy("float32")
    past = (df["time"] <= split - day).to_numpy()
    recent = (df["time"] > split).to_numpy()
    x = (x - x[past].mean(0)) / x[past].std(0)
    y_mean, y_std = np.nanmean(y[past], 0), np.nanstd(y[past], 0)

    usable = ~np.isnan(y).any(axis=1)
    train_rows = [i for i in range(47, len(df)) if usable[i] and past[i]]
    val_rows = [i for i in range(47, len(df)) if usable[i] and recent[i]]

    def windows(rows):
        return np.stack([x[i - 47:i + 1] for i in rows])

    model = tf.keras.Sequential([
        tf.keras.layers.Input((48, len(inputs))),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(targets))])
    model.compile(optimizer="adam", loss="mse")
    stop = tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
    model.fit(windows(train_rows), (y[train_rows] - y_mean) / y_std,
              validation_split=0.1, epochs=30, batch_size=64, callbacks=[stop], verbose=2)
    guess = model.predict(windows(val_rows), verbose=0) * y_std + y_mean
    for k, t in enumerate(targets):
        scores[t]["lstm"] = rmse(t, y[val_rows, k], guess[:, k])
    return scores