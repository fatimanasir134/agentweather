import numpy as np
import pandas as pd
import tensorflow as tf
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGETS = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "us_aqi", "uv_index", "wind_u", "wind_v", "rain"]
INPUTS = TARGETS + ["hour_sin", "hour_cos", "month_sin", "month_cos"]

df = pd.read_csv("data/history.csv", parse_dates=["time"])
df["rain"] = (df["precipitation"] >= 0.1).astype(float)
split = df["time"].max() - pd.Timedelta(days=90)
day = pd.Timedelta(hours=24)
results = []


def score(target, name, truth, guess):
    if target in ("precipitation", "uv_index"):
        guess = np.clip(guess, 0, None)
    if target == "rain":
        guess = np.clip(guess, 0, 1)
    results.append({"target": target, "model": name,
                    "RMSE": np.sqrt(mean_squared_error(truth, guess)),
                    "MAE": mean_absolute_error(truth, guess),
                    "R2": r2_score(truth, guess)})


# Prophet: learns trend and daily/yearly patterns
history = df[df["time"] <= split]
for target in TARGETS:
    val = df[(df["time"] > split) & df[f"target_{target}"].notna()]
    model = Prophet(yearly_seasonality=True)
    model.fit(pd.DataFrame({"ds": history["time"].dt.tz_localize(None),
                            "y": history[target]}))
    future = pd.DataFrame({"ds": (val["time"] + day).dt.tz_localize(None)})
    score(target, "prophet", val[f"target_{target}"], model.predict(future)["yhat"].to_numpy())
    print("prophet done:", target)

# LSTM: reads the last 48 hours, predicts all 8 targets at once
tf.keras.utils.set_random_seed(42)
outputs = [f"target_{t}" for t in TARGETS]
past = df["time"] <= split - day
x = df[INPUTS].to_numpy("float32")
y = df[outputs].to_numpy("float32")
x = (x - x[past].mean(0)) / x[past].std(0)
y_mean, y_std = y[past].mean(0), y[past].std(0)

usable = df[outputs].notna().all(axis=1).to_numpy()
rows = [i for i in range(47, len(df)) if usable[i]]
train_rows = [i for i in rows if df["time"][i] <= split - day]
val_rows = [i for i in rows if df["time"][i] > split]


def windows(indexes):
    return np.stack([x[i - 47:i + 1] for i in indexes])


model = tf.keras.Sequential([
    tf.keras.layers.Input((48, len(INPUTS))),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(len(TARGETS)),
])
model.compile(optimizer="adam", loss="mse")
stop = tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
model.fit(windows(train_rows), (y[train_rows] - y_mean) / y_std,
          validation_split=0.1, epochs=30, batch_size=64, callbacks=[stop], verbose=2)
guess = model.predict(windows(val_rows)) * y_std + y_mean

for k, target in enumerate(TARGETS):
    score(target, "lstm", y[val_rows, k], guess[:, k])

table = pd.DataFrame(results).round(3)
table.to_csv("reports/scores_deep.csv", index=False)
print(table.to_string(index=False))