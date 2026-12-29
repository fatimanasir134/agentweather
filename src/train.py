import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGETS = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "us_aqi", "uv_index", "wind_u", "wind_v", "rain"]

df = pd.read_csv("data/history.csv", parse_dates=["time"])
features = [c for c in df.columns if c != "time" and not c.startswith("target_")]
df = df.dropna(subset=features)
split = df["time"].max() - pd.Timedelta(days=90)
results = []


def score(target, name, truth, guess):
    results.append({"target": target, "model": name,
                    "RMSE": np.sqrt(mean_squared_error(truth, guess)),
                    "MAE": mean_absolute_error(truth, guess),
                    "R2": r2_score(truth, guess)})


for target in TARGETS:
    y = f"target_{target}"
    data = df.dropna(subset=[y])
    train = data[data["time"] <= split - pd.Timedelta(hours=24)]
    val = data[data["time"] > split]

    if target == "rain":
        naive = (val["precipitation"] >= 0.1).astype(float)
        models = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                  "forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                                   n_jobs=-1, random_state=42)}
    else:
        naive = val[target]
        models = {"ridge": make_pipeline(StandardScaler(), Ridge()),
                  "forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                                  max_features=0.5, n_jobs=-1, random_state=42)}

    score(target, "naive", val[y], naive)
    for name, model in models.items():
        model.fit(train[features], train[y])
        if target == "rain":
            guess = model.predict_proba(val[features])[:, 1]
        else:
            guess = model.predict(val[features])
        score(target, name, val[y], guess)
    print("done:", target)

table = pd.DataFrame(results).round(3)
table.to_csv("reports/scores.csv", index=False)
print(table.to_string(index=False))