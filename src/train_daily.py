import os

import hopsworks
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.deep import compare_deep

load_dotenv()
NAME = "agentweather_models"
TARGETS = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "us_aqi", "uv_index", "wind_u", "wind_v", "rain"]


def candidates(target):
    if target == "rain":
        return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                "forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                                 n_jobs=-1, random_state=42)}
    return {"ridge": make_pipeline(StandardScaler(), Ridge()),
            "forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                            max_features=0.5, n_jobs=-1, random_state=42)}


def rmse(model, val, features, target):
    X = val[features]
    guess = model.predict_proba(X)[:, 1] if target == "rain" else model.predict(X)
    return float(np.sqrt(np.mean((val[f"target_{target}"] - guess) ** 2)))


def load_champion(registry):
    try:
        models = registry.get_models(NAME)
    except Exception as error:
        print("No champion found:", type(error).__name__)
        return {}
    if not models:
        return {}
    folder = max(models, key=lambda m: m.version).download()
    return joblib.load(os.path.join(folder, "bundle.joblib"))


project = hopsworks.login(host=os.getenv("HOPSWORKS_HOST"),
                          api_key_value=os.getenv("HOPSWORKS_API_KEY"))
df = project.get_feature_store().get_feature_group("weather_hourly", version=2).read()
df = df.sort_values("time").set_index("time").asfreq("h").reset_index()
features = [c for c in df.columns if c not in ("time", "city", "updated_at")]

for t in TARGETS[:-1]:
    df[f"target_{t}"] = df[t].shift(-24)
rain = df["target_precipitation"]
df["target_rain"] = (rain >= 0.1).astype(float).where(rain.notna())

registry = project.get_model_registry()
champion = load_champion(registry)
split = df["time"].max() - pd.Timedelta(days=90)
bundle, metrics, changed = {}, {}, False

for target in TARGETS:
    data = df.dropna(subset=features + [f"target_{target}"])
    train = data[data["time"] <= split - pd.Timedelta(hours=24)]
    val = data[data["time"] > split]

    trained = []
    for name, model in candidates(target).items():
        model.fit(train[features], train[f"target_{target}"])
        trained.append((rmse(model, val, features, target), name, model))
    error, name, model = min(trained, key=lambda item: item[0])

    old = champion.get(target)
    old_error = rmse(old["model"], val, old["features"], target) if old else None
    if old and old_error <= error:
        bundle[target], error = old, old_error
    else:
        bundle[target] = {"model": model, "name": name, "features": features}
        changed = True
    metrics[f"rmse_{target}"] = round(error, 4)
    print(target, bundle[target]["name"], round(error, 3))

for target, found in compare_deep(df, split, TARGETS).items():
    used = metrics[f"rmse_{target}"]
    print(target, {n: round(e, 3) for n, e in found.items()}, "| in use:", used)
    for name, error in found.items():
        metrics[f"rmse_{name}_{target}"] = round(error, 4)
        if error < 0.99 * used:
            print("NOTE:", name, "is over 1% better for", target)

if changed:
    os.makedirs("models", exist_ok=True)
    joblib.dump(bundle, "models/bundle.joblib", compress=3)
    registry.python.create_model(name=NAME, metrics=metrics,
                                 description="Best model per target").save("models")
    print("Registered a new version")
else:
    print("Current models kept")