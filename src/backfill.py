import os

import pandas as pd
import requests

from src.config import LATITUDE, LONGITUDE
from src.features import add_features, impute
from src.fetch import AIR_URL, AIR_VARS, WEATHER_VARS

HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
START, END = "2025-01-01", "2026-12-28"
TARGETS = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "us_aqi", "uv_index", "wind_u", "wind_v"]


def fetch_range(url, variables):
    params = {"latitude": LATITUDE, "longitude": LONGITUDE,
              "hourly": ",".join(variables),
              "start_date": START, "end_date": END, "timezone": "UTC"}
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


weather = fetch_range(HISTORY_URL, WEATHER_VARS)
air = fetch_range(AIR_URL, AIR_VARS)
df = weather.merge(air, on="time", how="left")
df = add_features(impute(df, {}))

# targets: the value 24 hours later
for c in TARGETS:
    df[f"target_{c}"] = df[c].shift(-24)
rain = df["target_precipitation"]
df["target_rain"] = (rain >= 0.1).astype(float).where(rain.notna())

os.makedirs("data", exist_ok=True)
df.to_csv("data/history.csv", index=False)
print(df.shape)
print(df["time"].min(), "to", df["time"].max())
print(df[["temperature_2m", "us_aqi", "uv_index", "precipitation"]].isna().sum())