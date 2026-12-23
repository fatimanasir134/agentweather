import numpy as np
import pandas as pd

from src.fetch import fetch_openmeteo
from src.sources import fetch_openweather

MAIN = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
        "wind_direction_10m", "us_aqi", "pm2_5", "pm10", "uv_index"]
BACKUPS = {"temperature_2m": "ow_temperature",
           "relative_humidity_2m": "ow_humidity",
           "pm2_5": "ow_pm2_5"}
LAG_COLS = ["temperature_2m", "relative_humidity_2m", "precipitation",
            "us_aqi", "uv_index", "wind_u", "wind_v"]


def impute(df, backup):
    """Fill gaps: OpenWeather for the newest hour, then carry values forward."""
    df = df.copy()
    df["had_gap"] = df[MAIN].isna().any(axis=1).astype(int)
    last = df.index[-1]
    for column, name in BACKUPS.items():
        if pd.isna(df.loc[last, column]) and name in backup:
            df.loc[last, column] = backup[name]
    fill = [c for c in MAIN if c != "precipitation"]   # never invent rain
    df[fill] = df[fill].ffill(limit=3)
    return df


def add_features(df):
    df = df.copy()
    t = df["time"]
    for name, value, period in [("hour", t.dt.hour, 24),
                                ("day", t.dt.dayofweek, 7),
                                ("month", t.dt.month, 12)]:
        df[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * value / period)

    angle = np.radians(df["wind_direction_10m"])
    df["wind_u"] = -df["wind_speed_10m"] * np.sin(angle)   # east-west
    df["wind_v"] = -df["wind_speed_10m"] * np.cos(angle)   # north-south

    new = {}
    for c in LAG_COLS:
        for h in [1, 3, 24, 48]:
            new[f"{c}_lag{h}"] = df[c].shift(h)
        for w in [6, 24]:
            new[f"{c}_mean{w}"] = df[c].rolling(w).mean()
        new[f"{c}_change3"] = df[c] - df[c].shift(3)
    return pd.concat([df, pd.DataFrame(new)], axis=1)


def build_features():
    raw = fetch_openmeteo()
    return add_features(impute(raw, fetch_openweather()))


if __name__ == "__main__":
    table = build_features()
    print("Shape:", table.shape)
    print("Complete rows:", len(table.dropna()))
    print(table[["time", "temperature_2m", "temperature_2m_lag24", "us_aqi"]].tail())