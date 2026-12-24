import pandas as pd

from src.sources import fetch_aqicn, fetch_openweather
import os

import hopsworks
from dotenv import load_dotenv

from src.features import build_features

load_dotenv()


def get_feature_store():
    project = hopsworks.login(
        host=os.getenv("HOPSWORKS_HOST"),
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
    )
    return project.get_feature_store()


def save_features(table):
    df = table.copy()
    # keep number types the same on every run
    numbers = [c for c in df.columns if c not in ("time", "had_gap")]
    df[numbers] = df[numbers].astype("float64")
    df["city"] = "islamabad"

    group = get_feature_store().get_or_create_feature_group(
        name="weather_hourly",
        version=1,
        description="Hourly Islamabad weather and air-quality features",
        primary_key=["city", "time"],
        event_time="time",
        online_enabled=False,
        time_travel_format="HUDI", 
    )
    group.insert(df)
    print("Sent", len(df), "rows to Hopsworks")

def save_raw(store):
    """Store what OpenWeather and AQICN reported this hour."""
    row = {**fetch_openweather(), **fetch_aqicn()}
    numbers = ["ow_temperature", "ow_humidity", "ow_wind_speed",
               "ow_pm2_5", "aqicn_aqi"]
    df = pd.DataFrame([{name: row.get(name) for name in numbers}])
    df = df.apply(pd.to_numeric, errors="coerce").astype("float64")
    df["aqicn_station"] = str(row.get("aqicn_station", "none"))
    df["city"] = "islamabad"
    df["time"] = pd.Timestamp.now(tz="UTC").floor("h")

    group = store.get_or_create_feature_group(
        name="raw_observations",
        version=1,
        description="Raw OpenWeather and AQICN readings",
        primary_key=["city", "time"],
        event_time="time",
        online_enabled=False,
        time_travel_format="HUDI",
    )
    group.insert(df)
    print("Sent 1 raw row to Hopsworks")

if __name__ == "__main__":
    save_features(build_features().tail(48))
    save_raw(get_feature_store())