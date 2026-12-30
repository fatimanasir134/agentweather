import pandas as pd
import requests
import time

from src.config import LATITUDE, LONGITUDE

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                "wind_speed_10m", "wind_direction_10m"]
AIR_VARS = ["us_aqi", "pm2_5", "pm10", "uv_index"]

def get_with_retry(url, params):
    for attempt in range(1, 4):
        try:
            return requests.get(url, params=params, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            print(f"Open-Meteo did not answer (try {attempt} of 3)")
            if attempt == 3:
                raise
            time.sleep(10)

def fetch_hourly(url, variables):
    """Ask one Open-Meteo API for hourly values and return a table."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(variables),
        "past_days": 5,
        "forecast_days": 1,
        "timezone": "UTC",
    }
    r = get_with_retry(url, params)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def fetch_openmeteo():
    """Join weather and air quality, one row per hour, last 48 hours."""
    weather = fetch_hourly(WEATHER_URL, WEATHER_VARS)
    air = fetch_hourly(AIR_URL, AIR_VARS)
    df = weather.merge(air, on="time", how="left")

    now = pd.Timestamp.now(tz="UTC")
    df = df[df["time"] <= now]        # drop hours that haven't happened yet
    return df.tail(96).reset_index(drop=True)


if __name__ == "__main__":
    table = fetch_openmeteo()
    print(table.tail())
    print(table.shape)
    print(table.isna().sum())