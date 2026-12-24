import os
import time
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt

import requests
from dotenv import load_dotenv

from src.config import LATITUDE, LONGITUDE

load_dotenv()

OW_URL = "https://api.openweathermap.org/data/2.5"


def get_json(url, params):
    """Call an API, retrying up to 3 times if the connection fails."""
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            time.sleep(5)


def fetch_openweather():
    params = {"lat": LATITUDE, "lon": LONGITUDE, "units": "metric",
              "appid": os.getenv("OPENWEATHER_API_KEY")}
    try:
        weather = get_json(f"{OW_URL}/weather", params)
        air = get_json(f"{OW_URL}/air_pollution", params)
        return {
            "ow_temperature": weather["main"]["temp"],
            "ow_humidity": weather["main"]["humidity"],
            "ow_wind_speed": weather["wind"]["speed"] * 3.6,  # m/s to km/h
            "ow_pm2_5": air["list"][0]["components"]["pm2_5"],
        }
    except Exception as error:
        code = getattr(getattr(error, "response", None), "status_code", "")
        print("OpenWeather failed:", type(error).__name__, code)
        return {}


def distance_km(lat1, lon1, lat2, lon2):
    """Distance between two points on Earth (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    a = (sin((lat2 - lat1) / 2) ** 2
         + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * asin(sqrt(a))


def fetch_aqicn():
    url = f"https://api.waqi.info/feed/geo:{LATITUDE};{LONGITUDE}/"
    try:
        body = get_json(url, {"token": os.getenv("AQICN_TOKEN")})
        if body["status"] != "ok":
            print("AQICN failed:", body.get("data"))
            return {}
        data = body["data"]
        km = distance_km(LATITUDE, LONGITUDE, *data["city"]["geo"])
        measured = datetime.fromisoformat(data["time"]["iso"])
        hours_old = (datetime.now(timezone.utc) - measured).total_seconds() / 3600
        if km > 50 or hours_old > 3:
            print(f"AQICN skipped: station is {km:.0f} km away, {hours_old:.1f} hours old")
            return {}
        return {"aqicn_aqi": data["aqi"], "aqicn_station": data["city"]["name"]}
    except Exception as error:
        print("AQICN failed:", type(error).__name__)
        return {}


if __name__ == "__main__":
    print(fetch_openweather())
    print(fetch_aqicn())