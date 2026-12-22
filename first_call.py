import requests

params = {
    "latitude": 33.6844,
    "longitude": 73.0479,
    "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m",
    "timezone": "Asia/Karachi",
}
r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=30)
r.raise_for_status()   
print(r.json()["current"])