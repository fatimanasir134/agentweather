import os

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/history.csv", parse_dates=["time"])
df["local"] = df["time"].dt.tz_convert("Asia/Karachi")
os.makedirs("reports/eda", exist_ok=True)

metrics = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "us_aqi", "uv_index", "wind_speed_10m", "wind_direction_10m"]
print(df[metrics].describe().round(1).T)

for m in metrics:
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    df.set_index("local")[m].resample("D").mean().plot(ax=axes[0], title=f"{m}: daily average")
    df.groupby(df["local"].dt.hour)[m].mean().plot(ax=axes[1], title="Average by hour of day")
    df.groupby(df["local"].dt.month)[m].mean().plot(kind="bar", ax=axes[2], title="Average by month")
    plt.tight_layout()
    plt.savefig(f"reports/eda/{m}.png")
    plt.close()