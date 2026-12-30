from src.store import get_feature_store

group = get_feature_store().get_feature_group("weather_hourly", version=2)
df = group.read()

print(df.shape)
print(df["time"].min(), "to", df["time"].max())
print("duplicate hours:", df["time"].duplicated().sum())