import pandas as pd

from src.store import save_features

df = pd.read_csv("data/history.csv", parse_dates=["time"])
df = df[[c for c in df.columns if not c.startswith("target_")]]
df = df.dropna()          # the first 48 rows lack full history
save_features(df)
