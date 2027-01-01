from src.store import get_feature_store

fs = get_feature_store()
for name in ["weather_hourly", "raw_observations"]:
    group = fs.get_feature_group(name, version=2)
    group.statistics_config = False
    group.update_statistics_config()
    print("statistics off:", name)