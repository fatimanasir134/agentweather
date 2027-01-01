import json
import os
import time
import uuid
from typing import TypedDict

import hopsworks
import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from src.features import build_features
from src.save import insert_and_wait

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
project = hopsworks.login(host=os.getenv("HOPSWORKS_HOST"),
                          api_key_value=os.getenv("HOPSWORKS_API_KEY"))
store = project.get_feature_store()


class State(TypedDict):
    data: pd.DataFrame
    bundle: dict
    memory: dict       # carried between runs in the Forecast Ledger
    future: list
    new_alert: bool
    calls: list
    drifts: list


def now():
    return pd.Timestamp.now(tz="UTC")


def ledger_row(metric, value, target_time, note=""):
    return {"time": target_time, "made_at": now(), "metric": metric,
            "forecast": float(value), "note": note}


def write_log(name, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["id"] = [uuid.uuid4().hex for _ in rows]
    df["updated_at"] = int(now().timestamp())
    group = store.get_or_create_feature_group(
        name=name, version=1, primary_key=["id"], hudi_precombine_key="updated_at",
        online_enabled=False, time_travel_format="HUDI", statistics_config=False)
    insert_and_wait(group, df)


def load_memory():
    try:
        group = store.get_feature_group("forecast_ledger", version=1)
        saved = group.filter(group.metric == "_state").read()
        return json.loads(saved.sort_values("made_at")["note"].iloc[-1])
    except Exception as error:
        print("No saved state yet:", type(error).__name__)
        return {}


def ask_llm(state, agent, prompt, fallback):
    """Call Groq, log the call, and use a fixed template if it fails."""
    start, text, status = time.time(), "", "ok"
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
            json={"model": MODEL, "reasoning_effort": "low",
                  "max_completion_tokens": 1500,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=60)
        r.raise_for_status()
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        if not text:
            raise ValueError("empty reply")
    except Exception as error:
        code = getattr(getattr(error, "response", None), "status_code", "")
        status = f"failed: {type(error).__name__} {code}".strip()
    state["calls"].append({"time": now(), "agent": agent, "prompt": prompt,
                           "response": text, "latency": time.time() - start,
                           "status": status})
    print(agent, "LLM call:", status)
    return text or fallback


def forecast_agent(state):
    data, bundle = state["data"], state["bundle"]
    features = bundle["temperature_2m"]["features"]
    rows = data.dropna(subset=features).tail(24)   # gives the next 24 hours
    out = {}
    for target, item in bundle.items():
        X = rows[item["features"]]
        model = item["model"]
        out[target] = (model.predict_proba(X)[:, 1] if target == "rain"
                       else model.predict(X))
    table = pd.DataFrame(out)
    for c in ["precipitation", "uv_index"]:
        table[c] = table[c].clip(lower=0)
    table["wind_speed"] = np.hypot(table["wind_u"], table["wind_v"])
    table["wind_direction"] = np.degrees(np.arctan2(-table["wind_u"], -table["wind_v"])) % 360
    table = table.drop(columns=["wind_u", "wind_v"])
    table["time"] = (rows["time"] + pd.Timedelta(hours=24)).to_numpy()
    table["time"] = pd.to_datetime(table["time"], utc=True)
    return {"future": table.to_dict("records")}


def alert_agent(state):
    f = pd.DataFrame(state["future"])
    worst_aqi = f["us_aqi"].max()
    found = {}
    if worst_aqi > 150:
        found["aqi_unhealthy"] = f"Unhealthy air, AQI up to {worst_aqi:.0f}"
    elif worst_aqi > 100:
        found["aqi_sensitive"] = f"Air unhealthy for sensitive groups, AQI up to {worst_aqi:.0f}"
    if f["temperature_2m"].max() >= 40:
        found["heat"] = f"Extreme heat, up to {f['temperature_2m'].max():.0f} C"
    if f["temperature_2m"].min() <= 3:
        found["cold"] = f"Severe cold, down to {f['temperature_2m'].min():.0f} C"
    if f["rain"].max() >= 0.7 or f["precipitation"].sum() >= 30:
        found["rain"] = f"Rain likely ({f['rain'].max():.0%}), {f['precipitation'].sum():.0f} mm"
    if f["uv_index"].max() >= 8:
        found["uv"] = f"Very high UV, up to {f['uv_index'].max():.0f}"
    if f["wind_speed"].max() >= 40:
        found["wind"] = f"Strong wind, up to {f['wind_speed'].max():.0f} km/h"
    if ((f["relative_humidity_2m"] >= 85) & (f["temperature_2m"] >= 32)).any():
        found["humid_heat"] = "Hot and very humid"

    memory = dict(state["memory"])
    new = bool(set(found) - set(memory.get("active", [])))
    if not found:
        memory["alerts"] = "No hazards forecast."
    elif new or set(found) != set(memory.get("active", [])):
        hazards = "; ".join(found.values())
        prompt = ("Write a short weather alert for Islamabad for the next 24 hours. "
                  "Use only these hazards and numbers: " + hazards + ". Give three "
                  "labelled parts: General public, Sensitive groups, Outdoor workers.")
        fallback = (f"General public: {hazards}. Take care outdoors.\n"
                    f"Sensitive groups: {hazards}. Limit time outdoors.\n"
                    f"Outdoor workers: {hazards}. Take breaks and use protection.")
        memory["alerts"] = ask_llm(state, "alert", prompt, fallback)
    memory["active"] = list(found)
    return {"memory": memory, "new_alert": new}


def rmse(truth, guess):
    return float(np.sqrt(np.mean((np.asarray(truth) - np.asarray(guess)) ** 2)))


def psi(reference, live):
    """Population Stability Index: how far live data moved from training data."""
    edges = np.unique(np.quantile(reference, [0.2, 0.4, 0.6, 0.8]))
    share = lambda x: np.clip(np.bincount(np.digitize(x, edges),
                                          minlength=len(edges) + 1) / len(x), 1e-4, None)
    a, b = share(reference), share(live)
    return float(np.sum((b - a) * np.log(b / a)))


def start_training():
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return "training needed (not on GitHub)"
    r = requests.post(
        f"https://api.github.com/repos/{repo}/actions/workflows/daily.yml/dispatches",
        headers={"Authorization": f"Bearer {token}"}, json={"ref": "main"}, timeout=30)
    return "training started" if r.status_code in (200, 204) else f"trigger failed {r.status_code}"


def drift_agent(state):
    data, bundle = state["data"], state["bundle"]
    events = []

    # 1. data drift: last 7 days against the same season in older data
    live = data.dropna(subset=["temperature_2m"]).tail(168)
    today = now().dayofyear
    gap = (data["time"].dt.dayofyear - today).abs()
    season = data[(np.minimum(gap, 365 - gap) <= 15) & (data["time"] < now() - pd.Timedelta(days=30))]
    for c in ["temperature_2m", "relative_humidity_2m", "us_aqi", "uv_index", "wind_speed_10m"]:
        score = psi(season[c].dropna(), live[c].dropna())
        if score > 0.25:
            events.append((c, "data", score, 0.25))

    # 2. model drift: last 72 hours of error against the usual error
    for target, item in bundle.items():
        if target == "rain":
            wet = data["precipitation"]
            actual = (wet >= 0.1).astype(float).where(wet.notna()).shift(-24)
        else:
            actual = data[target].shift(-24)
        known = data.assign(actual=actual).dropna(subset=item["features"] + ["actual"])
        known = known[known["time"] > now() - pd.Timedelta(days=90)]
        model = item["model"]
        guess = (model.predict_proba(known[item["features"]])[:, 1] if target == "rain"
                 else model.predict(known[item["features"]]))
        usual = rmse(known["actual"][:-72], guess[:-72])
        ratio = rmse(known["actual"][-72:], guess[-72:]) / max(usual, 1e-6)
        if ratio > 1.5:
            events.append((target, "model", ratio, 1.5))

    # 3. act: retrain at most once a day
    memory, action = dict(state["memory"]), "alert only"
    serious = (any(e[1] == "model" for e in events)
               or sum(e[1] == "data" for e in events) >= 3)
    if serious:
        last = memory.get("last_trigger")
        if last and now() - pd.Timestamp(last) < pd.Timedelta(hours=24):
            action = "waiting (trained in last 24h)"
        else:
            action = start_training()
            if action == "training started":
                memory["last_trigger"] = now().isoformat()
    drifts = [{"time": now(), "metric": m, "drift_type": t, "score": float(s),
               "threshold": float(limit), "action": action} for m, t, s, limit in events]
    for d in drifts:   # tells the team: shows as a warning in GitHub Actions
        print(f"::warning::{d['drift_type']} drift in {d['metric']}: {d['score']:.2f} ({action})")
    return {"drifts": drifts, "memory": memory}


def needs_report(state):
    today = str(now().tz_convert("Asia/Karachi").date())
    due = state["new_alert"] or state["memory"].get("report_date") != today
    return "report_agent" if due else END


def report_agent(state):
    f = pd.DataFrame(state["future"])
    facts = (f"Temperature {f['temperature_2m'].min():.0f} to {f['temperature_2m'].max():.0f} C. "
             f"Humidity {f['relative_humidity_2m'].min():.0f} to {f['relative_humidity_2m'].max():.0f}%. "
             f"Highest rain chance {f['rain'].max():.0%}, total {f['precipitation'].sum():.1f} mm. "
             f"AQI {f['us_aqi'].min():.0f} to {f['us_aqi'].max():.0f}. "
             f"Highest UV {f['uv_index'].max():.0f}. Wind up to {f['wind_speed'].max():.0f} km/h.")
    alerts = state["memory"]["alerts"]
    prompt = ("Write a news-style weather report for Islamabad, under 150 words, for the "
              f"next 24 hours. Use only these facts: {facts} Alerts: {alerts}")
    memory = dict(state["memory"])
    memory["report"] = ask_llm(state, "report", prompt,
                               f"Islamabad, next 24 hours. {facts}\n{alerts}")
    memory["report_date"] = str(now().tz_convert("Asia/Karachi").date())
    return {"memory": memory}


def build_graph():
    g = StateGraph(State)
    for node in (forecast_agent, alert_agent, drift_agent, report_agent):
        g.add_node(node.__name__, node)
    g.add_edge(START, "forecast_agent")
    g.add_edge("forecast_agent", "alert_agent")
    g.add_edge("alert_agent", "drift_agent")
    g.add_conditional_edges("drift_agent", needs_report, ["report_agent", END])
    g.add_edge("report_agent", END)
    return g.compile()


def load_inputs():
    data = store.get_feature_group("weather_hourly", version=2).read().sort_values("time")
    data["time"] = pd.to_datetime(data["time"], utc=True)
    if now() - data["time"].max() > pd.Timedelta(hours=2):   # store is behind
        try:
            data = pd.concat([data, build_features().tail(48)])
            data = data.drop_duplicates("time", keep="last")
        except Exception as e:
            print(f"::warning::live fetch failed, using stored data: {type(e).__name__}")
    data = data.sort_values("time").set_index("time").asfreq("h").reset_index()

    models = project.get_model_registry().get_models("agentweather_models")
    folder = max(models, key=lambda m: m.version).download()
    return data, joblib.load(os.path.join(folder, "bundle.joblib"))


def main():
    data, bundle = load_inputs()
    result = build_graph().invoke({
        "data": data, "bundle": bundle, "memory": load_memory(),
        "future": [], "new_alert": False, "calls": [], "drifts": []})

    ledger = [ledger_row(metric, value, row["time"])
              for row in result["future"]
              for metric, value in row.items() if metric != "time"]
    ledger.append(ledger_row("_state", 0, now(), json.dumps(result["memory"])))
    write_log("forecast_ledger", ledger)
    write_log("agent_calls", result["calls"])
    write_log("drift_log", result["drifts"])
    print("Forecast rows:", len(ledger) - 1, "| LLM calls:", len(result["calls"]),
          "| drift events:", len(result["drifts"]))
    print(result["memory"]["alerts"])
    print(result["memory"].get("report", ""))


if __name__ == "__main__":
    main()