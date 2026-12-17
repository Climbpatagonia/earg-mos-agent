
import os
import requests
import pandas as pd
from datetime import datetime, timezone

LAT = -53.772
LON = -67.702
FORECAST_FILE = "data/forecasts_history.csv"
LATEST_FILE = "data/latest_models.csv"

# ECMWF IFS 9 km (HRES) is kept separate from the 0.25° open-data model.
MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "ecmwf_ifs"]

def fetch_open_meteo():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,temperature_2m,surface_pressure",
        "wind_speed_unit": "kn",
        "models": ",".join(MODELS),
        "forecast_days": 3,
        "timezone": "UTC"
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()

def main():
    os.makedirs("data", exist_ok=True)
    data = fetch_open_meteo()
    hourly = data["hourly"]
    run_time = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).isoformat()

    rows = []
    times = hourly["time"]
    for i, t in enumerate(times):
        valid_ts = datetime.fromisoformat(t).replace(tzinfo=timezone.utc).isoformat()
        row = {
            "run_time_utc": run_time,
            "valid_time_utc": valid_ts,
        }
        for m in MODELS:
            row[f"{m}_wind"] = hourly.get(f"wind_speed_10m_{m}", [None]*len(times))[i]
            row[f"{m}_gust"] = hourly.get(f"wind_gusts_10m_{m}", [None]*len(times))[i]
            row[f"{m}_dir"] = hourly.get(f"wind_direction_10m_{m}", [None]*len(times))[i]
            row[f"{m}_temp"] = hourly.get(f"temperature_2m_{m}", [None]*len(times))[i]
            row[f"{m}_press"] = hourly.get(f"surface_pressure_{m}", [None]*len(times))[i]
        rows.append(row)

    df_latest = pd.DataFrame(rows)
    df_latest.to_csv(LATEST_FILE, index=False)

    # Guardamos solo el pronóstico de las próximas 24h en el historial para evitar archivos gigantes
    df_short = df_latest.head(24).copy()
    if os.path.exists(FORECAST_FILE):
        df_hist = pd.read_csv(FORECAST_FILE)
        df_hist = pd.concat([df_hist, df_short], ignore_index=True)
        df_hist = df_hist.drop_duplicates(subset=["run_time_utc", "valid_time_utc"], keep="last")
    else:
        df_hist = df_short

    df_hist.to_csv(FORECAST_FILE, index=False)
    print(f"Modelos actualizados ({run_time}): {len(df_latest)} horas pronosticadas.")

if __name__ == "__main__":
    main()
