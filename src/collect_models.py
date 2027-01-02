
import os
import sys
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone

LAT = -53.772
LON = -67.702
FORECAST_FILE = "data/forecasts_history.csv"
LATEST_FILE = "data/latest_models.csv"
MIN_UPDATE_INTERVAL = timedelta(hours=3)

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

def should_update_models(latest_file, now_utc, min_interval=MIN_UPDATE_INTERVAL):
    if not os.path.exists(latest_file):
        return True
    try:
        df = pd.read_csv(latest_file, usecols=["run_time_utc"])
        if df.empty:
            return True
        runs = pd.to_datetime(df["run_time_utc"], format="mixed", utc=True, errors="coerce").dropna()
        if runs.empty:
            return True
        return (now_utc - runs.max().to_pydatetime()) >= min_interval
    except Exception:
        return True


def main():
    os.makedirs("data", exist_ok=True)
    force = "--force" in sys.argv[1:]
    now_utc = datetime.now(timezone.utc)
    if not force and not should_update_models(LATEST_FILE, now_utc):
        print("Modelos vigentes (< 3 h); se omite descarga de Open-Meteo.")
        return

    data = fetch_open_meteo()
    hourly = data["hourly"]
    run_time = now_utc.replace(minute=0, second=0, microsecond=0).isoformat()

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

    # Historial: las próximas 72 h desde la corrida, para aprender a cada anticipación
    valid = pd.to_datetime(df_latest["valid_time_utc"], format="mixed", utc=True)
    df_short = df_latest[valid >= pd.Timestamp(run_time)].head(72).copy()
    if os.path.exists(FORECAST_FILE):
        df_hist = pd.read_csv(FORECAST_FILE)
        df_hist = pd.concat([df_hist, df_short], ignore_index=True)
        # Máximo una fila por hora y día de anticipación, para acotar el tamaño
        hist_valid = pd.to_datetime(df_hist["valid_time_utc"], format="mixed", utc=True)
        hist_run = pd.to_datetime(df_hist["run_time_utc"], format="mixed", utc=True)
        lead = hist_valid - hist_run
        df_hist = df_hist.assign(
            _valid_sort=hist_valid,
            _run_sort=hist_run,
            lead_day=lead.dt.total_seconds() // 86400,
        )
        df_hist = df_hist.sort_values(["_run_sort", "_valid_sort"], kind="stable").drop_duplicates(
            subset=["_valid_sort", "lead_day"], keep="last"
        ).drop(columns=["_valid_sort", "_run_sort", "lead_day"])
    else:
        df_hist = df_short

    df_hist.to_csv(FORECAST_FILE, index=False)
    print(f"Modelos actualizados ({run_time}): {len(df_latest)} horas pronosticadas.")

if __name__ == "__main__":
    main()
