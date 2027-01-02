
import os
import json
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone

PROXY_URL = "https://earg-weather-proxy.onrender.com/weather-view"
DATA_FILE = "data/real_earg.csv"
SNAPSHOT_FILE = "data/direction_snapshots.csv"
CARDINAL_DIRECTIONS = {
    "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5,
    "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
    "S": 180, "SSO": 202.5, "SO": 225, "OSO": 247.5,
    "O": 270, "ONO": 292.5, "NO": 315, "NNO": 337.5
}


def merge_observations(existing, new):
    combined = pd.concat([existing, new], ignore_index=True)
    if "raw_time_utc" not in combined.columns:
        return combined

    combined["_capture_sort"] = pd.to_datetime(
        combined["raw_time_utc"], utc=True, errors="coerce"
    )
    combined = combined.sort_values("_capture_sort", kind="stable")
    combined = combined.drop_duplicates(subset=["raw_time_utc"], keep="last")
    combined = combined.drop(columns=["_capture_sort"])
    return combined.reset_index(drop=True)


def merge_hour_snapshots(existing, observations):
    combined = pd.concat([existing, observations], ignore_index=True)
    required = {"raw_time_utc", "wind_dir"}
    if not required.issubset(combined.columns):
        return combined

    combined["raw_time_utc"] = pd.to_datetime(
        combined["raw_time_utc"], utc=True, errors="coerce"
    )
    combined["wind_dir"] = pd.to_numeric(combined["wind_dir"], errors="coerce")
    combined = combined.dropna(subset=["raw_time_utc", "wind_dir"])
    combined["_local_hour"] = (
        combined["raw_time_utc"]
        .dt.tz_convert("America/Argentina/Ushuaia")
        .dt.floor("h")
        .astype(str)
    )
    combined = combined.sort_values("raw_time_utc", kind="stable")
    combined = combined.drop_duplicates(subset=["_local_hour"], keep="first")
    combined = combined.drop(columns=["_local_hour"])
    combined["raw_time_utc"] = combined["raw_time_utc"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S.%f%z"
    )
    return combined.reset_index(drop=True)


def extract_metrics(payload):
    """Extrae viento, ráfaga, dirección, temp y presión de forma flexible."""
    # Si el JSON viene anidado (ej. {"data": {...}} o {"weather": {...}})
    if isinstance(payload, dict):
        for key in ["data", "weather", "current", "meteo"]:
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break

    def find_val(candidates):
        for k, v in payload.items():
            kl = k.lower()
            if any(c in kl for c in candidates):
                try:
                    # Limpia unidades si vienen como string (ej. "18.5 kt" o "12.3 °C")
                    if isinstance(v, str):
                        normalized = v.replace(",", ".")
                        num = "".join(ch for ch in normalized if ch.isdigit() or ch in ".-")
                        return float(num) if num else None
                    return float(v)
                except (ValueError, TypeError):
                    continue
        return None

    def find_direction():
        for key, value in payload.items():
            if "dir" not in key.lower():
                continue
            try:
                return float(value)
            except (ValueError, TypeError):
                return CARDINAL_DIRECTIONS.get(str(value).strip().upper())
        return None

    wind_speed_kph = find_val(["wind_speed", "wind", "viento", "vel", "speed"])
    wind_gust_kph = find_val(["gust", "rafaga", "ráfaga", "max"])
    return {
        "wind_speed": round(wind_speed_kph / 1.852, 1) if wind_speed_kph is not None else None,
        "wind_gust": round(wind_gust_kph / 1.852, 1) if wind_gust_kph is not None else None,
        "wind_dir": find_direction(),
        "temp": find_val(["temp", "temperatura"]),
        "pressure": find_val(["press", "presion", "presión", "baro", "hpa"])
    }

def main():
    os.makedirs("data", exist_ok=True)
    resp = requests.get(PROXY_URL, timeout=30)
    resp.raise_for_status()
    raw = resp.json()

    metrics = extract_metrics(raw)
    now_utc = datetime.now(timezone.utc)
    # Los modelos entregan datos horarios; alinear cada medición a la hora más cercana.
    aligned_hour = now_utc.replace(minute=0, second=0, microsecond=0)
    if now_utc.minute >= 30:
        aligned_hour += timedelta(hours=1)
    aligned_ts = aligned_hour.isoformat()

    row = {
        "timestamp_utc": aligned_ts,
        "raw_time_utc": now_utc.isoformat(),
        **metrics
    }

    df_new = pd.DataFrame([row])
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        df = merge_observations(df, df_new)
    else:
        df = df_new

    df.to_csv(DATA_FILE, index=False)

    if os.path.exists(SNAPSHOT_FILE):
        snapshots = pd.read_csv(SNAPSHOT_FILE)
    else:
        snapshots = pd.DataFrame()
    snapshots = merge_hour_snapshots(snapshots, df)
    snapshots.to_csv(SNAPSHOT_FILE, index=False)
    print(f"Guardado real EARG ({aligned_ts}): {metrics}")

if __name__ == "__main__":
    main()
