
import os
import json
import re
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
        combined["raw_time_utc"], format="mixed", utc=True, errors="coerce"
    )
    combined = combined.sort_values("_capture_sort", kind="stable")
    combined = combined.drop_duplicates(subset=["raw_time_utc"], keep="last")
    combined = combined.drop(columns=["_capture_sort"])
    return combined.reset_index(drop=True)


def merge_hour_snapshots(existing, observations):
    required = {"raw_time_utc", "wind_dir"}
    if not required.issubset(observations.columns):
        return existing

    def prepare(frame):
        if not required.issubset(frame.columns):
            return pd.DataFrame(columns=[*observations.columns, "_local_hour"])
        prepared = frame.copy()
        prepared["raw_time_utc"] = pd.to_datetime(
            prepared["raw_time_utc"], format="mixed", utc=True, errors="coerce"
        )
        prepared["wind_dir"] = pd.to_numeric(prepared["wind_dir"], errors="coerce")
        prepared = prepared.dropna(subset=["raw_time_utc", "wind_dir"])
        prepared["_local_hour"] = (
            prepared["raw_time_utc"]
            .dt.tz_convert("America/Argentina/Ushuaia")
            .dt.floor("h")
            .astype(str)
        )
        return prepared

    fixed = prepare(existing)
    fixed = fixed.sort_values("raw_time_utc", kind="stable")
    fixed = fixed.drop_duplicates(subset=["_local_hour"], keep="first")
    candidates = prepare(observations).sort_values("raw_time_utc", kind="stable")
    fixed_hours = set(fixed["_local_hour"])
    candidates = candidates[~candidates["_local_hour"].isin(fixed_hours)]
    candidates = candidates.drop_duplicates(subset=["_local_hour"], keep="first")
    combined = pd.concat([fixed, candidates], ignore_index=True)
    combined = combined.sort_values("raw_time_utc", kind="stable")
    combined = combined.drop(columns=["_local_hour"])
    combined["raw_time_utc"] = pd.to_datetime(
        combined["raw_time_utc"], format="mixed", utc=True, errors="coerce"
    )
    combined["raw_time_utc"] = combined["raw_time_utc"].map(
        lambda timestamp: timestamp.isoformat()
    )
    return combined.reset_index(drop=True)


def station_capture_time(payload, now_utc):
    station_time = None
    if isinstance(payload, dict):
        for key, value in payload.items():
            normalized_key = "".join(char for char in key.lower() if char.isalnum())
            if normalized_key in {"stationtime", "observationtime"} and value:
                station_time = value
                break
            if isinstance(value, dict):
                station_time = station_capture_time(value, now_utc)
                if station_time is not None:
                    return station_time

    if station_time is None:
        return None

    local_now = pd.Timestamp(now_utc).tz_convert("America/Argentina/Ushuaia")
    text = re.sub(r"\s*(?:hs?|h)\.?$", "", str(station_time), flags=re.IGNORECASE).strip()
    if len(text) <= 8 and ":" in text:
        parsed_time = pd.to_datetime(text, format="%H:%M:%S", errors="coerce")
        if pd.isna(parsed_time):
            parsed_time = pd.to_datetime(text, format="%H:%M", errors="coerce")
        if pd.isna(parsed_time):
            raise ValueError(f"No se pudo interpretar stationTime: {station_time}")
        local_capture = local_now.normalize() + pd.Timedelta(
            hours=parsed_time.hour,
            minutes=parsed_time.minute,
            seconds=parsed_time.second,
        )
        if local_capture > local_now + pd.Timedelta(minutes=5):
            local_capture -= pd.Timedelta(days=1)
        return local_capture.tz_convert("UTC").to_pydatetime()

    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        parsed = pd.to_datetime(text, errors="coerce")
    else:
        parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"No se pudo interpretar stationTime: {station_time}")
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("America/Argentina/Ushuaia")
    else:
        parsed = parsed.tz_convert("America/Argentina/Ushuaia")
    return parsed.tz_convert("UTC").to_pydatetime()


def extract_metrics(payload):
    """Extrae viento, ráfaga, dirección, temp y presión de forma flexible."""
    # Si el JSON viene anidado (ej. {"data": {...}} o {"weather": {...}})
    if isinstance(payload, dict):
        for key in ["data", "weather", "current", "meteo"]:
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break

    def find_val(candidates, exclude=()):
        for k, v in payload.items():
            kl = k.lower()
            if any(c in kl for c in candidates) and not any(x in kl for x in exclude):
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

    wind_speed_kph = find_val(["wind_speed", "wind", "viento", "vel", "speed"], exclude=("dir", "gust", "rafaga", "ráfaga", "max"))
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
    captured_at = station_capture_time(raw, now_utc)
    if captured_at is None:
        raise ValueError("EARG no informó stationTime; no se guarda una hora estimada.")
    # Los modelos entregan datos horarios; alinear cada medición a la hora más cercana.
    aligned_hour = captured_at.replace(minute=0, second=0, microsecond=0)
    if captured_at.minute >= 30:
        aligned_hour += timedelta(hours=1)
    aligned_ts = aligned_hour.isoformat()

    row = {
        "timestamp_utc": aligned_ts,
        "raw_time_utc": captured_at.isoformat(),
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
