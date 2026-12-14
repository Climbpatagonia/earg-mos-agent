
import os
import json
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone

PROXY_URL = "https://earg-weather-proxy.onrender.com/"
DATA_FILE = "data/real_earg.csv"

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
                        num = "".join(ch for ch in v if ch.isdigit() or ch in ".-")
                        return float(num) if num else None
                    return float(v)
                except (ValueError, TypeError):
                    continue
        return None

    return {
        "wind_speed": find_val(["wind_speed", "wind", "viento", "vel", "speed"]),
        "wind_gust": find_val(["gust", "rafaga", "ráfaga", "max"]),
        "wind_dir": find_val(["dir", "direccion", "dirección", "deg", "rumbo"]),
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
        df = pd.concat([df, df_new], ignore_index=True)
        df = df.drop_duplicates(subset=["timestamp_utc"], keep="last")
    else:
        df = df_new

    df.to_csv(DATA_FILE, index=False)
    print(f"Guardado real EARG ({aligned_ts}): {metrics}")

if __name__ == "__main__":
    main()
