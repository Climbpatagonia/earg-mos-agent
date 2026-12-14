
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

REAL_FILE = "data/real_earg.csv"
HIST_FILE = "data/forecasts_history.csv"
LATEST_FILE = "data/latest_models.csv"
OUTPUT_JSON = "data/pronostico_personalizado.json"

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless"]
MIN_SAMPLES_TO_TRAIN = 48  # Mínimo de horas reales vs pronosticadas para activar ML

def add_cyclical_features(df):
    dt = pd.to_datetime(df["valid_time_utc"], utc=True)
    df["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
    for m in MODELS:
        rad = np.deg2rad(df[f"{m}_dir"].fillna(0))
        df[f"{m}_dir_sin"] = np.sin(rad)
        df[f"{m}_dir_cos"] = np.cos(rad)
    return df

def main():
    if not os.path.exists(LATEST_FILE):
        print("Aún no hay pronósticos descargados.")
        return

    df_latest = pd.read_csv(LATEST_FILE)
    df_latest = add_cyclical_features(df_latest)

    feature_cols = (
        [f"{m}_wind" for m in MODELS] +
        [f"{m}_gust" for m in MODELS] +
        [f"{m}_dir_sin" for m in MODELS] +
        [f"{m}_dir_cos" for m in MODELS] +
        ["hour_sin", "hour_cos"]
    )

    model_scores = {}
    mode = "warming_up_ensemble"

    # Si tenemos datos reales e historial, evaluamos y entrenamos
    if os.path.exists(REAL_FILE) and os.path.exists(HIST_FILE):
        df_real = pd.read_csv(REAL_FILE).dropna(subset=["wind_speed"])
        df_hist = pd.read_csv(HIST_FILE)

        # Tomamos el pronóstico más reciente emitido antes de cada medición real
        df_hist = df_hist.sort_values("run_time_utc").drop_duplicates(subset=["valid_time_utc"], keep="last")
        merged = pd.merge(
            df_real,
            df_hist,
            left_on="timestamp_utc",
            right_on="valid_time_utc",
            how="inner"
        )
        merged = add_cyclical_features(merged)
        merged = merged.dropna(subset=feature_cols[:3])

        # Ranking de precisión de cada modelo global frente a la EARG
        for m in MODELS:
            valid = merged.dropna(subset=[f"{m}_wind", "wind_speed"])
            if len(valid) > 0:
                mae = mean_absolute_error(valid["wind_speed"], valid[f"{m}_wind"])
                bias = (valid[f"{m}_wind"] - valid["wind_speed"]).mean()
                model_scores[m] = {
                    "mae_kn": round(float(mae), 2),
                    "bias_kn": round(float(bias), 2),
                    "samples": int(len(valid))
                }

        # Entrenamiento de Machine Learning si hay suficientes muestras
        train_df = merged.dropna(subset=feature_cols + ["wind_speed"])
        if len(train_df) >= MIN_SAMPLES_TO_TRAIN:
            X_train = train_df[feature_cols]
            X_pred = df_latest[feature_cols].fillna(df_latest[feature_cols].mean())

            rf_wind = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
            rf_wind.fit(X_train, train_df["wind_speed"])
            df_latest["earg_predicted_wind_kn"] = np.round(rf_wind.predict(X_pred), 1)

            if train_df["wind_gust"].notna().sum() >= MIN_SAMPLES_TO_TRAIN:
                gust_df = train_df.dropna(subset=["wind_gust"])
                rf_gust = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
                rf_gust.fit(gust_df[feature_cols], gust_df["wind_gust"])
                df_latest["earg_predicted_gust_kn"] = np.round(rf_gust.predict(X_pred), 1)
            else:
                df_latest["earg_predicted_gust_kn"] = np.round(df_latest[[f"{m}_gust" for m in MODELS]].mean(axis=1), 1)

            mode = "ml_mos_active"

    # Modo inicial mientras junta las primeras 48h de datos
    if mode == "warming_up_ensemble":
        df_latest["earg_predicted_wind_kn"] = np.round(df_latest[[f"{m}_wind" for m in MODELS]].mean(axis=1), 1)
        df_latest["earg_predicted_gust_kn"] = np.round(df_latest[[f"{m}_gust" for m in MODELS]].mean(axis=1), 1)

    # Dirección circular promedio
    sin_mean = df_latest[[f"{m}_dir_sin" for m in MODELS]].mean(axis=1)
    cos_mean = df_latest[[f"{m}_dir_cos" for m in MODELS]].mean(axis=1)
    df_latest["earg_predicted_dir_deg"] = np.round((np.rad2deg(np.arctan2(sin_mean, cos_mean)) + 360) % 360).astype(int)

    # Exportar JSON limpio para consumir desde cualquier app o web
    forecast_list = []
    for _, r in df_latest.iterrows():
        forecast_list.append({
            "time_utc": r["valid_time_utc"],
            "wind_kn": float(r["earg_predicted_wind_kn"]),
            "gust_kn": float(r["earg_predicted_gust_kn"]),
            "dir_deg": int(r["earg_predicted_dir_deg"]),
            "raw_models_wind_kn": {
                "ecmwf": r["ecmwf_ifs025_wind"],
                "gfs": r["gfs_seamless_wind"],
                "icon": r["icon_seamless_wind"]
            }
        })

    output = {
        "station": "EARG - Río Grande (-53.772, -67.702)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "agent_mode": mode,
        "model_accuracy_ranking": model_scores,
        "forecast": forecast_list
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Pronóstico generado en modo: {mode}")

if __name__ == "__main__":
    main()
