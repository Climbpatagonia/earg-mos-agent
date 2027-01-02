
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

REAL_FILE = "data/real_earg.csv"
SNAPSHOT_FILE = "data/direction_snapshots.csv"
HIST_FILE = "data/forecasts_history.csv"
LATEST_FILE = "data/latest_models.csv"
OUTPUT_JSON = "data/pronostico_personalizado.json"

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "ecmwf_ifs"]
MIN_SAMPLES_TO_TRAIN = 48  # Mínimo de horas reales vs pronosticadas para activar ML

def add_cyclical_features(df):
    dt = pd.to_datetime(df["valid_time_utc"], utc=True)
    df["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
    for m in MODELS:
        rad = np.deg2rad(pd.to_numeric(df[f"{m}_dir"], errors="coerce"))
        df[f"{m}_dir_sin"] = np.sin(rad)
        df[f"{m}_dir_cos"] = np.cos(rad)
    return df

def add_lead_hours(df):
    valid = pd.to_datetime(df["valid_time_utc"], utc=True)
    run = pd.to_datetime(df["run_time_utc"], utc=True)
    df["lead_hours"] = ((valid - run).dt.total_seconds() / 3600).clip(lower=0)
    return df


def new_forest():
    return RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)


def validate_forest(train_df, feature_cols, n_splits=3):
    """Validación temporal expansiva en la mitad más reciente de horas (sin fuga)."""
    hours = np.sort(train_df["timestamp_utc"].unique())
    if len(hours) < 8:
        return None
    start_idx = max(len(hours) // 2, len(hours) - max(len(hours) // 4, 4) * n_splits)
    fold_bounds = np.linspace(start_idx, len(hours), num=n_splits + 1, dtype=int)
    wind_cols = [f"{m}_wind" for m in MODELS]

    y_true = []
    preds = {"random_forest": [], "ensemble": [], "ensemble_corregido": []}
    for i in range(n_splits):
        cut_start = hours[fold_bounds[i]]
        past = train_df[train_df["timestamp_utc"] < cut_start]
        if i + 1 < n_splits:
            cut_end = hours[fold_bounds[i + 1]]
            recent = train_df[
                (train_df["timestamp_utc"] >= cut_start) & (train_df["timestamp_utc"] < cut_end)
            ]
        else:
            recent = train_df[train_df["timestamp_utc"] >= cut_start]
        if past.empty or recent.empty:
            continue
        bias = past[wind_cols].sub(past["wind_speed"], axis=0).mean()
        rf = new_forest().fit(past[feature_cols], past["wind_speed"])
        y_true.extend(recent["wind_speed"].tolist())
        preds["random_forest"].extend(rf.predict(recent[feature_cols]).tolist())
        preds["ensemble"].extend(recent[wind_cols].mean(axis=1).tolist())
        preds["ensemble_corregido"].extend((recent[wind_cols] - bias).clip(lower=0).mean(axis=1).tolist())

    if not y_true:
        return None
    return {
        name: round(float(mean_absolute_error(y_true, values)), 2)
        for name, values in preds.items()
    }


def clean_json(value):
    """Convierte NaN en null para que el navegador pueda leer el JSON."""
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def circular_direction_difference(forecast_deg, observed_deg):
    if pd.isna(forecast_deg) or pd.isna(observed_deg):
        return None
    return round(float((float(forecast_deg) - float(observed_deg) + 180) % 360 - 180), 1)


def build_observed_direction_history(observations):
    required = {"timestamp_utc", "wind_dir"}
    if not required.issubset(observations.columns):
        return {}

    observations = observations.copy()
    observations["timestamp_utc"] = pd.to_datetime(
        observations["timestamp_utc"], format="mixed", utc=True, errors="coerce"
    )
    observations["wind_dir"] = pd.to_numeric(observations["wind_dir"], errors="coerce")
    if "raw_time_utc" in observations.columns:
        observations["raw_time_utc"] = pd.to_datetime(
            observations["raw_time_utc"], format="mixed", utc=True, errors="coerce"
        )
    else:
        observations["raw_time_utc"] = observations["timestamp_utc"]
    observations = observations.dropna(subset=["timestamp_utc", "wind_dir", "raw_time_utc"])
    observations = observations.sort_values("raw_time_utc")

    history = {}
    for row in observations.itertuples(index=False):
        local_capture = row.raw_time_utc.tz_convert("America/Argentina/Ushuaia")
        history_hour = local_capture.floor("h").tz_convert("UTC")
        if history_hour not in history:
            history[history_hour] = [{
                "time_utc": row.raw_time_utc.isoformat(),
                "degrees": round(float(row.wind_dir), 1)
            }]
    return history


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

    model_scores = {
        m: {"mae_kn": None, "bias_kn": None, "samples": 0}
        for m in MODELS
    }
    model_biases = {}
    calibration_samples = 0
    mode = "warming_up_ensemble"
    validation = None

    # Si tenemos datos reales e historial, evaluamos y entrenamos
    if os.path.exists(REAL_FILE) and os.path.exists(HIST_FILE):
        df_real = pd.read_csv(REAL_FILE).dropna(subset=["wind_speed"])
        df_hist = pd.read_csv(HIST_FILE)

        df_real["timestamp_utc"] = pd.to_datetime(df_real["timestamp_utc"], format="mixed", utc=True, errors="coerce")
        df_real = df_real.dropna(subset=["timestamp_utc"])
        if "raw_time_utc" in df_real.columns:
            df_real["_raw_sort"] = pd.to_datetime(df_real["raw_time_utc"], format="mixed", utc=True, errors="coerce")
            df_real = df_real.sort_values("_raw_sort", kind="stable").drop_duplicates(
                subset=["timestamp_utc"], keep="last"
            ).drop(columns=["_raw_sort"])
        df_hist["run_time_utc"] = pd.to_datetime(df_hist["run_time_utc"], format="mixed", utc=True, errors="coerce")
        df_hist["valid_time_utc"] = pd.to_datetime(df_hist["valid_time_utc"], format="mixed", utc=True, errors="coerce")
        df_hist = df_hist.dropna(subset=["run_time_utc", "valid_time_utc"])
        df_hist = df_hist[df_hist["run_time_utc"] <= df_hist["valid_time_utc"]]
        df_leads = add_lead_hours(df_hist.copy())
        # Una muestra por hora y por día de anticipación (0-24, 24-48, 48-72 h)
        df_leads["lead_day"] = df_leads["lead_hours"] // 24
        df_leads = df_leads.sort_values("run_time_utc").drop_duplicates(
            subset=["valid_time_utc", "lead_day"], keep="last"
        )
        df_hist = df_hist.sort_values("run_time_utc").drop_duplicates(subset=["valid_time_utc"], keep="last")
        merged = pd.merge(
            df_real,
            df_hist,
            left_on="timestamp_utc",
            right_on="valid_time_utc",
            how="inner"
        )
        merged = add_cyclical_features(merged)

        model_wind_cols = [f"{m}_wind" for m in MODELS]
        comparable_samples = merged[
            merged[model_wind_cols].notna().any(axis=1)
        ].sort_values("timestamp_utc")
        calibration = comparable_samples.tail(MIN_SAMPLES_TO_TRAIN)
        calibration_samples = len(calibration)
        if calibration_samples:
            # Count aligned EARG timestamps; estimate each model's bias from its available pairs.
            for m in MODELS:
                valid = calibration.dropna(subset=[f"{m}_wind", "wind_speed"])
                if not valid.empty:
                    model_biases[m] = float(
                        (valid[f"{m}_wind"] - valid["wind_speed"]).mean()
                    )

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

        # Machine Learning: solo si hay horas suficientes y supera a los promedios
        train_df = add_cyclical_features(pd.merge(
            df_real, df_leads, left_on="timestamp_utc", right_on="valid_time_utc", how="inner"
        ))
        ml_features = feature_cols + ["lead_hours"]
        # scikit-learn >= 1.4 maneja NaN nativamente; exigir al menos 3 modelos de viento
        # evita descartar horas válidas cuando un modelo puntual no está disponible.
        train_df = train_df.dropna(subset=["wind_speed", "lead_hours", "hour_sin", "hour_cos"])
        train_df = train_df[train_df[model_wind_cols].notna().sum(axis=1) >= min(3, len(MODELS))]
        if train_df["timestamp_utc"].nunique() >= MIN_SAMPLES_TO_TRAIN:
            validation = validate_forest(train_df, ml_features)
            forest_wins = (
                validation is not None
                and validation["random_forest"] < min(
                    validation["ensemble"], validation["ensemble_corregido"]
                )
            )
            if forest_wins:
                df_latest = add_lead_hours(df_latest)
                available_models = df_latest[model_wind_cols].notna().sum(axis=1)
                usable_mask = available_models >= min(3, len(MODELS))
                fallback_wind = df_latest[model_wind_cols].mean(axis=1)
                fallback_gust = df_latest[[f"{m}_gust" for m in MODELS]].mean(axis=1)

                rf_wind = new_forest().fit(train_df[ml_features], train_df["wind_speed"])
                pred_wind = fallback_wind.copy()
                if usable_mask.any():
                    pred_wind.loc[usable_mask] = rf_wind.predict(df_latest.loc[usable_mask, ml_features])
                df_latest["earg_predicted_wind_kn"] = np.round(pred_wind, 1)

                gust_df = train_df.dropna(subset=["wind_gust"])
                if gust_df["timestamp_utc"].nunique() >= MIN_SAMPLES_TO_TRAIN:
                    rf_gust = new_forest().fit(gust_df[ml_features], gust_df["wind_gust"])
                    pred_gust = fallback_gust.copy()
                    if usable_mask.any():
                        pred_gust.loc[usable_mask] = rf_gust.predict(df_latest.loc[usable_mask, ml_features])
                    df_latest["earg_predicted_gust_kn"] = np.round(pred_gust, 1)
                else:
                    df_latest["earg_predicted_gust_kn"] = np.round(fallback_gust, 1)

                mode = "ml_mos_active"

    # Modo inicial mientras junta las primeras 48h de datos
    if mode == "warming_up_ensemble":
        df_latest["earg_predicted_wind_kn"] = np.round(df_latest[[f"{m}_wind" for m in MODELS]].mean(axis=1), 1)
        df_latest["earg_predicted_gust_kn"] = np.round(df_latest[[f"{m}_gust" for m in MODELS]].mean(axis=1), 1)

    trend_model_cols = []
    for m in MODELS:
        trend_col = f"{m}_trend_wind_kn"
        bias = model_biases.get(m, 0.0)
        df_latest[trend_col] = (df_latest[f"{m}_wind"] - bias).clip(lower=0)
        trend_model_cols.append(trend_col)
    df_latest["trend_wind_kn"] = np.round(df_latest[trend_model_cols].mean(axis=1), 1)

    # Dirección circular promedio
    sin_mean = df_latest[[f"{m}_dir_sin" for m in MODELS]].mean(axis=1)
    cos_mean = df_latest[[f"{m}_dir_cos" for m in MODELS]].mean(axis=1)
    df_latest["earg_predicted_dir_deg"] = np.round((np.rad2deg(np.arctan2(sin_mean, cos_mean)) + 360) % 360)

    observed_direction_history = {}
    observation_file = SNAPSHOT_FILE if os.path.exists(SNAPSHOT_FILE) else REAL_FILE
    if os.path.exists(observation_file):
        df_observations = pd.read_csv(observation_file)
        observed_direction_history = build_observed_direction_history(df_observations)

    # Exportar JSON limpio para consumir desde cualquier app o web
    forecast_list = []
    # Se omiten las horas sin ningún dato de viento
    for _, r in df_latest.dropna(subset=["earg_predicted_wind_kn"]).iterrows():
        valid_time = pd.to_datetime(r["valid_time_utc"], utc=True)
        direction_history = observed_direction_history.get(valid_time, [])
        observed_dir = direction_history[-1]["degrees"] if direction_history else None
        model_directions = {
            "ecmwf": r["ecmwf_ifs025_dir"],
            "gfs": r["gfs_seamless_dir"],
            "icon": r["icon_seamless_dir"],
            "ifs_hres": r["ecmwf_ifs_dir"]
        }
        forecast_list.append({
            "time_utc": r["valid_time_utc"],
            "wind_kn": float(r["earg_predicted_wind_kn"]),
            "trend_wind_kn": float(r["trend_wind_kn"]),
            "gust_kn": float(r["earg_predicted_gust_kn"]),
            "dir_deg": None if pd.isna(r["earg_predicted_dir_deg"]) else int(r["earg_predicted_dir_deg"]),
            "observed_dir_deg": observed_dir,
            "observed_direction_history": direction_history,
            "direction_deviation_deg": circular_direction_difference(
                r["earg_predicted_dir_deg"], observed_dir
            ),
            "model_direction_deviations_deg": {
                model: circular_direction_difference(direction, observed_dir)
                for model, direction in model_directions.items()
            },
            "raw_models_wind_kn": {
                "ecmwf": r["ecmwf_ifs025_wind"],
                "gfs": r["gfs_seamless_wind"],
                "icon": r["icon_seamless_wind"],
                "ifs_hres": r["ecmwf_ifs_wind"]
            }
        })

    output = {
        "station": "EARG - Río Grande (-53.772, -67.702)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "agent_mode": mode,
        "validation_mae_kn": validation,
        "model_accuracy_ranking": model_scores,
        "trend_calibration": {
            "status": (
                "bias_corrected" if calibration_samples >= MIN_SAMPLES_TO_TRAIN
                else "provisional" if calibration_samples
                else "warming_up"
            ),
            "samples": calibration_samples,
            "required_samples": MIN_SAMPLES_TO_TRAIN,
            "model_bias_kn": {
                m: round(model_biases[m], 2) for m in MODELS
            } if calibration_samples else {}
        },
        "forecast": forecast_list
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(clean_json(output), f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"Pronóstico generado en modo: {mode}")

if __name__ == "__main__":
    main()
