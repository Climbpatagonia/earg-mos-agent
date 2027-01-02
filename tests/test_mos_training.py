import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.collect_models import should_update_models
from src.collect_real import extract_metrics
from src.train_and_predict import MODELS, add_lead_hours, clean_json, validate_forest


class MosTrainingTests(unittest.TestCase):
    def test_wind_speed_ignores_direction_and_gust(self):
        metrics = extract_metrics({"windDirection": 270, "windGust": 37.04, "windSpeed": 18.52})
        self.assertEqual(metrics["wind_speed"], 10.0)
        self.assertEqual(metrics["wind_gust"], 20.0)
        self.assertEqual(metrics["wind_dir"], 270.0)

    def test_gust_ignores_max_temperature_and_parses_noisy_strings(self):
        metrics = extract_metrics({
            "windSpeed": "18,52 km/h (promedio)",
            "maxTemperature": 25.0,
            "windDirectionLabel": "desconocida",
            "windDirection": "270°",
            "qnh": "1008.4 hPa",
        })
        self.assertEqual(metrics["wind_speed"], 10.0)
        self.assertIsNone(metrics["wind_gust"])
        self.assertEqual(metrics["wind_dir"], 270.0)
        self.assertEqual(metrics["pressure"], 1008.4)

    def test_should_update_models_respects_interval(self):
        now_utc = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmpdir:
            latest_path = os.path.join(tmpdir, "latest_models.csv")
            self.assertTrue(should_update_models(latest_path, now_utc))

            pd.DataFrame([{"run_time_utc": (now_utc - timedelta(hours=1)).isoformat()}]).to_csv(
                latest_path, index=False
            )
            self.assertFalse(should_update_models(latest_path, now_utc))

            pd.DataFrame([{"run_time_utc": (now_utc - timedelta(hours=3)).isoformat()}]).to_csv(
                latest_path, index=False
            )
            self.assertTrue(should_update_models(latest_path, now_utc))

    def test_lead_hours(self):
        frame = pd.DataFrame({
            "run_time_utc": ["2027-01-01T00:00:00+00:00"],
            "valid_time_utc": ["2027-01-03T00:00:00+00:00"],
        })
        self.assertEqual(add_lead_hours(frame)["lead_hours"].iloc[0], 48)

    def test_clean_json_replaces_nan(self):
        self.assertEqual(clean_json({"a": [float("nan"), 1.5]}), {"a": [None, 1.5]})

    def test_validate_forest_handles_missing_model_and_returns_scores(self):
        n = 48
        times = pd.date_range("2027-01-01", periods=n, freq="h", tz="UTC")
        rng = np.random.default_rng(0)
        wind = 10.0 + 4.0 * np.sin(np.arange(n) / 6.0)
        data = {
            "timestamp_utc": times,
            "wind_speed": wind,
            "hour_sin": np.sin(2 * np.pi * times.hour / 24.0),
            "hour_cos": np.cos(2 * np.pi * times.hour / 24.0),
            "lead_hours": np.full(n, 6.0),
        }
        feature_cols = ["hour_sin", "hour_cos", "lead_hours"]
        for i, m in enumerate(MODELS):
            col = wind + rng.normal(0, 0.5, size=n)
            if m == "ecmwf_ifs":
                col = col.astype(float)
                col[:10] = np.nan
            data[f"{m}_wind"] = col
            data[f"{m}_gust"] = col * 1.3
            data[f"{m}_dir_sin"] = np.zeros(n)
            data[f"{m}_dir_cos"] = np.ones(n)
            feature_cols.extend([f"{m}_wind", f"{m}_gust", f"{m}_dir_sin", f"{m}_dir_cos"])

        scores = validate_forest(pd.DataFrame(data), feature_cols)
        self.assertIsNotNone(scores)
        self.assertEqual(set(scores.keys()), {"random_forest", "ensemble", "ensemble_corregido"})


if __name__ == "__main__":
    unittest.main()
