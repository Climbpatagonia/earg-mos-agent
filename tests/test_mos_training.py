import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from collect_real import extract_metrics
from train_and_predict import add_lead_hours, clean_json


def test_wind_speed_ignores_direction_and_gust():
    metrics = extract_metrics({"windDirection": 270, "windGust": 37.04, "windSpeed": 18.52})
    assert metrics["wind_speed"] == 10.0
    assert metrics["wind_gust"] == 20.0


def test_lead_hours():
    frame = pd.DataFrame({
        "run_time_utc": ["2027-01-01T00:00:00+00:00"],
        "valid_time_utc": ["2027-01-03T00:00:00+00:00"],
    })
    assert add_lead_hours(frame)["lead_hours"].iloc[0] == 48


def test_clean_json_replaces_nan():
    assert clean_json({"a": [float("nan"), 1.5]}) == {"a": [None, 1.5]}
