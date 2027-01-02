import unittest

import pandas as pd

from src.collect_real import merge_hour_snapshots, merge_observations
from src.train_and_predict import build_observed_direction_history


class ObservationHistoryTests(unittest.TestCase):
    def test_hour_snapshot_never_replaces_first_fixed_record(self):
        existing = pd.DataFrame([{
            "timestamp_utc": "2027-01-01T22:00:00+00:00",
            "raw_time_utc": "2027-01-01T22:04:00+00:00",
            "wind_dir": 90,
        }])
        later_captures = pd.DataFrame([
            {
                "timestamp_utc": "2027-01-01T22:00:00+00:00",
                "raw_time_utc": "2027-01-01T22:09:00+00:00",
                "wind_dir": 135,
            },
            {
                "timestamp_utc": "2027-01-01T22:00:00+00:00",
                "raw_time_utc": "2027-01-01T22:14:00+00:00",
                "wind_dir": 180,
            },
        ])

        snapshots = merge_hour_snapshots(existing, later_captures)

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots.iloc[0]["wind_dir"], 90)

    def test_direction_history_uses_rio_grande_local_hour(self):
        observations = pd.DataFrame([
            {
                "timestamp_utc": "2027-01-02T02:00:00+00:00",
                "raw_time_utc": "2027-01-02T02:10:52+00:00",
                "wind_dir": 225,
            },
            {
                "timestamp_utc": "2027-01-02T01:00:00+00:00",
                "raw_time_utc": "2027-01-02T00:52:21+00:00",
                "wind_dir": 247.5,
            },
            {
                "timestamp_utc": "2027-01-02T02:00:00+00:00",
                "raw_time_utc": "2027-01-02T02:04:00+00:00",
                "wind_dir": 270,
            },
        ])

        history = build_observed_direction_history(observations)

        self.assertEqual(
            history[pd.Timestamp("2027-01-02T00:00:00+00:00")],
            [{"time_utc": "2027-01-02T00:52:21+00:00", "degrees": 247.5}],
        )
        self.assertEqual(
            history[pd.Timestamp("2027-01-02T02:00:00+00:00")],
            [{"time_utc": "2027-01-02T02:04:00+00:00", "degrees": 270.0}],
        )

    def test_merge_replaces_same_capture_but_keeps_distinct_samples(self):
        existing = pd.DataFrame([
            {
                "timestamp_utc": "2027-01-01T10:00:00+00:00",
                "raw_time_utc": "2027-01-01T09:32:00+00:00",
                "wind_dir": 90,
            },
            {
                "timestamp_utc": "2027-01-01T10:00:00+00:00",
                "raw_time_utc": "2027-01-01T10:01:00+00:00",
                "wind_dir": 135,
            },
        ])
        new = pd.DataFrame([{
            "timestamp_utc": "2027-01-01T10:00:00+00:00",
            "raw_time_utc": "2027-01-01T10:01:00+00:00",
            "wind_dir": 180,
        }])

        merged = merge_observations(existing, new)

        self.assertEqual(len(merged), 2)
        self.assertEqual(
            merged.loc[
                merged["raw_time_utc"] == "2027-01-01T10:01:00+00:00",
                "wind_dir",
            ].iloc[0],
            180,
        )

    def test_merge_keeps_distinct_samples_aligned_to_same_hour(self):
        existing = pd.DataFrame([{
            "timestamp_utc": "2027-01-01T10:00:00+00:00",
            "raw_time_utc": "2027-01-01T09:32:00+00:00",
            "wind_dir": 90,
        }])
        new = pd.DataFrame([{
            "timestamp_utc": "2027-01-01T10:00:00+00:00",
            "raw_time_utc": "2027-01-01T10:01:00+00:00",
            "wind_dir": 135,
        }])

        merged = merge_observations(existing, new)

        self.assertEqual(len(merged), 2)

    def test_direction_history_keeps_first_capture_in_its_hour(self):
        observations = pd.DataFrame([
            {
                "timestamp_utc": "2027-01-01T22:00:00+00:00",
                "raw_time_utc": "2027-01-01T22:09:00+00:00",
                "wind_dir": 135,
            },
            {
                "timestamp_utc": "2027-01-01T22:00:00+00:00",
                "raw_time_utc": "2027-01-01T22:04:00+00:00",
                "wind_dir": 90,
            },
            {
                "timestamp_utc": "2027-01-01T23:00:00+00:00",
                "raw_time_utc": "2027-01-01T23:07:00+00:00",
                "wind_dir": 225,
            },
            {
                "timestamp_utc": "2027-01-01T23:00:00+00:00",
                "raw_time_utc": "2027-01-01T23:12:00+00:00",
                "wind_dir": 270,
            },
        ])

        history = build_observed_direction_history(observations)

        self.assertEqual(
            history[pd.Timestamp("2027-01-01T22:00:00+00:00")],
            [{"time_utc": "2027-01-01T22:04:00+00:00", "degrees": 90.0}],
        )
        self.assertEqual(
            history[pd.Timestamp("2027-01-01T23:00:00+00:00")],
            [{"time_utc": "2027-01-01T23:07:00+00:00", "degrees": 225.0}],
        )


if __name__ == "__main__":
    unittest.main()
