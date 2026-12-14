import unittest
from pathlib import Path
import pandas as pd

from utils.general_utils import map_first_day_tenor


DEBUG_DIR = Path(__file__).resolve().parents[2] / "debug"


class TenorMappingTests(unittest.TestCase):
    def test_m_plus_1_normal_month(self):
        """M+1 mapping stays in the next month at ordinary dates."""
        cases = [
            ("2026-06-15", -1, "2026-07-01"),
            ("2026-06-15", 0, "2026-07-01"),
            ("2026-06-15", 1, "2026-07-01"),
            ("2026-06-15", 2, "2026-07-01"),
        ]
        for date, rolling_days, expected in cases:
            with self.subTest(date=date, rolling_days=rolling_days):
                result = map_first_day_tenor(
                    pd.Timestamp(date),
                    pd.Timestamp(date),
                    "m+1",
                    rolling_days,
                    DEBUG_DIR,
                )
                self.assertEqual(result.loc[pd.Timestamp(date)], pd.Timestamp(expected))

    def test_m_plus_1_end_of_year_rollover(self):
        """End-of-year M+1 mapping rolls across January only after the Baltic year-end boundary."""
        cases = [
            ("2026-12-23", -1, "2027-01-01"),
            ("2026-12-23", 0, "2027-01-01"),
            ("2026-12-23", 1, "2027-02-01"),
            ("2026-12-23", 2, "2027-02-01"),
            ("2026-12-24", -2, "2027-01-01"),
            ("2026-12-24", -1, "2027-01-01"),
            ("2026-12-24", 0, "2027-02-01"),
            ("2026-12-24", 1, "2027-02-01"),
            ("2026-12-24", 2, "2027-02-01"),
        ]
        for date, rolling_days, expected in cases:
            with self.subTest(date=date, rolling_days=rolling_days):
                result = map_first_day_tenor(
                    pd.Timestamp(date),
                    pd.Timestamp(date),
                    "m+1",
                    rolling_days,
                    DEBUG_DIR,
                )
                self.assertEqual(result.loc[pd.Timestamp(date)], pd.Timestamp(expected))

    def test_m_plus_0_forwards_over_year_end_holidays(self):
        """M+0 fills 29-31 December from the same December mapping."""
        result = map_first_day_tenor(
            pd.Timestamp("2026-12-23"),
            pd.Timestamp("2026-12-31"),
            "m+0",
            0,
            DEBUG_DIR,
        )

        expected = pd.Timestamp("2027-01-01")
        for date in ("2026-12-29", "2026-12-30", "2026-12-31"):
            with self.subTest(date=date):
                self.assertIn(pd.Timestamp(date), result.index)
                self.assertEqual(result.loc[pd.Timestamp(date)], expected)

    def test_m_plus_0_around_easter_holidays(self):
        """M+0 mapping and holiday exclusion work around Easter dates."""
        cases = [
            ("2026-04-02", -1, "2026-04-01"),
            ("2026-04-07", 0, "2026-04-01"),
            ("2026-04-07", 1, "2026-04-01"),
        ]
        for date, rolling_days, expected in cases:
            with self.subTest(date=date, rolling_days=rolling_days):
                result = map_first_day_tenor(
                    pd.Timestamp(date),
                    pd.Timestamp(date),
                    "m+0",
                    rolling_days,
                    DEBUG_DIR,
                )
                self.assertEqual(result.loc[pd.Timestamp(date)], pd.Timestamp(expected))

        for holiday in ("2026-04-03",):
            with self.subTest(holiday=holiday):
                result = map_first_day_tenor(
                    pd.Timestamp(holiday) - pd.Timedelta(days=1),
                    pd.Timestamp(holiday) + pd.Timedelta(days=1),
                    "m+0",
                    0,
                    DEBUG_DIR,
                )
                self.assertIn(pd.Timestamp(holiday), result.index)
                self.assertEqual(
                    result.loc[pd.Timestamp(holiday)],
                    result.loc[pd.Timestamp(holiday) - pd.Timedelta(days=1)],
                )


if __name__ == "__main__":
    unittest.main()
