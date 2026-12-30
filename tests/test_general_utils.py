import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from utils.general_utils import (
    create_new_dir,
    create_new_filename,
    map_first_day_tenor,
    map_tenor_period,
    parse_relative_tenor,
    period_to_months,
    shift_non_nan,
)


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


class TenorLabelTests(unittest.TestCase):
    def test_relative_tenor_maps_to_the_label_of_its_contract(self):
        cases = [
            ("2000-01-04", "m+2", "Mar 00"),
            ("2026-01-07", "q+1", "Q2 26"),
            ("2025-04-22", "y+1", "Cal 26"),
        ]
        for date, tenor, expected in cases:
            with self.subTest(date=date, tenor=tenor):
                result = map_tenor_period(pd.Timestamp(date), pd.Timestamp(date), tenor, 0, DEBUG_DIR)
                self.assertEqual(result.loc[pd.Timestamp(date)], expected)

    def test_contract_label_lists_its_months(self):
        self.assertEqual(period_to_months("Jul 26"), ["Jul26"])
        self.assertEqual(period_to_months("Q2 26"), ["Apr26", "May26", "Jun26"])
        self.assertEqual(period_to_months("Cal 26")[::11], ["Jan26", "Dec26"])
        with self.assertRaises(ValueError):
            period_to_months("Summer 26")

    def test_relative_tenor_needs_a_type_and_an_explicit_offset(self):
        self.assertEqual(parse_relative_tenor(" m+1 "), ("M", 1))
        self.assertEqual(parse_relative_tenor("Q+12"), ("Q", 12))
        for tenor in ("m1", "m+", "x+1", "m"):
            with self.subTest(tenor=tenor), self.assertRaises(ValueError):
                parse_relative_tenor(tenor)


class ShiftNonNanTests(unittest.TestCase):
    def test_shifts_over_missing_days(self):
        series = pd.Series([1.0, np.nan, 2.0, np.nan, 3.0])

        shifted = shift_non_nan(series, 1)

        # Each value moves to the next day that has one; days without a value stay empty
        np.testing.assert_array_equal(shifted.to_numpy(), [np.nan, np.nan, 1.0, np.nan, 2.0])


class OutputNumberingTests(unittest.TestCase):
    def test_new_outputs_never_reuse_an_existing_name(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)

            self.assertEqual(create_new_dir(root, "run").name, "run_0")
            self.assertEqual(create_new_dir(root, "run").name, "run_1")
            self.assertEqual(create_new_dir(root, "run", "12-00-00").name, "run_12-00-00_2")
            # Checkpoints rely on this order: model_0 is the first test fold, model_1 the second
            for expected in ("model_0.pth", "model_1.pth"):
                path = create_new_filename(root, "model", "pth")
                self.assertEqual(path.name, expected)
                path.touch()


if __name__ == "__main__":
    unittest.main()
