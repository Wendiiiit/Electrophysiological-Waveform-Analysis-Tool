"""
Unit tests for io_curve.py: row selection, value parsing, (dB, PtP) pairing
and settings validation for the I/O Graph. Lists of cell text in, no Qt.

Reading these values out of the GUI table, the dialog, plotting and export
are covered by Integration Testing/test_io_graph_widgets.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from io_curve import (
    COCHLEAR_HEADER,
    IOCurveSettings,
    collect_io_data,
    parse_db_values,
    selected_rows,
    validate_settings,
)


def make_settings(**overrides) -> IOCurveSettings:
    defaults = dict(
        measurement_name=COCHLEAR_HEADER,
        db_min=-1e6,
        db_max=1e6,
        auto_y=True,
        y_min=None,
        y_max=None,
    )
    defaults.update(overrides)
    return IOCurveSettings(**defaults)


# Same rows as the integration tests' standard table, deliberately out of
# dB order to test sorting. Row 3 has a "—" Vestibular placeholder.
DB = ["80", "60", "100", "70"]
COCH = ["120.5", "80.0", "200.0", "95.0"]
VEST = ["30.0", "20.0", "45.0", "—"]


# ─────────────────────────────────────────────────────────────────────
# selected_rows
# ─────────────────────────────────────────────────────────────────────

class TestSelectedRows:
    def test_returns_only_checked(self):
        assert selected_rows({0: True, 1: False, 2: True}) == [0, 2]

    def test_empty(self):
        assert selected_rows({}) == []

    def test_none_checked(self):
        assert selected_rows({0: False, 1: False}) == []

    def test_preserves_dict_order(self):
        assert selected_rows({5: True, 1: True, 3: True}) == [5, 1, 3]


# ─────────────────────────────────────────────────────────────────────
# parse_db_values
# ─────────────────────────────────────────────────────────────────────

class TestParseDbValues:
    def test_collects_valid_values(self):
        assert parse_db_values(["80", "60", "100"]) == [80.0, 60.0, 100.0]

    @pytest.mark.parametrize("bad", ["—", "", "abc", "nan", "inf", "-inf"])
    def test_skips_invalid_and_non_finite(self, bad):
        assert parse_db_values(["50", bad, "70"]) == [50.0, 70.0]

    def test_skips_missing_cells(self):
        assert parse_db_values(["50", None]) == [50.0]

    def test_accepts_negative_and_decimal_values(self):
        assert parse_db_values(["-10.5", " 42 "]) == [-10.5, 42.0]

    def test_empty(self):
        assert parse_db_values([]) == []


# ─────────────────────────────────────────────────────────────────────
# collect_io_data
# ─────────────────────────────────────────────────────────────────────

class TestCollectIoData:
    def collect(self, db, ptp, db_min=-1e6, db_max=1e6):
        return collect_io_data(db, ptp, db_min, db_max)

    def test_sorted_by_db(self):
        x, y = self.collect(DB, COCH)
        np.testing.assert_array_equal(x, [60, 70, 80, 100])
        np.testing.assert_array_equal(y, [80.0, 95.0, 120.5, 200.0])

    def test_returns_float_arrays(self):
        x, y = self.collect(DB[:2], COCH[:2])
        assert isinstance(x, np.ndarray) and x.dtype == float
        assert isinstance(y, np.ndarray) and y.dtype == float

    def test_skips_placeholder_ptp(self):
        x, y = self.collect(DB, VEST)
        np.testing.assert_array_equal(x, [60, 80, 100])
        np.testing.assert_array_equal(y, [20.0, 30.0, 45.0])

    def test_db_range_is_inclusive(self):
        x, _ = self.collect(DB, COCH, db_min=70, db_max=80)
        np.testing.assert_array_equal(x, [70, 80])

    def test_repeated_db_kept_separate_and_stable(self):
        x, y = self.collect(["80", "60", "80", "80"], ["1.0", "2.0", "3.0", "4.0"])
        np.testing.assert_array_equal(x, [60, 80, 80, 80])
        # Stable sort: duplicates keep their original row order, no averaging.
        np.testing.assert_array_equal(y, [2.0, 1.0, 3.0, 4.0])

    @pytest.mark.parametrize("bad_db, bad_ptp", [("nan", "1"), ("1", "inf"), ("x", "1"), ("1", "")])
    def test_skips_non_finite_or_unparseable(self, bad_db, bad_ptp):
        x, y = self.collect(["60", bad_db, "70"], ["1", bad_ptp, "2"])
        np.testing.assert_array_equal(x, [60, 70])
        np.testing.assert_array_equal(y, [1, 2])

    def test_skips_missing_cells(self):
        x, _ = self.collect(["60", None, "70", "80"], ["1", "5", None, "3"])
        np.testing.assert_array_equal(x, [60, 80])

    def test_negative_ptp_values_are_kept(self):
        _, y = self.collect(["60", "70"], ["-5", "0"])
        np.testing.assert_array_equal(y, [-5, 0])

    def test_exactly_two_points_is_enough(self):
        x, _ = self.collect(DB[:2], COCH[:2])
        assert len(x) == 2

    @pytest.mark.parametrize("n", [0, 1])
    def test_fewer_than_two_points_raises(self, n):
        with pytest.raises(ValueError, match="At least two"):
            self.collect(DB[:n], COCH[:n])

    def test_range_excluding_all_but_one_raises(self):
        with pytest.raises(ValueError, match="At least two"):
            self.collect(DB, COCH, db_min=100, db_max=200)


# ─────────────────────────────────────────────────────────────────────
# validate_settings
# ─────────────────────────────────────────────────────────────────────

class TestValidateSettings:
    def test_defaults_are_valid(self):
        assert validate_settings(make_settings()) is None

    def test_db_min_greater_than_max(self):
        assert validate_settings(make_settings(db_min=90, db_max=80)) == (
            "Minimum dB must be smaller than or equal to maximum dB."
        )

    def test_db_min_equal_max_is_allowed(self):
        assert validate_settings(make_settings(db_min=80, db_max=80)) is None

    @pytest.mark.parametrize("y_min, y_max", [(100.0, 50.0), (50.0, 50.0)])
    def test_invalid_manual_y_range(self, y_min, y_max):
        settings = make_settings(auto_y=False, y_min=y_min, y_max=y_max)
        assert validate_settings(settings) == "Y-axis minimum must be smaller than Y-axis maximum."

    def test_valid_manual_y_range(self):
        assert validate_settings(make_settings(auto_y=False, y_min=0.0, y_max=1.0)) is None

    def test_db_error_reported_before_y_error(self):
        settings = make_settings(db_min=90, db_max=80, auto_y=False, y_min=5.0, y_max=1.0)
        assert validate_settings(settings).startswith("Minimum dB")
