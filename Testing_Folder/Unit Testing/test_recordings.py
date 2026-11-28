"""
Unit tests for recordings.py: waveform extraction, channel windows, row
labels and per-row PtP/SNR measurements. Plain DataFrames in, no Qt.

File loading (load_recordings) reads real workbooks and is covered by the
integration tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recordings import (
    PCM_COL_START,
    filter_channel_window,
    format_optional_value,
    get_waveform,
    merge_pcm,
    row_label,
    row_measurements,
)
from synthetic_recordings import (
    DEFAULT_TIMES,
    STANDARD_RECORDS,
    build_df,
    recording,
    snr_db,
    synthetic_pcm,
)


@pytest.fixture
def standard_df():
    return build_df(STANDARD_RECORDS)


def waveform(df, row=0, times=DEFAULT_TIMES):
    return get_waveform(df, np.asarray(times, dtype=float), row)


# ─────────────────────────────────────────────────────────────────────
# format_optional_value
# ─────────────────────────────────────────────────────────────────────

class TestFormatOptionalValue:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (1, "1.000"),
            (2.5, "2.500"),
            (1.23456, "1.235"),
            (-0.0004, "-0.000"),
            (np.float64(3.14159), "3.142"),
            ("2.5", "2.500"),
            (1e6, "1000000.000"),
        ],
    )
    def test_numbers_formatted_to_three_decimals(self, value, expected):
        assert format_optional_value(value) == expected

    @pytest.mark.parametrize("value", [None, np.nan, float("nan"), pd.NA, pd.NaT])
    def test_missing_values_are_na(self, value):
        assert format_optional_value(value) == "N/A"

    @pytest.mark.parametrize("value", ["abc", "", "—"])
    def test_non_numeric_text_is_na(self, value):
        assert format_optional_value(value) == "N/A"


# ─────────────────────────────────────────────────────────────────────
# merge_pcm
# ─────────────────────────────────────────────────────────────────────

class TestMergePcm:
    def test_empty_list_returns_empty_array(self):
        result = merge_pcm([])
        assert isinstance(result, np.ndarray) and result.size == 0

    def test_sums_elementwise(self):
        result = merge_pcm([np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])])
        np.testing.assert_array_equal(result, [11.0, 22.0, 33.0])

    def test_truncates_to_shortest(self):
        result = merge_pcm([np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 1.0])])
        np.testing.assert_array_equal(result, [2.0, 3.0])

    def test_single_array_is_returned_as_float(self):
        result = merge_pcm([np.array([1, 2, 3])])
        assert result.dtype == float
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])

    def test_inputs_not_modified(self):
        a = np.array([1.0, 2.0])
        merge_pcm([a, a])
        np.testing.assert_array_equal(a, [1.0, 2.0])


# ─────────────────────────────────────────────────────────────────────
# get_waveform
# ─────────────────────────────────────────────────────────────────────

class TestGetWaveform:
    def test_full_recording_is_aligned(self, standard_df):
        t, pcm = waveform(standard_df)
        assert len(t) == len(pcm) == len(DEFAULT_TIMES)
        np.testing.assert_array_equal(t, DEFAULT_TIMES)
        np.testing.assert_allclose(pcm, synthetic_pcm(DEFAULT_TIMES, seed=0))

    def test_trailing_blanks_mark_end_of_shorter_recording(self):
        short = synthetic_pcm(DEFAULT_TIMES)[:50]
        t, pcm = waveform(build_df([recording(pcm=short)]))
        assert len(t) == len(pcm) == 50
        # Same-source slicing: time and amplitude come from the same columns.
        np.testing.assert_array_equal(t, DEFAULT_TIMES[:50])
        np.testing.assert_allclose(pcm, short)

    def test_internal_gap_raises(self):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[30] = np.nan
        with pytest.raises(ValueError, match="missing PCM samples"):
            waveform(build_df([recording(pcm=pcm)]))

    def test_leading_gap_raises(self):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[0] = np.nan
        with pytest.raises(ValueError, match="missing PCM samples"):
            waveform(build_df([recording(pcm=pcm)]))

    def test_non_numeric_cell_is_treated_as_gap(self):
        df = build_df([recording()])
        col = df.columns[PCM_COL_START + 10]
        df[col] = df[col].astype(object)
        df.loc[0, col] = "bad"
        with pytest.raises(ValueError, match="missing PCM samples"):
            waveform(df)

    def test_all_blank_recording_raises(self):
        df = build_df([recording(pcm=[np.nan] * len(DEFAULT_TIMES))])
        with pytest.raises(ValueError, match="no PCM samples"):
            waveform(df)

    def test_no_file_loaded_raises(self):
        with pytest.raises(ValueError, match="No Excel file"):
            get_waveform(None, DEFAULT_TIMES, 0)

    def test_no_time_axis_raises(self, standard_df):
        with pytest.raises(ValueError, match="No time-axis"):
            get_waveform(standard_df, None, 0)

    def test_time_sample_count_mismatch_raises(self, standard_df):
        with pytest.raises(ValueError, match="mismatch"):
            waveform(standard_df, times=DEFAULT_TIMES[:-1])

    def test_missing_time_value_inside_recording_raises(self, standard_df):
        times = DEFAULT_TIMES.copy()
        times[20] = np.nan
        with pytest.raises(ValueError, match="time axis contains missing"):
            waveform(standard_df, times=times)

    @pytest.mark.parametrize("bad_index", [1, 60, 120])
    def test_non_increasing_time_raises(self, standard_df, bad_index):
        times = DEFAULT_TIMES.copy()
        times[bad_index] = times[bad_index - 1]
        with pytest.raises(ValueError, match="not strictly increasing"):
            waveform(standard_df, times=times)

    def test_each_row_returns_its_own_data(self, standard_df):
        _, pcm0 = waveform(standard_df, row=0)
        _, pcm2 = waveform(standard_df, row=2)
        assert not np.allclose(pcm0, pcm2)
        np.testing.assert_allclose(pcm2, synthetic_pcm(DEFAULT_TIMES, seed=2))


# ─────────────────────────────────────────────────────────────────────
# filter_channel_window
# ─────────────────────────────────────────────────────────────────────

class TestFilterChannelWindow:
    T = np.array([0.0, 10.0, 19.5, 20.0, 30.0, 39.5, 40.0, 50.0, 60.0])
    PCM = np.arange(9, dtype=float)

    def filt(self, channel):
        return filter_channel_window(self.T, self.PCM, channel)

    def test_all_channels_returns_input_unchanged(self):
        t, pcm = self.filt("All Channels")
        np.testing.assert_array_equal(t, self.T)
        np.testing.assert_array_equal(pcm, self.PCM)

    def test_biological_is_half_open_0_to_20(self):
        t, _ = self.filt("Biological Response")
        np.testing.assert_array_equal(t, [0.0, 10.0, 19.5])

    def test_acceleration_is_half_open_20_to_40(self):
        t, _ = self.filt("Acceleration")
        np.testing.assert_array_equal(t, [20.0, 30.0, 39.5])

    def test_microphone_includes_both_ends(self):
        t, _ = self.filt("Microphone")
        np.testing.assert_array_equal(t, [40.0, 50.0, 60.0])

    def test_boundary_samples_belong_to_exactly_one_channel(self):
        parts = [self.filt(ch)[0] for ch in ("Biological Response", "Acceleration", "Microphone")]
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), self.T)

    def test_time_and_pcm_stay_paired(self):
        _, pcm = self.filt("Acceleration")
        np.testing.assert_array_equal(pcm, [3.0, 4.0, 5.0])

    def test_empty_window_raises(self):
        with pytest.raises(ValueError, match="No samples found in the 40–60 ms window"):
            filter_channel_window(np.array([0.0, 5.0]), np.array([1.0, 2.0]), "Microphone")

    def test_unknown_channel_raises(self):
        with pytest.raises(KeyError):
            self.filt("Nonexistent")


# ─────────────────────────────────────────────────────────────────────
# row_label
# ─────────────────────────────────────────────────────────────────────

class TestRowLabel:
    def test_joins_metadata(self, standard_df):
        parts = row_label(standard_df, 0).split("  ·  ")
        assert parts[0] == "2026-01-01"
        assert "a" in parts

    def test_skips_blank_and_nan_metadata(self):
        df = build_df([recording(desc="x")])
        df[df.columns[4]] = df[df.columns[4]].astype(object)
        df[df.columns[6]] = df[df.columns[6]].astype(object)
        df.loc[0, df.columns[4]] = np.nan
        df.loc[0, df.columns[6]] = "   "
        parts = row_label(df, 0).split("  ·  ")
        assert "nan" not in parts
        assert "   " not in parts

    def test_falls_back_to_row_number(self):
        df = build_df([recording(), recording()])
        df.iloc[1, 0:9] = np.nan
        assert row_label(df, 1) == "Row 2"

    def test_no_file_loaded(self):
        assert row_label(None, 4) == "Row 5"


# ─────────────────────────────────────────────────────────────────────
# row_measurements
# ─────────────────────────────────────────────────────────────────────

class TestRowMeasurements:
    def measure(self, df, row=0):
        return row_measurements(df, DEFAULT_TIMES, row)

    def test_ptp_read_from_correct_columns(self, standard_df):
        # Column L (index 11) → Vestibular PtP, column O (index 14) → Cochlear PtP.
        vest_ptp, _, coch_ptp, _ = self.measure(standard_df, 0)
        assert vest_ptp == 30.0
        assert coch_ptp == 120.5

    @pytest.mark.parametrize("row", range(len(STANDARD_RECORDS)))
    def test_cochlear_snr_known_answer(self, standard_df, row):
        _, _, _, coch_snr = self.measure(standard_df, row)
        assert coch_snr == pytest.approx(snr_db(STANDARD_RECORDS[row]["coch_ptp"]))

    @pytest.mark.parametrize("row", [0, 1, 2])
    def test_vestibular_snr_known_answer(self, standard_df, row):
        _, vest_snr, _, _ = self.measure(standard_df, row)
        assert vest_snr == pytest.approx(snr_db(STANDARD_RECORDS[row]["vest_ptp"]))

    def test_snr_values_not_swapped(self, standard_df):
        _, vest_snr, _, coch_snr = self.measure(standard_df, 0)
        assert vest_snr == pytest.approx(snr_db(30.0))
        assert coch_snr == pytest.approx(snr_db(120.5))

    def test_missing_ptp_gives_nan_ptp_and_no_snr(self, standard_df):
        vest_ptp, vest_snr, coch_ptp, coch_snr = self.measure(standard_df, 3)
        assert pd.isna(vest_ptp)
        assert vest_snr is None
        # The other channel is unaffected.
        assert coch_ptp == 95.0
        assert coch_snr == pytest.approx(snr_db(95.0))

    def test_flat_baseline_gives_no_snr_but_keeps_ptp(self):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[DEFAULT_TIMES <= 1.0] = 0.0          # noise PtP = 0
        vest_ptp, vest_snr, coch_ptp, coch_snr = self.measure(build_df([recording(pcm=pcm)]))
        assert coch_ptp == 200.0
        assert coch_snr is None
        assert vest_snr is None

    def test_invalid_waveform_gives_no_snr(self):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[40] = np.nan
        _, _, coch_ptp, coch_snr = self.measure(build_df([recording(pcm=pcm)]))
        assert coch_ptp == 200.0
        assert coch_snr is None

    def test_no_time_axis_gives_no_snr(self, standard_df):
        _, vest_snr, coch_ptp, coch_snr = row_measurements(standard_df, None, 0)
        assert coch_ptp == 120.5
        assert vest_snr is None and coch_snr is None

    def test_noise_uses_only_first_millisecond(self):
        # A huge response after 1 ms must not change the noise estimate.
        pcm = synthetic_pcm(DEFAULT_TIMES, amplitude=10_000.0)
        _, _, _, coch_snr = self.measure(build_df([recording(coch_ptp=200.0, pcm=pcm)]))
        assert coch_snr == pytest.approx(snr_db(200.0))
