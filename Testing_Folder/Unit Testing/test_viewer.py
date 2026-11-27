"""
Unit tests for the data-handling logic in viewer.py.

Covers: format_optional_value, merge_pcm, MainWindow._get_waveform,
MainWindow._filter_channel_window, MainWindow._row_label,
and MainWindow._populate_table (PtP / SNR columns).

File loading (_open_file) and GUI wiring are integration concerns and are
deliberately out of scope for this unit-test suite.

Run with:
    pytest "Unit Testing/test_viewer.py" -v -rx

This file is self-contained: the synthetic recordings and fixtures are
defined below, so it does not import anything from conftest.py and does not
need pytest-qt. Tests run headless (Qt offscreen platform).

Oracles: hand-built recordings whose noise PtP (2.0) and signal PtP are
known, so expected table values and SNRs are computed independently.
Known defects are written against intended behaviour and marked
xfail(strict=True).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

import input_output as io_mod
import viewer
from viewer import format_optional_value, merge_pcm


# ─────────────────────────────────────────────────────────────────────
# Synthetic data and fixtures
#
# Data mirrors the lab's Excel layout as read by viewer.py:
#   Columns A–I  (0–8)   metadata  (index 1 is dropped from the table)
#   Columns J–L  (9–11)  Vestibular Min / Max / PtP
#   Columns M–O  (12–14) Cochlear   Min / Max / PtP
#   Columns P+   (15+)   PCM samples; the first header row holds time (ms)
# Every recording has a known noise PtP of 2.0 in the 0–1 ms window.
# ─────────────────────────────────────────────────────────────────────

META_HEADERS = [
    "Date", "Time", "Stim. dur (ms)", "Hz (1=mono; 2=bi)", "r/f",
    "dB atten.", "ISI", "cont. dB noise", "Desc",
]
VEST_HEADERS = ["Vestibular / Min", "Vestibular / Max", "Vestibular / PtP"]
COCH_HEADERS = ["Cochlear / Min", "Cochlear / Max", "Cochlear / PtP"]

# 0, 0.5, …, 60.0 ms → 121 samples, covering all three channel windows.
DEFAULT_TIMES = np.round(np.arange(0.0, 60.0 + 1e-9, 0.5), 6)

NOISE_PTP = 2.0


def synthetic_pcm(times: np.ndarray, amplitude: float = 50.0, seed: int = 0) -> np.ndarray:
    """Noise of exactly ±1 in 0–1 ms, a deterministic response afterwards."""
    pcm = amplitude * np.sin(2 * np.pi * times / 7.0) + seed
    window = (times >= 0.0) & (times <= 1.0)
    pcm[window] = np.where(np.arange(window.sum()) % 2 == 0, -1.0, 1.0)
    return pcm


def recording(
    db: float = 60.0,
    vest_ptp: float | None = 20.0,
    coch_ptp: float | None = 200.0,
    desc: str = "rec",
    pcm: np.ndarray | list | None = None,
    time_label: str = "10:00",
) -> dict:
    return dict(
        db=db, vest_ptp=vest_ptp, coch_ptp=coch_ptp,
        desc=desc, pcm=pcm, time_label=time_label,
    )


def build_df(records: list[dict], times: np.ndarray = DEFAULT_TIMES) -> pd.DataFrame:
    """Build a DataFrame with the same flattened column names viewer.py produces."""
    pcm_headers = [f"{t:g}" for t in times]
    columns = META_HEADERS + VEST_HEADERS + COCH_HEADERS + pcm_headers

    rows = []
    for i, rec in enumerate(records):
        pcm = rec["pcm"] if rec["pcm"] is not None else synthetic_pcm(times, seed=i)
        pcm = list(pcm) + [np.nan] * (len(times) - len(pcm))
        nan = np.nan
        vest = nan if rec["vest_ptp"] is None else rec["vest_ptp"]
        coch = nan if rec["coch_ptp"] is None else rec["coch_ptp"]
        rows.append(
            ["2026-01-01", rec["time_label"], 1, 1, "r", rec["db"], 50, 0, rec["desc"]]
            + [-vest / 2 if vest == vest else nan, vest / 2 if vest == vest else nan, vest]
            + [-coch / 2 if coch == coch else nan, coch / 2 if coch == coch else nan, coch]
            + pcm
        )
    return pd.DataFrame(rows, columns=columns)


STANDARD_RECORDS = [
    recording(db=80, vest_ptp=30.0, coch_ptp=120.5, desc="a"),
    recording(db=60, vest_ptp=20.0, coch_ptp=80.0, desc="b"),
    recording(db=100, vest_ptp=45.0, coch_ptp=200.0, desc="c"),
    recording(db=70, vest_ptp=None, coch_ptp=95.0, desc="d"),
]


class MessageRecorder:
    """Stand-in for QMessageBox: records calls instead of opening dialogs."""

    def __init__(self):
        self.calls: list[tuple[str, str, str]] = []

    def information(self, parent, title, text, *a, **k):
        self.calls.append(("information", title, text))

    def warning(self, parent, title, text, *a, **k):
        self.calls.append(("warning", title, text))

    def critical(self, parent, title, text, *a, **k):
        self.calls.append(("critical", title, text))


@pytest.fixture(scope="session")
def qapp():
    """Qt application (defined here so pytest-qt is not required)."""
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def messages(monkeypatch):
    recorder = MessageRecorder()
    monkeypatch.setattr(viewer, "QMessageBox", recorder)
    monkeypatch.setattr(io_mod, "QMessageBox", recorder)
    return recorder


@pytest.fixture
def window(qapp, messages):
    win = viewer.MainWindow()
    yield win
    win.close()
    win.deleteLater()


def load_into(win: viewer.MainWindow, records: list[dict], times: np.ndarray = DEFAULT_TIMES):
    """Bypass the file dialog: inject data exactly as _open_file would."""
    win._df = build_df(records, times)
    win._time_ms_full = np.asarray(times, dtype=float)
    win._check_states = {i: False for i in range(len(records))}
    win._populate_table()
    return win


@pytest.fixture
def loaded_window(window):
    return load_into(window, STANDARD_RECORDS)


# ─────────────────────────────────────────────────────────────────────
# Test helpers
# ─────────────────────────────────────────────────────────────────────

def snr_db(signal_ptp: float, noise_ptp: float = NOISE_PTP) -> float:
    """Independent oracle for the SNR currently implemented (10·log10)."""
    return 10.0 * math.log10(signal_ptp / noise_ptp)


def cell(win, row: int, header: str) -> str:
    for col in range(win._table.columnCount()):
        if win._table.horizontalHeaderItem(col).text() == header:
            return win._table.item(row, col).text()
    raise KeyError(header)


def headers(win) -> list[str]:
    return [win._table.horizontalHeaderItem(c).text() for c in range(win._table.columnCount())]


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
# _get_waveform
# ─────────────────────────────────────────────────────────────────────

class TestGetWaveform:
    def test_full_recording_is_aligned(self, loaded_window):
        t, pcm = loaded_window._get_waveform(0)
        assert len(t) == len(pcm) == len(DEFAULT_TIMES)
        np.testing.assert_array_equal(t, DEFAULT_TIMES)
        np.testing.assert_allclose(pcm, synthetic_pcm(DEFAULT_TIMES, seed=0))

    def test_trailing_blanks_mark_end_of_shorter_recording(self, window):
        short = synthetic_pcm(DEFAULT_TIMES)[:50]
        load_into(window, [recording(pcm=short)])
        t, pcm = window._get_waveform(0)
        assert len(t) == len(pcm) == 50
        # Same-source slicing: time and amplitude come from the same columns.
        np.testing.assert_array_equal(t, DEFAULT_TIMES[:50])
        np.testing.assert_allclose(pcm, short)

    def test_internal_gap_raises(self, window):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[30] = np.nan
        load_into(window, [recording(pcm=pcm)])
        with pytest.raises(ValueError, match="missing PCM samples"):
            window._get_waveform(0)

    def test_leading_gap_raises(self, window):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[0] = np.nan
        load_into(window, [recording(pcm=pcm)])
        with pytest.raises(ValueError, match="missing PCM samples"):
            window._get_waveform(0)

    def test_non_numeric_cell_is_treated_as_gap(self, window):
        load_into(window, [recording()])
        col = window._df.columns[viewer.PCM_COL_START + 10]
        window._df[col] = window._df[col].astype(object)
        window._df.loc[0, col] = "bad"
        with pytest.raises(ValueError, match="missing PCM samples"):
            window._get_waveform(0)

    def test_all_blank_recording_raises(self, window):
        load_into(window, [recording(pcm=[np.nan] * len(DEFAULT_TIMES))])
        with pytest.raises(ValueError, match="no PCM samples"):
            window._get_waveform(0)

    def test_no_file_loaded_raises(self, window):
        with pytest.raises(ValueError, match="No Excel file"):
            window._get_waveform(0)

    def test_no_time_axis_raises(self, loaded_window):
        loaded_window._time_ms_full = None
        with pytest.raises(ValueError, match="No time-axis"):
            loaded_window._get_waveform(0)

    def test_time_sample_count_mismatch_raises(self, loaded_window):
        loaded_window._time_ms_full = DEFAULT_TIMES[:-1]
        with pytest.raises(ValueError, match="mismatch"):
            loaded_window._get_waveform(0)

    def test_missing_time_value_inside_recording_raises(self, loaded_window):
        times = DEFAULT_TIMES.copy()
        times[20] = np.nan
        loaded_window._time_ms_full = times
        with pytest.raises(ValueError, match="time axis contains missing"):
            loaded_window._get_waveform(0)

    @pytest.mark.parametrize("bad_index", [1, 60, 120])
    def test_non_increasing_time_raises(self, loaded_window, bad_index):
        times = DEFAULT_TIMES.copy()
        times[bad_index] = times[bad_index - 1]
        loaded_window._time_ms_full = times
        with pytest.raises(ValueError, match="not strictly increasing"):
            loaded_window._get_waveform(0)

    def test_each_row_returns_its_own_data(self, loaded_window):
        _, pcm0 = loaded_window._get_waveform(0)
        _, pcm2 = loaded_window._get_waveform(2)
        assert not np.allclose(pcm0, pcm2)
        np.testing.assert_allclose(pcm2, synthetic_pcm(DEFAULT_TIMES, seed=2))


# ─────────────────────────────────────────────────────────────────────
# _filter_channel_window
# ─────────────────────────────────────────────────────────────────────

class TestFilterChannelWindow:
    T = np.array([0.0, 10.0, 19.5, 20.0, 30.0, 39.5, 40.0, 50.0, 60.0])
    PCM = np.arange(9, dtype=float)

    def filt(self, window, channel):
        window._channel_combo.setCurrentText(channel)
        return window._filter_channel_window(self.T, self.PCM)

    def test_combo_lists_all_windows(self, window):
        items = [window._channel_combo.itemText(i) for i in range(window._channel_combo.count())]
        assert items == list(viewer.CHANNEL_WINDOWS)

    def test_all_channels_returns_input_unchanged(self, window):
        t, pcm = self.filt(window, "All Channels")
        np.testing.assert_array_equal(t, self.T)
        np.testing.assert_array_equal(pcm, self.PCM)

    def test_biological_is_half_open_0_to_20(self, window):
        t, _ = self.filt(window, "Biological Response")
        np.testing.assert_array_equal(t, [0.0, 10.0, 19.5])

    def test_acceleration_is_half_open_20_to_40(self, window):
        t, _ = self.filt(window, "Acceleration")
        np.testing.assert_array_equal(t, [20.0, 30.0, 39.5])

    def test_microphone_includes_both_ends(self, window):
        t, _ = self.filt(window, "Microphone")
        np.testing.assert_array_equal(t, [40.0, 50.0, 60.0])

    def test_boundary_samples_belong_to_exactly_one_channel(self, window):
        counts = []
        for ch in ("Biological Response", "Acceleration", "Microphone"):
            t, _ = self.filt(window, ch)
            counts.append(t)
        combined = np.sort(np.concatenate(counts))
        np.testing.assert_array_equal(combined, self.T)

    def test_time_and_pcm_stay_paired(self, window):
        t, pcm = self.filt(window, "Acceleration")
        np.testing.assert_array_equal(pcm, [3.0, 4.0, 5.0])

    def test_empty_window_raises(self, window):
        window._channel_combo.setCurrentText("Microphone")
        with pytest.raises(ValueError, match="No samples found in the 40–60 ms window"):
            window._filter_channel_window(np.array([0.0, 5.0]), np.array([1.0, 2.0]))


# ─────────────────────────────────────────────────────────────────────
# _row_label
# ─────────────────────────────────────────────────────────────────────

class TestRowLabel:
    def test_joins_metadata(self, loaded_window):
        label = loaded_window._row_label(0)
        assert label.split("  ·  ")[0] == "2026-01-01"
        assert "a" in label.split("  ·  ")

    def test_skips_blank_and_nan_metadata(self, window):
        load_into(window, [recording(desc="x")])
        df = window._df
        df[df.columns[4]] = df[df.columns[4]].astype(object)
        df[df.columns[6]] = df[df.columns[6]].astype(object)
        df.loc[0, df.columns[4]] = np.nan
        df.loc[0, df.columns[6]] = "   "
        parts = window._row_label(0).split("  ·  ")
        assert "nan" not in parts
        assert "   " not in parts

    def test_falls_back_to_row_number(self, window):
        load_into(window, [recording(), recording()])
        window._df.iloc[1, 0:9] = np.nan
        assert window._row_label(1) == "Row 2"

    def test_no_file_loaded(self, window):
        assert window._row_label(4) == "Row 5"


# ─────────────────────────────────────────────────────────────────────
# _populate_table
# ─────────────────────────────────────────────────────────────────────

class TestPopulateTable:
    def test_header_layout(self, loaded_window):
        expected_meta = [h for i, h in enumerate(META_HEADERS) if i != 1]
        assert headers(loaded_window) == (
            ["✓"] + expected_meta
            + ["Vestibular PtP", "Vestibular SNR", "Cochlear PtP", "Cochlear SNR"]
        )

    def test_one_row_per_recording(self, loaded_window):
        assert loaded_window._table.rowCount() == len(STANDARD_RECORDS)

    def test_checkboxes_start_unchecked_and_are_checkable(self, loaded_window):
        for r in range(loaded_window._table.rowCount()):
            item = loaded_window._table.item(r, 0)
            assert item.checkState() == Qt.CheckState.Unchecked
            assert item.flags() & Qt.ItemFlag.ItemIsUserCheckable

    def test_cells_are_read_only(self, loaded_window):
        for c in range(1, loaded_window._table.columnCount()):
            assert not (loaded_window._table.item(0, c).flags() & Qt.ItemFlag.ItemIsEditable)

    def test_metadata_values_shown(self, loaded_window):
        assert cell(loaded_window, 1, "dB atten.") == "60"
        assert cell(loaded_window, 3, "Desc") == "d"

    def test_ptp_read_from_correct_columns(self, loaded_window):
        # Column L (index 11) → Vestibular PtP, column O (index 14) → Cochlear PtP.
        assert cell(loaded_window, 0, "Vestibular PtP") == "30.000"
        assert cell(loaded_window, 0, "Cochlear PtP") == "120.500"
        assert cell(loaded_window, 2, "Cochlear PtP") == "200.000"

    @pytest.mark.parametrize("row", range(len(STANDARD_RECORDS)))
    def test_cochlear_snr_known_answer(self, loaded_window, row):
        expected = snr_db(STANDARD_RECORDS[row]["coch_ptp"])
        assert float(cell(loaded_window, row, "Cochlear SNR")) == pytest.approx(expected, abs=5e-4)

    @pytest.mark.parametrize("row", [0, 1, 2])
    def test_vestibular_snr_known_answer(self, loaded_window, row):
        expected = snr_db(STANDARD_RECORDS[row]["vest_ptp"])
        assert float(cell(loaded_window, row, "Vestibular SNR")) == pytest.approx(expected, abs=5e-4)

    def test_snr_columns_not_swapped(self, loaded_window):
        vest = float(cell(loaded_window, 0, "Vestibular SNR"))
        coch = float(cell(loaded_window, 0, "Cochlear SNR"))
        assert vest == pytest.approx(snr_db(30.0), abs=5e-4)
        assert coch == pytest.approx(snr_db(120.5), abs=5e-4)

    def test_missing_ptp_shows_na_for_ptp_and_snr(self, loaded_window):
        assert cell(loaded_window, 3, "Vestibular PtP") == "N/A"
        assert cell(loaded_window, 3, "Vestibular SNR") == "N/A"
        # The other channel is unaffected.
        assert cell(loaded_window, 3, "Cochlear PtP") == "95.000"

    def test_flat_baseline_gives_na_snr_but_keeps_ptp(self, window):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[DEFAULT_TIMES <= 1.0] = 0.0          # noise PtP = 0
        load_into(window, [recording(pcm=pcm)])
        assert cell(window, 0, "Cochlear PtP") == "200.000"
        assert cell(window, 0, "Cochlear SNR") == "N/A"
        assert cell(window, 0, "Vestibular SNR") == "N/A"

    def test_invalid_waveform_gives_na_snr(self, window):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[40] = np.nan
        load_into(window, [recording(pcm=pcm)])
        assert cell(window, 0, "Cochlear SNR") == "N/A"

    def test_noise_uses_only_first_millisecond(self, window):
        # A huge response after 1 ms must not change the noise estimate.
        pcm = synthetic_pcm(DEFAULT_TIMES, amplitude=10_000.0)
        load_into(window, [recording(coch_ptp=200.0, pcm=pcm)])
        assert float(cell(window, 0, "Cochlear SNR")) == pytest.approx(snr_db(200.0), abs=5e-4)

    def test_repopulating_preserves_check_states(self, loaded_window):
        loaded_window._check_states[2] = True
        loaded_window._populate_table()
        assert loaded_window._table.item(2, 0).checkState() == Qt.CheckState.Checked
