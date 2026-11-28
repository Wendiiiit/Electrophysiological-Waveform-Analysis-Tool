"""
Integration tests for MainWindow in viewer.py: what the data table and
channel drop-down show for loaded recordings.

The maths behind each cell (waveform extraction, channel windows, PtP/SNR)
is unit-tested in Unit Testing/test_recordings.py. These tests check that
MainWindow wires it into the widgets correctly.

Needs pytest-qt. Data is injected the way _open_file would set it, so no
file dialog opens; loading real workbooks is covered by test_integration.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import Qt

import input_output as io_mod
import viewer
from synthetic_recordings import (
    DEFAULT_TIMES,
    META_HEADERS,
    STANDARD_RECORDS,
    build_df,
    recording,
    snr_db,
    synthetic_pcm,
)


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


@pytest.fixture
def messages(monkeypatch):
    recorder = MessageRecorder()
    monkeypatch.setattr(viewer, "QMessageBox", recorder)
    monkeypatch.setattr(io_mod, "QMessageBox", recorder)
    return recorder


@pytest.fixture
def window(qtbot, messages):
    win = viewer.MainWindow()
    qtbot.addWidget(win)
    return win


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


def cell(win, row: int, header: str) -> str:
    for col in range(win._table.columnCount()):
        if win._table.horizontalHeaderItem(col).text() == header:
            return win._table.item(row, col).text()
    raise KeyError(header)


def headers(win) -> list[str]:
    return [win._table.horizontalHeaderItem(c).text() for c in range(win._table.columnCount())]


# ─────────────────────────────────────────────────────────────────────
# Channel drop-down
# ─────────────────────────────────────────────────────────────────────

class TestChannelCombo:
    def test_lists_all_windows(self, window):
        combo = window._channel_combo
        items = [combo.itemText(i) for i in range(combo.count())]
        assert items == list(viewer.CHANNEL_WINDOWS)

    def test_filter_uses_selected_channel(self, window):
        t = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        window._channel_combo.setCurrentText("Acceleration")
        filtered_t, _ = window._filter_channel_window(t, np.arange(6, dtype=float))
        np.testing.assert_array_equal(filtered_t, [20.0, 30.0])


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

    def test_measurements_shown_in_matching_columns(self, loaded_window):
        assert cell(loaded_window, 0, "Vestibular PtP") == "30.000"
        assert cell(loaded_window, 0, "Cochlear PtP") == "120.500"
        assert float(cell(loaded_window, 0, "Vestibular SNR")) == pytest.approx(snr_db(30.0), abs=5e-4)
        assert float(cell(loaded_window, 0, "Cochlear SNR")) == pytest.approx(snr_db(120.5), abs=5e-4)

    def test_missing_values_shown_as_na(self, loaded_window):
        assert cell(loaded_window, 3, "Vestibular PtP") == "N/A"
        assert cell(loaded_window, 3, "Vestibular SNR") == "N/A"
        # The other channel is unaffected.
        assert cell(loaded_window, 3, "Cochlear PtP") == "95.000"

    def test_invalid_waveform_shows_na_snr(self, window):
        pcm = synthetic_pcm(DEFAULT_TIMES)
        pcm[40] = np.nan
        load_into(window, [recording(pcm=pcm)])
        assert cell(window, 0, "Cochlear PtP") == "200.000"
        assert cell(window, 0, "Cochlear SNR") == "N/A"

    def test_repopulating_preserves_check_states(self, loaded_window):
        loaded_window._check_states[2] = True
        loaded_window._populate_table()
        assert loaded_window._table.item(2, 0).checkState() == Qt.CheckState.Checked
