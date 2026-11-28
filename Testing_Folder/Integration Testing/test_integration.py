"""
Integration tests: load a real Excel dataset through MainWindow._open_file
and check the whole path (file -> table -> waveforms -> SNR) works.

Run with:
    pytest test_integration.py -v

Loading a real file takes ~20 s, so it is loaded once and shared by all tests.

TestMatchesLabSpreadsheet compares the app's numbers with Wendy2_SNR.xlsx, where
the lab calculated noise PtP (0-1 ms) and SNR = 10*log10(Cochlea PK-PK / noise)
in Excel for the same 155 recordings.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpyxl
import pytest

import viewer

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "Electrophysiology Datasets"
DATASET = DATA_DIR / "Waveforms" / "Wendy2.xlsx"
LAB_SNR_SHEET = DATA_DIR / "SNR" / "Wendy2_SNR.xlsx"



def open_file(window, path):
    """Call _open_file as if the user picked `path` in the Open dialog."""
    with patch.object(viewer.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
        window._open_file()


@pytest.fixture(scope="module")
def loaded_window(qapp):
    window = viewer.MainWindow()
    open_file(window, DATASET)
    yield window
    window.close()


def column_values(table, header):
    headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    col = headers.index(header)
    return [table.item(r, col).text() for r in range(table.rowCount())]


class TestLoadRealDataset:
    def test_rows_and_columns_loaded(self, loaded_window):
        assert len(loaded_window._df) == 155
        assert len(loaded_window._time_ms_full) == len(loaded_window._df.columns) - viewer.PCM_COL_START
        assert "Loaded 155 rows" in loaded_window.statusBar().currentMessage()

    def test_table_has_one_row_per_recording(self, loaded_window):
        assert loaded_window._table.rowCount() == len(loaded_window._df)

    def test_every_row_gives_a_valid_waveform(self, loaded_window):
        for row in range(len(loaded_window._df)):
            time_ms, pcm = loaded_window._get_waveform(row)
            assert len(time_ms) == len(pcm) > 0
            assert time_ms[0] == pytest.approx(0.0)

    @pytest.mark.parametrize("header", ["Vestibular SNR", "Cochlear SNR"])
    def test_snr_calculated_for_every_row(self, loaded_window, header):
        values = column_values(loaded_window._table, header)
        assert "N/A" not in values
        assert all(np.isfinite(float(v)) for v in values)


class TestLoadBadFile:
    def test_unreadable_file_shows_load_error(self, qtbot, tmp_path):
        bad_file = tmp_path / "not_really.xlsx"
        bad_file.write_text("this is not an Excel file")

        window = viewer.MainWindow()
        qtbot.addWidget(window)
        with patch.object(viewer.QMessageBox, "critical") as critical:
            open_file(window, bad_file)

        critical.assert_called_once()
        title, message = critical.call_args.args[1:3]
        assert title == "Load Error"
        assert "Could not read file" in message
        assert window._df is None


@pytest.fixture(scope="module")
def lab_rows():
    """(date, noise PtP, SNR) for each recording, as saved by Excel in the lab's sheet.

    Columns: A = Date/Time, L = Pk-pk (Noise), N = SNR. Data starts on row 3.
    """
    sheet = openpyxl.load_workbook(LAB_SNR_SHEET, data_only=True, read_only=True).active
    return [(row[0], row[11], row[13]) for row in sheet.iter_rows(min_row=3, max_col=14, values_only=True)]


class TestMatchesLabSpreadsheet:
    def test_same_recordings_in_same_order(self, loaded_window, lab_rows):
        app_dates = [str(d) for d in loaded_window._df.iloc[:, 0]]
        assert app_dates == [str(date) for date, _, _ in lab_rows]

    def test_noise_ptp_matches(self, loaded_window, lab_rows):
        for row, (_, lab_noise, _) in enumerate(lab_rows):
            time_ms, pcm = loaded_window._get_waveform(row)
            assert viewer.calculate_noise_ptp(time_ms, pcm) == pytest.approx(lab_noise), f"row {row}"

    def test_cochlear_snr_matches(self, loaded_window, lab_rows):
        app_snr = column_values(loaded_window._table, "Cochlear SNR")
        for row, (_, _, lab_snr) in enumerate(lab_rows):
            # The table shows 3 decimals, so allow for rounding.
            assert float(app_snr[row]) == pytest.approx(lab_snr, abs=0.0005), f"row {row}"
