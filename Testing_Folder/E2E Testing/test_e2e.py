"""
End-to-end smoke tests: drive MainWindow the way a user would, with real mouse
clicks (pytest-qt's qtbot) on its toolbar, buttons and channel drop-down.

Run with:
    pytest test_e2e.py -v

Only the pop-ups are faked: the Open/Save file dialogs, the I/O graph settings
dialog's exec() (the real dialog and its default settings are still used), and
the "Export Complete" message box.

Loading a real file takes ~10 s, so one window is opened once and shared;
each test starts by resetting it to the stacked view with nothing selected.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QDialog, QPushButton, QToolBar

import input_output
import viewer

DATASET = (
    Path(__file__).resolve().parent.parent.parent
    / "Electrophysiology Datasets" / "Waveforms" / "Wendy4.xlsx"
)


# ─────────────────────────────────────────────────────────────────────
# Helpers: find things on screen by the text the user sees
# ─────────────────────────────────────────────────────────────────────

def button(window, text):
    matches = [b for b in window.findChildren(QPushButton) if b.text() == text]
    assert len(matches) == 1, f"expected one button labelled {text!r}, found {len(matches)}"
    return matches[0]


def click(qtbot, widget):
    """A real left-click. Like a user, it does nothing on a hidden or disabled widget."""
    qtbot.mouseClick(widget, Qt.MouseButton.LeftButton)


def is_showing(widget):
    return widget.isVisible() and widget.isEnabled()


def tick_row(window, row):
    # Clicking the exact checkbox pixel inside a table cell is fragile, so the
    # checkbox is ticked directly; this fires the same itemChanged signal.
    window._table.item(row, 0).setCheckState(Qt.CheckState.Checked)


def shown_plots(window):
    return window._wave_panel._plots


# ─────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def opened_window(qapp):
    # Module-scoped (shared), so qtbot can't be used here; plain Qt calls instead.
    window = viewer.MainWindow()
    window.show()
    toolbar = window.findChild(QToolBar)
    open_action = next(a for a in toolbar.actions() if "Open Excel" in a.text())
    with patch.object(viewer.QFileDialog, "getOpenFileName", return_value=(str(DATASET), "")):
        open_action.trigger()
    yield window
    window.close()


@pytest.fixture
def window(opened_window, qtbot):
    # Return to the stacked view. Called directly because the Back button is
    # currently broken (see test_back_returns_to_stacked_view).
    opened_window._show_stacked()
    click(qtbot, button(opened_window, "Select None"))
    opened_window._channel_combo.setCurrentText("All Channels")
    return opened_window


# ─────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────

class TestUserJourneys:
    def test_open_file_fills_table(self, window):
        assert window._table.rowCount() == 111
        assert "Loaded 111 rows" in window.statusBar().currentMessage()
        assert shown_plots(window) == []

    def test_tick_rows_filter_channel_and_merge(self, window, qtbot):
        tick_row(window, 0)
        tick_row(window, 1)
        assert len(shown_plots(window)) == 2
        assert window.statusBar().currentMessage() == "2 row(s) selected"

        window._channel_combo.setCurrentText("Microphone")
        assert window._wave_label.text() == "Waveforms — Microphone (40–60 ms)"
        assert len(shown_plots(window)) == 2

        click(qtbot, button(window, "⬡ Merge"))
        assert window._wave_label.text() == "Waveforms — Merged (2 overlaid)"
        assert len(shown_plots(window)) == 1

    @pytest.mark.xfail(reason="Bug: the Back button is hidden before being added to the toolbar, "
                              "so setVisible(True) never shows it (Qt 6.12)")
    def test_back_returns_to_stacked_view(self, window, qtbot):
        tick_row(window, 0)
        tick_row(window, 1)
        click(qtbot, button(window, "⬡ Merge"))

        back = button(window, "← Back")
        assert is_showing(back)
        click(qtbot, back)
        assert len(shown_plots(window)) == 2
        assert is_showing(button(window, "⬡ Merge"))

    def test_io_graph_and_export_png(self, window, qtbot, tmp_path):
        click(qtbot, button(window, "Select All"))

        with patch.object(input_output.IOCurveDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            click(qtbot, button(window, "⬡ Input/Output Graph"))

        assert window._wave_label.text().startswith("I/O Graph")
        assert window.statusBar().currentMessage().startswith("I/O curve generated from")
        assert is_showing(button(window, "⇩ Export"))

        save_as = tmp_path / "my_graph"  # no extension: the app should add .png
        with patch.object(viewer.QFileDialog, "getSaveFileName",
                          return_value=(str(save_as), "PNG Image (*.png)")), \
             patch.object(viewer.QMessageBox, "information") as info, \
             patch.object(viewer.QMessageBox, "critical") as error:
            click(qtbot, button(window, "⇩ Export"))

        error.assert_not_called()
        assert info.call_args.args[1] == "Export Complete"
        assert (tmp_path / "my_graph.png").read_bytes().startswith(b"\x89PNG")
