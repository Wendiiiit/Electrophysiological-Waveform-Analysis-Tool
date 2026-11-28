"""
Integration tests for input_output.py: the I/O Graph's Qt side.

Covers reading cell text out of a QTableWidget, the settings dialog, plot
building, export, and the whole build_io_curve_from_table workflow. The pure
logic underneath (parsing, pairing, validation) is unit-tested in
Unit Testing/test_io_curve.py.

Needs pytest-qt. Every widget a test creates is handed to qtbot.addWidget so
Qt closes and deletes it at teardown. Left to Python's garbage collector,
pyqtgraph plots can be destroyed while Qt is still delivering events to
them, which aborts the whole test run ("pure virtual method called").
"""

from __future__ import annotations

import os
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog, QTableWidget, QTableWidgetItem, QWidget

import input_output as io_mod
from input_output import (
    BOTH_HEADER,
    COCHLEAR_HEADER,
    DB_HEADER,
    VESTIBULAR_HEADER,
    IOCurveDialog,
    IOCurveSettings,
    _build_plot,
    _cell_texts,
    _find_table_column,
    build_io_curve_from_table,
    export_io_graph,
)


# ─────────────────────────────────────────────────────────────────────
# Fixtures and helpers
# ─────────────────────────────────────────────────────────────────────

PANEL = "#ffffff"
BORDER = "#888888"
TEXT = "#000000"
COCH_COLOR = "#1f77b4"
VEST_COLOR = "#d62728"

STANDARD_HEADERS = ["File", DB_HEADER, COCHLEAR_HEADER, VESTIBULAR_HEADER]


@pytest.fixture
def parent(qtbot):
    widget = QWidget()
    qtbot.addWidget(widget)
    return widget


@pytest.fixture
def make_table(qtbot):
    """make_table(headers, rows) -> QTableWidget. A None cell is left empty (no item)."""

    def build(headers: list[str], rows: list[list[str | None]]) -> QTableWidget:
        table = QTableWidget(len(rows), len(headers))
        qtbot.addWidget(table)
        table.setHorizontalHeaderLabels(headers)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                if value is not None:
                    table.setItem(r, c, QTableWidgetItem(value))
        return table

    return build


@pytest.fixture
def standard_table(make_table):
    # Rows deliberately out of dB order to test sorting.
    return make_table(
        STANDARD_HEADERS,
        [
            ["a.pcm", "80", "120.5", "30.0"],
            ["b.pcm", "60", "80.0", "20.0"],
            ["c.pcm", "100", "200.0", "45.0"],
            ["d.pcm", "70", "95.0", "—"],
        ],
    )


def all_checked(n: int) -> dict[int, bool]:
    return {i: True for i in range(n)}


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


@pytest.fixture
def build_plot(qtbot):
    """_build_plot with test defaults; the plot is registered for cleanup."""

    def build(settings=None, **kwargs):
        params = dict(
            x1=np.array([60.0, 80.0]),
            y1=np.array([1.0, 2.0]),
            label1=COCHLEAR_HEADER,
            color1=COCH_COLOR,
            settings=settings or make_settings(),
            panel_color=PANEL,
            border_color=BORDER,
            text_color=TEXT,
        )
        params.update(kwargs)
        plot = _build_plot(**params)
        qtbot.addWidget(plot)
        return plot

    return build


class MessageRecorder:
    """Stand-in for QMessageBox that records calls instead of showing dialogs."""

    def __init__(self):
        self.calls: list[tuple[str, str, str]] = []

    def information(self, parent, title, text):
        self.calls.append(("information", title, text))

    def warning(self, parent, title, text):
        self.calls.append(("warning", title, text))


@pytest.fixture
def messages(monkeypatch):
    recorder = MessageRecorder()
    monkeypatch.setattr(io_mod, "QMessageBox", recorder)
    return recorder


@pytest.fixture
def fake_dialog(monkeypatch):
    """
    Replace IOCurveDialog with a non-modal fake.

    Usage: fake_dialog(settings, accepted=True). The created fake records the
    db_values it was constructed with in fake_dialog.received_db_values.
    """

    state = {}

    def configure(settings: IOCurveSettings | None = None, accepted: bool = True):
        state["settings"] = settings or make_settings()
        state["accepted"] = accepted

        class FakeDialog:
            def __init__(self, parent, db_values):
                configure.received_db_values = list(db_values)

            def exec(self):
                return (
                    QDialog.DialogCode.Accepted
                    if state["accepted"]
                    else QDialog.DialogCode.Rejected
                )

            def settings(self):
                return state["settings"]

        monkeypatch.setattr(io_mod, "IOCurveDialog", FakeDialog)
        return configure

    configure.received_db_values = None
    return configure


@pytest.fixture
def run_workflow(qtbot):
    """build_io_curve_from_table with test colours; any result plot is registered for cleanup."""

    def run(parent, table, check_states, attach_hover=None):
        result = build_io_curve_from_table(
            parent=parent,
            table=table,
            check_states=check_states,
            panel_color=PANEL,
            border_color=BORDER,
            text_color=TEXT,
            cochlear_plot_color=COCH_COLOR,
            vestibular_plot_color=VEST_COLOR,
            attach_hover=attach_hover,
        )
        if result is not None:
            qtbot.addWidget(result.plot)
        return result

    return run


def data_items(plot):
    return plot.plotItem.listDataItems()


# ─────────────────────────────────────────────────────────────────────
# _find_table_column
# ─────────────────────────────────────────────────────────────────────

class TestFindTableColumn:
    def test_finds_existing_header(self, standard_table):
        assert _find_table_column(standard_table, DB_HEADER) == 1
        assert _find_table_column(standard_table, VESTIBULAR_HEADER) == 3

    def test_missing_header_returns_none(self, standard_table):
        assert _find_table_column(standard_table, "Nonexistent") is None

    def test_match_is_exact(self, standard_table):
        assert _find_table_column(standard_table, "dB atten") is None
        assert _find_table_column(standard_table, "cochlear ptp") is None

    def test_empty_table(self, make_table):
        assert _find_table_column(make_table([], []), DB_HEADER) is None

    def test_returns_first_match_for_duplicate_headers(self, make_table):
        table = make_table([DB_HEADER, DB_HEADER], [])
        assert _find_table_column(table, DB_HEADER) == 0

    def test_column_without_header_item_is_skipped(self, qtbot):
        table = QTableWidget(0, 2)
        qtbot.addWidget(table)
        table.setHorizontalHeaderItem(1, QTableWidgetItem(DB_HEADER))
        assert _find_table_column(table, DB_HEADER) == 1


# ─────────────────────────────────────────────────────────────────────
# _cell_texts — reading the table for io_curve
# ─────────────────────────────────────────────────────────────────────

class TestCellTexts:
    def test_reads_requested_rows_in_order(self, standard_table):
        assert _cell_texts(standard_table, [2, 0], 1) == ["100", "80"]

    def test_text_is_passed_through_unparsed(self, standard_table):
        assert _cell_texts(standard_table, [3], 3) == ["—"]

    def test_empty_cell_is_none(self, make_table):
        table = make_table([DB_HEADER], [["50"], [None]])
        assert _cell_texts(table, [0, 1], 0) == ["50", None]


# ─────────────────────────────────────────────────────────────────────
# IOCurveDialog
# ─────────────────────────────────────────────────────────────────────

class TestIOCurveDialog:
    def test_defaults_from_db_values(self, parent):
        dialog = IOCurveDialog(parent, [80.0, 60.0, 100.0])
        assert dialog.db_min.value() == 60.0
        assert dialog.db_max.value() == 100.0
        assert dialog.auto_y.isChecked()
        assert not dialog.y_min.isEnabled()
        assert not dialog.y_max.isEnabled()

    def test_measurement_options(self, parent):
        dialog = IOCurveDialog(parent, [60.0])
        options = [dialog.measurement_combo.itemText(i) for i in range(dialog.measurement_combo.count())]
        assert options == [COCHLEAR_HEADER, VESTIBULAR_HEADER, BOTH_HEADER]
        assert dialog.measurement_combo.currentText() == COCHLEAR_HEADER

    def test_unchecking_auto_y_enables_manual_fields(self, parent):
        dialog = IOCurveDialog(parent, [60.0])
        dialog.auto_y.setChecked(False)
        assert dialog.y_min.isEnabled()
        assert dialog.y_max.isEnabled()
        dialog.auto_y.setChecked(True)
        assert not dialog.y_min.isEnabled()
        assert not dialog.y_max.isEnabled()

    def test_settings_auto_y(self, parent):
        dialog = IOCurveDialog(parent, [60.0, 90.0])
        s = dialog.settings()
        assert s == IOCurveSettings(
            measurement_name=COCHLEAR_HEADER,
            db_min=60.0,
            db_max=90.0,
            auto_y=True,
            y_min=None,
            y_max=None,
        )

    def test_settings_manual_y(self, parent):
        dialog = IOCurveDialog(parent, [60.0, 90.0])
        dialog.measurement_combo.setCurrentText(BOTH_HEADER)
        dialog.db_min.setValue(65.0)
        dialog.db_max.setValue(85.0)
        dialog.auto_y.setChecked(False)
        dialog.y_min.setValue(10.0)
        dialog.y_max.setValue(250.0)
        s = dialog.settings()
        assert s.measurement_name == BOTH_HEADER
        assert (s.db_min, s.db_max) == (65.0, 85.0)
        assert s.auto_y is False
        assert (s.y_min, s.y_max) == (10.0, 250.0)

    def test_db_values_rounded_to_three_decimals(self, parent):
        dialog = IOCurveDialog(parent, [60.12345, 70.0])
        assert dialog.db_min.value() == pytest.approx(60.123)

    def test_empty_db_values_raises(self, parent):
        # Documents current behaviour: the caller must guard against this.
        with pytest.raises(ValueError):
            IOCurveDialog(parent, [])


# ─────────────────────────────────────────────────────────────────────
# _build_plot
# ─────────────────────────────────────────────────────────────────────

class TestBuildPlot:
    def test_single_series(self, build_plot):
        plot = build_plot()
        items = data_items(plot)
        assert len(items) == 1
        np.testing.assert_array_equal(items[0].xData, [60, 80])
        np.testing.assert_array_equal(items[0].yData, [1, 2])
        assert items[0].name() == COCHLEAR_HEADER

    def test_single_series_has_no_legend(self, build_plot):
        assert build_plot().plotItem.legend is None

    def test_single_title_and_labels(self, build_plot):
        plot = build_plot(settings=make_settings(measurement_name=VESTIBULAR_HEADER))
        assert VESTIBULAR_HEADER in plot.plotItem.titleLabel.text
        assert plot.getAxis("bottom").labelText == "dB SPL"
        assert plot.getAxis("left").labelText == VESTIBULAR_HEADER

    def test_two_series_with_legend(self, build_plot):
        plot = build_plot(
            settings=make_settings(measurement_name=BOTH_HEADER),
            x2=np.array([60.0, 90.0]),
            y2=np.array([5.0, 6.0]),
            label2=VESTIBULAR_HEADER,
            color2=VEST_COLOR,
        )
        items = data_items(plot)
        assert [i.name() for i in items] == [COCHLEAR_HEADER, VESTIBULAR_HEADER]
        assert plot.plotItem.legend is not None
        assert "Cochlear and Vestibular" in plot.plotItem.titleLabel.text
        assert plot.getAxis("left").labelText == "PtP"

    def test_second_series_skipped_without_label_or_color(self, build_plot):
        plot = build_plot(x2=np.array([1.0, 2.0]), y2=np.array([1.0, 2.0]))
        assert len(data_items(plot)) == 1

    def test_series_colours(self, build_plot):
        plot = build_plot(
            x2=np.array([1.0, 2.0]),
            y2=np.array([1.0, 2.0]),
            label2=VESTIBULAR_HEADER,
            color2=VEST_COLOR,
        )
        first, second = data_items(plot)
        assert first.opts["pen"].color().name() == COCH_COLOR
        assert second.opts["pen"].color().name() == VEST_COLOR

    def test_manual_y_range(self, build_plot):
        plot = build_plot(settings=make_settings(auto_y=False, y_min=-10.0, y_max=300.0))
        y_low, y_high = plot.viewRange()[1]
        assert y_low == pytest.approx(-10.0)
        assert y_high == pytest.approx(300.0)

    def test_auto_y_leaves_autorange_enabled(self, build_plot):
        assert build_plot().plotItem.vb.autoRangeEnabled()[1]

    def test_attach_hover_called_with_plot(self, build_plot):
        hover = Mock()
        plot = build_plot(attach_hover=hover)
        hover.assert_called_once_with(plot)


# ─────────────────────────────────────────────────────────────────────
# export_io_graph
# ─────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def svg_export_works(qapp) -> bool:
    """
    Some pyqtgraph/Qt combinations (e.g. pyqtgraph 0.14.0 with Qt 6.11) crash
    inside pyqtgraph's own SVGExporter on *any* plot. That is a library issue,
    not a bug in input_output.py, so real SVG-writing tests are skipped there.
    """
    import tempfile

    import pyqtgraph as pg
    import pyqtgraph.exporters

    # Session-scoped, so qtbot isn't available: clean the probe up by hand.
    probe = pg.PlotWidget()
    try:
        probe.plot([0, 1], [0, 1])
        probe.resize(200, 200)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                pyqtgraph.exporters.SVGExporter(probe.plotItem).export(os.path.join(tmp, "p.svg"))
                return True
            except Exception:
                return False
    finally:
        probe.close()
        probe.deleteLater()


@pytest.fixture
def requires_svg(svg_export_works):
    if not svg_export_works:
        pytest.skip("pyqtgraph's SVGExporter is broken with this Qt version (library issue)")


class TestExportIoGraph:
    @pytest.fixture
    def plot(self, build_plot):
        plot = build_plot(
            x1=np.array([60.0, 80.0, 100.0]),
            y1=np.array([1.0, 2.0, 3.0]),
        )
        plot.resize(600, 400)
        return plot

    @pytest.mark.parametrize("name", ["graph.svg", "GRAPH.SVG"])
    def test_svg_dispatches_to_svg_exporter(self, plot, monkeypatch, name):
        svg_cls, img_cls = Mock(), Mock()
        monkeypatch.setattr(io_mod.pyqtgraph.exporters, "SVGExporter", svg_cls)
        monkeypatch.setattr(io_mod.pyqtgraph.exporters, "ImageExporter", img_cls)

        export_io_graph(plot, name)

        svg_cls.assert_called_once_with(plot.plotItem)
        svg_cls.return_value.export.assert_called_once_with(name)
        img_cls.assert_not_called()

    def test_png_dispatches_to_image_exporter_at_2400px(self, plot, monkeypatch):
        params = {}
        img_cls = Mock()
        img_cls.return_value.parameters.return_value = params
        svg_cls = Mock()
        monkeypatch.setattr(io_mod.pyqtgraph.exporters, "SVGExporter", svg_cls)
        monkeypatch.setattr(io_mod.pyqtgraph.exporters, "ImageExporter", img_cls)

        export_io_graph(plot, "graph.PNG")

        img_cls.assert_called_once_with(plot.plotItem)
        assert params["width"] == 2400
        img_cls.return_value.export.assert_called_once_with("graph.PNG")
        svg_cls.assert_not_called()

    @pytest.mark.usefixtures("requires_svg")
    def test_svg_export(self, plot, tmp_path):
        path = tmp_path / "graph.svg"
        export_io_graph(plot, str(path))
        assert "<svg" in path.read_text()

    def test_png_export(self, plot, tmp_path):
        path = tmp_path / "graph.png"
        export_io_graph(plot, str(path))
        assert path.read_bytes().startswith(b"\x89PNG")

    def test_png_export_width_is_2400(self, plot, tmp_path):
        from PyQt6.QtGui import QImage

        path = tmp_path / "graph.png"
        export_io_graph(plot, str(path))
        assert QImage(str(path)).width() == 2400

    def test_png_extension_is_case_insensitive(self, plot, tmp_path):
        path = tmp_path / "Graph.Png"
        export_io_graph(plot, str(path))
        assert path.read_bytes().startswith(b"\x89PNG")

    @pytest.mark.parametrize("name", ["graph.jpg", "graph.pdf", "graph", "graph.svg.txt"])
    def test_unsupported_extension_raises(self, plot, tmp_path, name):
        with pytest.raises(ValueError, match="Unsupported export format"):
            export_io_graph(plot, str(tmp_path / name))
        assert not (tmp_path / name).exists()


# ─────────────────────────────────────────────────────────────────────
# build_io_curve_from_table — validation and early exits
# ─────────────────────────────────────────────────────────────────────

@pytest.mark.usefixtures("messages")
class TestWorkflowValidation:
    def test_no_rows_selected(self, run_workflow, parent, standard_table, messages, fake_dialog):
        fake_dialog()
        result = run_workflow(parent, standard_table, {0: False, 1: False})
        assert result is None
        assert messages.calls[0][0] == "information"
        assert "Select the recordings" in messages.calls[0][2]

    def test_missing_db_column(self, run_workflow, parent, make_table, messages, fake_dialog):
        fake_dialog()
        table = make_table(["File", COCHLEAR_HEADER], [["a", "1"], ["b", "2"]])
        assert run_workflow(parent, table, all_checked(2)) is None
        assert messages.calls == [("warning", "I/O Graph", f"Could not find the '{DB_HEADER}' column.")]

    def test_no_valid_db_values(self, run_workflow, parent, make_table, messages, fake_dialog):
        fake_dialog()
        table = make_table(STANDARD_HEADERS, [["a", "—", "1", "1"], ["b", "", "2", "2"]])
        assert run_workflow(parent, table, all_checked(2)) is None
        assert "no valid dB values" in messages.calls[0][2]

    def test_dialog_receives_selected_db_values(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog(accepted=False)
        run_workflow(parent, standard_table, {0: True, 1: False, 2: True, 3: False})
        assert fake_dialog.received_db_values == [80.0, 100.0]

    def test_cancelled_dialog(self, run_workflow, parent, standard_table, messages, fake_dialog):
        fake_dialog(accepted=False)
        assert run_workflow(parent, standard_table, all_checked(4)) is None
        assert messages.calls == []

    def test_invalid_settings_are_shown_as_warning(self, run_workflow, parent, standard_table, messages, fake_dialog):
        # The rules themselves are unit-tested; this checks the message reaches the user.
        fake_dialog(make_settings(db_min=90, db_max=80))
        assert run_workflow(parent, standard_table, all_checked(4)) is None
        assert messages.calls == [
            ("warning", "I/O Graph", "Minimum dB must be smaller than or equal to maximum dB.")
        ]

    def test_db_min_equal_max_is_allowed_but_needs_two_points(self, run_workflow, parent, standard_table, messages, fake_dialog):
        # Passes range validation, then fails because only one point lies at 80 dB.
        fake_dialog(make_settings(db_min=80, db_max=80))
        assert run_workflow(parent, standard_table, all_checked(4)) is None
        assert "At least two" in messages.calls[0][2]

    def test_missing_ptp_column_single_mode(self, run_workflow, parent, make_table, messages, fake_dialog):
        fake_dialog(make_settings(measurement_name=VESTIBULAR_HEADER))
        table = make_table(["File", DB_HEADER, COCHLEAR_HEADER], [["a", "60", "1"], ["b", "70", "2"]])
        assert run_workflow(parent, table, all_checked(2)) is None
        assert f"'{VESTIBULAR_HEADER}'" in messages.calls[0][2]

    def test_too_few_points_single_mode(self, run_workflow, parent, standard_table, messages, fake_dialog):
        fake_dialog(make_settings(measurement_name=COCHLEAR_HEADER))
        assert run_workflow(parent, standard_table, {0: True}) is None
        assert "At least two" in messages.calls[0][2]

    def test_missing_column_both_mode(self, run_workflow, parent, make_table, messages, fake_dialog):
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        table = make_table(["File", DB_HEADER, COCHLEAR_HEADER], [["a", "60", "1"], ["b", "70", "2"]])
        assert run_workflow(parent, table, all_checked(2)) is None
        assert "Could not find both" in messages.calls[0][2]

    def test_no_plottable_data_both_mode(self, run_workflow, parent, make_table, messages, fake_dialog):
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        table = make_table(STANDARD_HEADERS, [["a", "60", "—", "—"], ["b", "70", "—", "—"]])
        assert run_workflow(parent, table, all_checked(2)) is None
        assert "No valid Cochlear or Vestibular" in messages.calls[0][2]

    def test_hover_not_called_on_failure(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog(accepted=False)
        hover = Mock()
        run_workflow(parent, standard_table, all_checked(4), attach_hover=hover)
        hover.assert_not_called()


# ─────────────────────────────────────────────────────────────────────
# build_io_curve_from_table — successful runs
# ─────────────────────────────────────────────────────────────────────

@pytest.mark.usefixtures("messages")
class TestWorkflowSuccess:
    def test_single_cochlear(self, run_workflow, parent, standard_table, messages, fake_dialog):
        fake_dialog(make_settings(measurement_name=COCHLEAR_HEADER))
        result = run_workflow(parent, standard_table, all_checked(4))

        assert result is not None
        assert messages.calls == []
        assert result.title == f"I/O Graph — {COCHLEAR_HEADER}"
        assert result.measurement_name == COCHLEAR_HEADER
        assert result.point_count == 4

        (item,) = data_items(result.plot)
        np.testing.assert_array_equal(item.xData, [60, 70, 80, 100])
        np.testing.assert_array_equal(item.yData, [80.0, 95.0, 120.5, 200.0])
        assert item.opts["pen"].color().name() == COCH_COLOR

    def test_single_vestibular_uses_vestibular_colour(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog(make_settings(measurement_name=VESTIBULAR_HEADER))
        result = run_workflow(parent, standard_table, all_checked(4))

        assert result.point_count == 3  # row 3 has a "—" placeholder
        (item,) = data_items(result.plot)
        assert item.opts["pen"].color().name() == VEST_COLOR

    def test_db_range_filter_applied(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog(make_settings(db_min=65, db_max=85))
        result = run_workflow(parent, standard_table, all_checked(4))
        (item,) = data_items(result.plot)
        np.testing.assert_array_equal(item.xData, [70, 80])

    def test_only_checked_rows_used(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog()
        result = run_workflow(parent, standard_table, {0: True, 1: False, 2: True, 3: False})
        (item,) = data_items(result.plot)
        np.testing.assert_array_equal(item.xData, [80, 100])

    def test_manual_y_range_applied(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog(make_settings(auto_y=False, y_min=0.0, y_max=500.0))
        result = run_workflow(parent, standard_table, all_checked(4))
        assert result.plot.viewRange()[1] == pytest.approx([0.0, 500.0])

    def test_both_series(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        result = run_workflow(parent, standard_table, all_checked(4))

        assert result.title == "I/O Graph — Cochlear and Vestibular PtP"
        assert result.measurement_name == BOTH_HEADER
        assert result.point_count == 4 + 3

        coch, vest = data_items(result.plot)
        assert coch.name() == COCHLEAR_HEADER
        assert vest.name() == VESTIBULAR_HEADER
        np.testing.assert_array_equal(vest.xData, [60, 80, 100])
        assert result.plot.plotItem.legend is not None

    def test_both_mode_with_only_cochlear_data(self, run_workflow, parent, make_table, fake_dialog):
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        table = make_table(STANDARD_HEADERS, [["a", "60", "1", "—"], ["b", "70", "2", "—"]])
        result = run_workflow(parent, table, all_checked(2))

        assert result.point_count == 2
        (item,) = data_items(result.plot)
        assert item.name() == COCHLEAR_HEADER
        assert result.plot.plotItem.legend is None

    def test_both_mode_with_only_vestibular_data(self, run_workflow, parent, make_table, fake_dialog):
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        table = make_table(STANDARD_HEADERS, [["a", "60", "—", "5"], ["b", "70", "—", "6"]])
        result = run_workflow(parent, table, all_checked(2))

        assert result.point_count == 2
        items = data_items(result.plot)
        # Current behaviour: an empty Cochlear series is still added.
        assert [i.name() for i in items] == [COCHLEAR_HEADER, VESTIBULAR_HEADER]
        assert len(items[0].xData if items[0].xData is not None else []) == 0
        np.testing.assert_array_equal(items[1].yData, [5, 6])

    def test_both_mode_drops_series_with_single_point(self, run_workflow, parent, make_table, messages, fake_dialog):
        # Current behaviour: a series with just one valid point is silently omitted.
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        table = make_table(
            STANDARD_HEADERS,
            [["a", "60", "1", "5"], ["b", "70", "2", "—"], ["c", "80", "3", "—"]],
        )
        result = run_workflow(parent, table, all_checked(3))
        assert result.point_count == 3
        assert len(data_items(result.plot)) == 1
        assert messages.calls == []

    def test_attach_hover_called_once(self, run_workflow, parent, standard_table, fake_dialog):
        fake_dialog()
        hover = Mock()
        result = run_workflow(parent, standard_table, all_checked(4), attach_hover=hover)
        hover.assert_called_once_with(result.plot)

    def test_result_plot_is_exportable_as_png(self, run_workflow, parent, standard_table, fake_dialog, tmp_path):
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        result = run_workflow(parent, standard_table, all_checked(4))
        result.plot.resize(600, 400)
        path = tmp_path / "out.png"
        export_io_graph(result.plot, str(path))
        assert path.stat().st_size > 0

    @pytest.mark.usefixtures("requires_svg")
    def test_result_plot_is_exportable_as_svg(self, run_workflow, parent, standard_table, fake_dialog, tmp_path):
        fake_dialog(make_settings(measurement_name=BOTH_HEADER))
        result = run_workflow(parent, standard_table, all_checked(4))
        result.plot.resize(600, 400)
        path = tmp_path / "out.svg"
        export_io_graph(result.plot, str(path))
        assert "<svg" in path.read_text()
