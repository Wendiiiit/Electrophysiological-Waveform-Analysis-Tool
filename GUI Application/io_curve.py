"""
I/O-graph logic: picking rows, parsing values and validating settings.

No Qt here — inputs are plain lists of cell text, so it can be unit-tested
without a QApplication. input_output.py reads the table and calls these.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


DB_HEADER = "dB atten."
COCHLEAR_HEADER = "Cochlear PtP"
VESTIBULAR_HEADER = "Vestibular PtP"
BOTH_HEADER = "Both"


@dataclass
class IOCurveSettings:
    """User-selected settings for one I/O Graph."""

    measurement_name: str
    db_min: float
    db_max: float
    auto_y: bool
    y_min: float | None
    y_max: float | None


def _parse_finite(text) -> float | None:
    """float(text) if it's a finite number, else None (also for None or "—")."""
    if text is None:
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def selected_rows(check_states: dict[int, bool]) -> list[int]:
    """Return row indices currently checked by the user."""

    return [row_idx for row_idx, checked in check_states.items() if checked]


def parse_db_values(texts: Sequence[str | None]) -> list[float]:
    """Keep the finite dB values; skip blanks and unparseable text."""

    values: list[float] = []
    for text in texts:
        value = _parse_finite(text)
        if value is not None:
            values.append(value)
    return values


def collect_io_data(
    db_texts: Sequence[str | None],
    ptp_texts: Sequence[str | None],
    db_min: float,
    db_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair up valid (dB, PtP) values in the dB range and sort by dB.

    db_texts[i] and ptp_texts[i] come from the same row. None means the
    cell is missing.
    """

    x_values: list[float] = []
    y_values: list[float] = []

    for db_text, ptp_text in zip(db_texts, ptp_texts):
        if db_text is None or ptp_text is None:
            continue

        # Also skips display placeholders such as "—".
        db_value = _parse_finite(db_text)
        ptp_value = _parse_finite(ptp_text)
        if db_value is None or ptp_value is None:
            continue

        if not (db_min <= db_value <= db_max):
            continue

        x_values.append(db_value)
        y_values.append(ptp_value)

    if len(x_values) < 2:
        raise ValueError(
            "At least two valid selected recordings are needed "
            "to generate an I/O Graph."
        )

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)

    # Connect points in increasing dB order rather than spreadsheet row order.
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def validate_settings(settings: IOCurveSettings) -> str | None:
    """Return an error message if the settings can't be plotted, else None."""

    if settings.db_min > settings.db_max:
        return "Minimum dB must be smaller than or equal to maximum dB."

    if (
        settings.y_min is not None
        and settings.y_max is not None
        and settings.y_min >= settings.y_max
    ):
        return "Y-axis minimum must be smaller than Y-axis maximum."

    return None
