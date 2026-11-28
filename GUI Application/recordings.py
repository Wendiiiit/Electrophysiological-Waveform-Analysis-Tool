"""
Recording data: loading the Excel workbook and per-row waveform maths.

No Qt here — everything takes and returns plain pandas/numpy data, so it can
be unit-tested without a QApplication.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from snr_analysis import calculate_noise_ptp, calculate_snr


# ── Layout constants ──────────────────────────────────────────────────────────
# Columns A–I (0-based: 0–8) are metadata labels
# Columns J–O (9–14) are skipped
# Columns P+ (15 onwards) are PCM data

META_COL_SLICE = slice(0, 9)    # A–I
#Separate Vestibular and Cochlear into two different categories
VESTIBULAR_COL_SLICE = slice(9, 12)  # J-L
COCHLEAR_COL_SLICE = slice(12, 15)   # M-O
PCM_COL_START  = 15             # P (0-based)

# Positions of the PtP measurements within a row
VESTIBULAR_PTP_COL = 11
COCHLEAR_PTP_COL = 14

# Channel Display Windows
CHANNEL_WINDOWS = {
    "All Channels": None,
    "Biological Response": (0.0, 20.0),
    "Acceleration": (20.0, 40.0),
    "Microphone": (40.0, 60.0)
}


#Helper function to handle option values
#For handling missing MIN MAX PtP
def format_optional_value(value) -> str:
    if pd.isna(value):
        return "N/A"

    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "N/A"


def merge_pcm(arrays: list[np.ndarray]) -> np.ndarray:
    """Sum multiple PCM arrays (audio mix), truncating to the shortest length."""
    if not arrays:
        return np.array([])
    min_len = min(len(a) for a in arrays)
    stacked = np.vstack([a[:min_len].astype(float) for a in arrays])
    return stacked.sum(axis=0)


def load_recordings(path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read a workbook into (recordings DataFrame, full time axis in ms).

    Raises whatever pandas raises if the file can't be read.
    """
    # Two header rows — combine them into "Header / Subheader" column names
    df = pd.read_excel(path, header=[0, 1])
    # Flatten multi-index columns to readable strings
    df.columns = [
        " / ".join(str(s) for s in col if not str(s).startswith("Unnamed"))
        or f"Col{i}"
        for i, col in enumerate(df.columns)
    ]
    # Read the full time row from the waveform region.
    # Keep the original column positions intact. We do not remove NaNs
    # here because X and Y must stay positionally aligned by Excel column.
    raw = pd.read_excel(path, header=None)
    time_ms_full = pd.to_numeric(
        raw.iloc[0, PCM_COL_START:],
        errors="coerce"
    ).to_numpy(dtype=float)

    return df, time_ms_full


def get_waveform(
    df: pd.DataFrame | None,
    time_ms_full: np.ndarray | None,
    row_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a validated (time_ms, pcm) pair for one recording.

    A recording may end before the full Excel time template ends. Trailing
    blank PCM cells are therefore treated as the end of that recording.
    Missing values inside the active waveform span are treated as invalid
    instead of being silently removed.
    """
    if df is None:
        raise ValueError("No Excel file is loaded.")

    if time_ms_full is None:
        raise ValueError("No time-axis data is available.")

    pcm_raw = pd.to_numeric(
        df.iloc[row_idx, PCM_COL_START:],
        errors="coerce"
    ).to_numpy(dtype=float)

    time_raw = time_ms_full

    # The full X and Y regions come from the same Excel columns.
    if len(time_raw) != len(pcm_raw):
        raise ValueError(
            f"Time/sample column mismatch: "
            f"{len(time_raw)} time values vs {len(pcm_raw)} PCM cells."
        )

    valid_pcm = np.isfinite(pcm_raw)

    if not valid_pcm.any():
        raise ValueError("This recording contains no PCM samples.")

    # Trailing blanks are allowed and mark the end of a shorter recording.
    last_valid_index = int(np.flatnonzero(valid_pcm)[-1])

    time_ms = time_raw[:last_valid_index + 1]
    pcm = pcm_raw[:last_valid_index + 1]

    # An internal gap would break the time-to-amplitude correspondence.
    if not np.all(np.isfinite(pcm)):
        raise ValueError(
            "The waveform contains missing PCM samples inside the recording."
        )

    if not np.all(np.isfinite(time_ms)):
        raise ValueError(
            "The corresponding time axis contains missing values."
        )

    # Hard requirement: each amplitude sample must have one time value.
    if len(time_ms) != len(pcm):
        raise ValueError(
            f"X/Y mismatch: {len(time_ms)} time points "
            f"vs {len(pcm)} PCM samples."
        )

    if len(time_ms) > 1 and not np.all(np.diff(time_ms) > 0):
        raise ValueError("The time axis is not strictly increasing.")

    return time_ms, pcm


#Channel filtering logic
def filter_channel_window(
    time_ms: np.ndarray,
    pcm: np.ndarray,
    channel: str,
) -> tuple[np.ndarray, np.ndarray]:

    # Show the full waveform
    if channel == "All Channels":
        return time_ms, pcm

    start_ms, end_ms = CHANNEL_WINDOWS[channel]

    if channel == "Microphone":
        mask = (
            (time_ms >= start_ms) &
            (time_ms <= end_ms)
        )
    else:
        mask = (
            (time_ms >= start_ms) &
            (time_ms < end_ms)
        )

    filtered_time = time_ms[mask]
    filtered_pcm = pcm[mask]

    if len(filtered_time) == 0:
        raise ValueError(
            f"No samples found in the "
            f"{start_ms:g}–{end_ms:g} ms window."
        )

    return filtered_time, filtered_pcm


def row_label(df: pd.DataFrame | None, row_idx: int) -> str:
    if df is None:
        return f"Row {row_idx + 1}"
    meta  = df.iloc[row_idx, META_COL_SLICE]
    parts = [str(v) for v in meta.values if str(v).strip() and str(v) != "nan"]
    return "  ·  ".join(parts) if parts else f"Row {row_idx + 1}"


def row_measurements(
    df: pd.DataFrame,
    time_ms_full: np.ndarray | None,
    row_idx: int,
) -> tuple:
    """Return (vestibular PtP, vestibular SNR, cochlear PtP, cochlear SNR).

    PtP values come straight from the spreadsheet (NaN if missing). SNRs are
    None if they can't be calculated for this row.
    """
    row = df.iloc[row_idx]

    # pd.to_numeric ensures us to get a numeric value that can be safely used in maths
    vest_ptp = pd.to_numeric(row.iloc[VESTIBULAR_PTP_COL], errors="coerce")
    coch_ptp = pd.to_numeric(row.iloc[COCHLEAR_PTP_COL], errors="coerce")

    # Calculate SNR using the existing ptp values for each row
    try:
        # Get original full waveform for this row
        time_ms, pcm = get_waveform(df, time_ms_full, row_idx)

        #Shared baseline noise from 0-1ms
        noise_ptp = calculate_noise_ptp(time_ms, pcm)

        # Convert NaN measurements to None
        vestibular_value = None if pd.isna(vest_ptp) else float(vest_ptp)
        cochlear_value = None if pd.isna(coch_ptp) else float(coch_ptp)

        # Calculate two separate SNR values
        vestibular_snr, cochlear_snr = calculate_snr(
            noise_ptp=noise_ptp,
            vestibular_signal_ptp=vestibular_value,
            cochlear_signal_ptp=cochlear_value,
        )

    except (ValueError, TypeError):
        vestibular_snr = None
        cochlear_snr = None

    return vest_ptp, vestibular_snr, coch_ptp, cochlear_snr
