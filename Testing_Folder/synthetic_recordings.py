"""
Hand-built recordings shared by the unit and integration tests. No Qt.

Data mirrors the lab's Excel layout as recordings.load_recordings produces it:
  Columns A–I  (0–8)   metadata  (index 1 is dropped from the GUI table)
  Columns J–L  (9–11)  Vestibular Min / Max / PtP
  Columns M–O  (12–14) Cochlear   Min / Max / PtP
  Columns P+   (15+)   PCM samples; the first header row holds time (ms)
Every recording has a known noise PtP of 2.0 in the 0–1 ms window, so
expected SNRs can be computed independently.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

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
    """Build a DataFrame with the same flattened column names the app produces."""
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


def snr_db(signal_ptp: float, noise_ptp: float = NOISE_PTP) -> float:
    """Independent oracle for the SNR currently implemented (10·log10)."""
    return 10.0 * math.log10(signal_ptp / noise_ptp)
