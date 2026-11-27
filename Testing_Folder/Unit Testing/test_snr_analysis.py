"""
Unit tests for snr_analysis.py (noise peak-to-peak and SNR calculation).

Run with:
    pytest "Unit Testing/test_snr_analysis.py" -v

Only pytest and numpy are required (no Qt).

Test oracles
------------
* Hand-built synthetic waveforms whose noise PtP can be worked out by hand.
* Known-answer SNR values computed independently of the code under test.
* Mathematical properties that must hold for ANY correct implementation
  (scale invariance, DC-offset invariance, monotonicity, sign of the result).

Known defects are written against the INTENDED behaviour and marked
xfail(strict=True): they fail today, and will start "passing unexpectedly"
(turning the suite red) once fixed, prompting removal of the marker.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from snr_analysis import calculate_noise_ptp, calculate_snr


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

# The dB factor currently implemented in calculate_snr (10·log10).
# See TestAmplitudeConvention for why this is flagged.
CURRENT_DB_FACTOR = 10.0


def expected_snr(signal_ptp: float, noise_ptp: float, factor: float = CURRENT_DB_FACTOR) -> float:
    """Independent oracle for the SNR formula."""
    return factor * math.log10(signal_ptp / noise_ptp)


def make_waveform(
    duration_ms: float = 60.0,
    step_ms: float = 0.1,
    noise_values: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a time axis and a PCM trace that is zero everywhere except the
    0–1 ms noise window, which is filled with `noise_values` (cycled).
    The noise PtP is therefore max(noise_values) - min(noise_values).
    """
    n = int(round(duration_ms / step_ms)) + 1
    time_ms = np.round(np.arange(n) * step_ms, 10)
    pcm = np.zeros(n)

    if noise_values is not None:
        window = np.flatnonzero((time_ms >= 0.0) & (time_ms <= 1.0))
        for k, idx in enumerate(window):
            pcm[idx] = noise_values[k % len(noise_values)]

    return time_ms, pcm


def snr_pair(noise, coch=None, vest=None):
    """Call calculate_snr with keywords; returns (vestibular, cochlear)."""
    return calculate_snr(
        noise_ptp=noise,
        cochlear_signal_ptp=coch,
        vestibular_signal_ptp=vest,
    )


# ─────────────────────────────────────────────────────────────────────
# calculate_noise_ptp — known answers
# ─────────────────────────────────────────────────────────────────────

class TestNoisePtpKnownAnswers:
    def test_symmetric_noise(self):
        t, pcm = make_waveform(noise_values=[-1.0, 1.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(2.0)

    def test_asymmetric_noise(self):
        t, pcm = make_waveform(noise_values=[-0.5, 3.0, 1.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(3.5)

    def test_all_negative_noise(self):
        t, pcm = make_waveform(noise_values=[-4.0, -1.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(3.0)

    def test_flat_window_gives_zero(self):
        t, pcm = make_waveform(noise_values=[2.5])
        assert calculate_noise_ptp(t, pcm) == 0.0

    def test_returns_python_float(self):
        t, pcm = make_waveform(noise_values=[-1.0, 1.0])
        result = calculate_noise_ptp(t, pcm)
        assert type(result) is float

    def test_integer_input_arrays(self):
        t = np.array([0, 1, 2, 3])
        pcm = np.array([-2, 5, 100, 100])
        assert calculate_noise_ptp(t, pcm) == 7.0


# ─────────────────────────────────────────────────────────────────────
# calculate_noise_ptp — window selection
# ─────────────────────────────────────────────────────────────────────

class TestNoiseWindow:
    def test_signal_outside_window_is_ignored(self):
        # A large response after 1 ms must not leak into the noise estimate.
        t, pcm = make_waveform(noise_values=[-1.0, 1.0])
        pcm[t > 1.0] = 500.0
        assert calculate_noise_ptp(t, pcm) == pytest.approx(2.0)

    def test_window_start_is_inclusive(self):
        t = np.array([0.0, 0.5, 1.0, 1.5])
        pcm = np.array([-10.0, 0.0, 0.0, 99.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(10.0)

    def test_window_end_is_inclusive(self):
        t = np.array([0.0, 0.5, 1.0, 1.5])
        pcm = np.array([0.0, 0.0, 10.0, 99.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(10.0)

    def test_sample_just_after_window_excluded(self):
        t = np.array([0.0, 1.0, 1.0001])
        pcm = np.array([0.0, 1.0, 1000.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(1.0)

    def test_negative_time_before_window_excluded(self):
        # Pre-trigger samples (t < 0) are not part of the default window.
        t = np.array([-0.5, 0.0, 0.5, 1.0])
        pcm = np.array([1000.0, 0.0, 2.0, 1.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(2.0)

    def test_custom_window(self):
        t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        pcm = np.array([100.0, 100.0, -1.0, 3.0, 100.0])
        assert calculate_noise_ptp(t, pcm, noise_start=2.0, noise_end=3.0) == pytest.approx(4.0)

    def test_unsorted_time_axis_uses_values_not_positions(self):
        # Selection is by time value, so sample order does not matter.
        t = np.array([5.0, 0.5, 3.0, 0.0])
        pcm = np.array([99.0, 2.0, 99.0, -2.0])
        assert calculate_noise_ptp(t, pcm) == pytest.approx(4.0)

    def test_single_sample_window_gives_zero(self):
        t = np.array([0.0, 2.0, 3.0])
        pcm = np.array([7.0, 1.0, 9.0])
        assert calculate_noise_ptp(t, pcm) == 0.0


# ─────────────────────────────────────────────────────────────────────
# calculate_noise_ptp — invalid input
# ─────────────────────────────────────────────────────────────────────

class TestNoisePtpInvalidInput:
    def test_no_samples_in_window_raises(self):
        t = np.array([2.0, 3.0, 4.0])
        pcm = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="No samples found"):
            calculate_noise_ptp(t, pcm)

    def test_empty_arrays_raise(self):
        with pytest.raises(ValueError, match="No samples found"):
            calculate_noise_ptp(np.array([]), np.array([]))

    def test_reversed_window_raises(self):
        t, pcm = make_waveform(noise_values=[-1.0, 1.0])
        with pytest.raises(ValueError):
            calculate_noise_ptp(t, pcm, noise_start=1.0, noise_end=0.0)

    def test_length_mismatch_raises(self):
        # Boolean mask length must equal pcm length.
        with pytest.raises(IndexError):
            calculate_noise_ptp(np.array([0.0, 0.5, 1.0]), np.array([1.0, 2.0]))

    @pytest.mark.xfail(
        strict=True,
        reason="Known defect: NaN inside the noise window propagates as NaN "
               "PtP instead of raising (silent failure).",
    )
    def test_nan_in_noise_window_raises(self):
        t = np.array([0.0, 0.5, 1.0])
        pcm = np.array([1.0, np.nan, -1.0])
        with pytest.raises(ValueError):
            calculate_noise_ptp(t, pcm)


# ─────────────────────────────────────────────────────────────────────
# calculate_noise_ptp — properties
# ─────────────────────────────────────────────────────────────────────

class TestNoisePtpProperties:
    @pytest.mark.parametrize("offset", [-1000.0, -3.5, 0.0, 42.0, 1e6])
    def test_dc_offset_invariance(self, offset):
        t, pcm = make_waveform(noise_values=[-1.0, 0.3, 1.0])
        base = calculate_noise_ptp(t, pcm)
        assert calculate_noise_ptp(t, pcm + offset) == pytest.approx(base)

    @pytest.mark.parametrize("k", [0.001, 0.5, 2.0, 1000.0])
    def test_scales_linearly(self, k):
        t, pcm = make_waveform(noise_values=[-1.0, 0.3, 1.0])
        base = calculate_noise_ptp(t, pcm)
        assert calculate_noise_ptp(t, pcm * k) == pytest.approx(base * k)

    def test_polarity_inversion_invariance(self):
        t, pcm = make_waveform(noise_values=[-0.5, 3.0, 1.0])
        assert calculate_noise_ptp(t, -pcm) == pytest.approx(calculate_noise_ptp(t, pcm))

    def test_never_negative(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            t = np.sort(rng.uniform(0.0, 1.0, size=20))
            pcm = rng.normal(0.0, 10.0, size=20)
            assert calculate_noise_ptp(t, pcm) >= 0.0

    def test_does_not_modify_inputs(self):
        t, pcm = make_waveform(noise_values=[-1.0, 1.0])
        t_copy, pcm_copy = t.copy(), pcm.copy()
        calculate_noise_ptp(t, pcm)
        np.testing.assert_array_equal(t, t_copy)
        np.testing.assert_array_equal(pcm, pcm_copy)


# ─────────────────────────────────────────────────────────────────────
# calculate_snr — known answers
# ─────────────────────────────────────────────────────────────────────

class TestSnrKnownAnswers:
    @pytest.mark.parametrize(
        "signal, noise",
        [(10.0, 1.0), (100.0, 1.0), (50.0, 2.0), (3.0, 1.5), (0.5, 0.1)],
    )
    def test_cochlear_matches_formula(self, signal, noise):
        _, coch = snr_pair(noise, coch=signal)
        assert coch == pytest.approx(expected_snr(signal, noise))

    @pytest.mark.parametrize(
        "signal, noise",
        [(10.0, 1.0), (100.0, 1.0), (50.0, 2.0), (3.0, 1.5), (0.5, 0.1)],
    )
    def test_vestibular_matches_formula(self, signal, noise):
        vest, _ = snr_pair(noise, vest=signal)
        assert vest == pytest.approx(expected_snr(signal, noise))

    def test_equal_signal_and_noise_is_zero_db(self):
        vest, coch = snr_pair(4.0, coch=4.0, vest=4.0)
        assert vest == pytest.approx(0.0)
        assert coch == pytest.approx(0.0)

    def test_signal_below_noise_is_negative(self):
        vest, coch = snr_pair(10.0, coch=1.0, vest=5.0)
        assert coch < 0.0
        assert vest < 0.0

    def test_returns_python_floats(self):
        vest, coch = snr_pair(1.0, coch=10.0, vest=10.0)
        assert type(vest) is float
        assert type(coch) is float

    def test_accepts_numpy_scalars_and_ints(self):
        vest, coch = snr_pair(np.float32(2.0), coch=np.int64(20), vest=20)
        assert coch == pytest.approx(expected_snr(20.0, 2.0))
        assert vest == pytest.approx(expected_snr(20.0, 2.0))


# ─────────────────────────────────────────────────────────────────────
# calculate_snr — return order and channel independence
# ─────────────────────────────────────────────────────────────────────

class TestSnrReturnContract:
    def test_return_order_is_vestibular_then_cochlear(self):
        # The parameters list cochlear first but the tuple returns vestibular
        # first. Pin this so a refactor cannot silently swap the columns.
        vest, coch = snr_pair(1.0, coch=100.0, vest=10.0)
        assert vest == pytest.approx(expected_snr(10.0, 1.0))
        assert coch == pytest.approx(expected_snr(100.0, 1.0))
        assert vest != coch

    def test_returns_two_tuple(self):
        result = snr_pair(1.0, coch=2.0, vest=3.0)
        assert isinstance(result, tuple) and len(result) == 2

    def test_invalid_cochlear_does_not_affect_vestibular(self):
        vest, coch = snr_pair(1.0, coch=None, vest=10.0)
        assert coch is None
        assert vest == pytest.approx(expected_snr(10.0, 1.0))

    def test_invalid_vestibular_does_not_affect_cochlear(self):
        vest, coch = snr_pair(1.0, coch=10.0, vest=float("nan"))
        assert vest is None
        assert coch == pytest.approx(expected_snr(10.0, 1.0))

    def test_both_missing(self):
        assert snr_pair(1.0) == (None, None)


# ─────────────────────────────────────────────────────────────────────
# calculate_snr — invalid signal values map to None
# ─────────────────────────────────────────────────────────────────────

INVALID_SIGNALS = [None, float("nan"), float("inf"), float("-inf"), 0.0, -0.0, -5.0, np.nan]


class TestSnrInvalidSignal:
    @pytest.mark.parametrize("bad", INVALID_SIGNALS)
    def test_invalid_cochlear_gives_none(self, bad):
        _, coch = snr_pair(1.0, coch=bad, vest=10.0)
        assert coch is None

    @pytest.mark.parametrize("bad", INVALID_SIGNALS)
    def test_invalid_vestibular_gives_none(self, bad):
        vest, _ = snr_pair(1.0, coch=10.0, vest=bad)
        assert vest is None

    def test_tiny_positive_signal_is_valid(self):
        _, coch = snr_pair(1.0, coch=1e-12)
        assert coch is not None
        assert coch == pytest.approx(expected_snr(1e-12, 1.0))


# ─────────────────────────────────────────────────────────────────────
# calculate_snr — invalid noise
# ─────────────────────────────────────────────────────────────────────

class TestSnrInvalidNoise:
    @pytest.mark.parametrize("noise", [0.0, -0.0, -1.0, -1e-9])
    def test_non_positive_noise_raises(self, noise):
        with pytest.raises(ValueError, match="Noise PtP must be greater than zero"):
            snr_pair(noise, coch=10.0, vest=10.0)

    def test_non_positive_noise_raises_even_without_signals(self):
        with pytest.raises(ValueError):
            snr_pair(0.0)

    @pytest.mark.xfail(
        strict=True,
        reason="Known defect: NaN noise passes the `<= 0` check and yields "
               "NaN SNR instead of raising (silent failure).",
    )
    def test_nan_noise_raises(self):
        with pytest.raises(ValueError):
            snr_pair(float("nan"), coch=10.0, vest=10.0)

    @pytest.mark.xfail(
        strict=True,
        reason="Known defect: infinite noise yields -inf dB instead of raising.",
    )
    def test_inf_noise_raises(self):
        with pytest.raises(ValueError):
            snr_pair(float("inf"), coch=10.0, vest=10.0)


# ─────────────────────────────────────────────────────────────────────
# calculate_snr — properties
# ─────────────────────────────────────────────────────────────────────

class TestSnrProperties:
    @pytest.mark.parametrize("k", [1e-6, 0.01, 3.0, 1e6])
    def test_scale_invariance(self, k):
        # Scaling signal and noise together (e.g. a gain change) must not
        # change the SNR.
        _, base = snr_pair(2.0, coch=30.0)
        _, scaled = snr_pair(2.0 * k, coch=30.0 * k)
        assert scaled == pytest.approx(base)

    def test_strictly_increasing_in_signal(self):
        signals = [0.1, 1.0, 2.0, 10.0, 100.0, 1e4]
        values = [snr_pair(1.0, coch=s)[1] for s in signals]
        assert all(a < b for a, b in zip(values, values[1:]))

    def test_strictly_decreasing_in_noise(self):
        noises = [0.01, 0.1, 1.0, 10.0, 100.0]
        values = [snr_pair(n, coch=50.0)[1] for n in noises]
        assert all(a > b for a, b in zip(values, values[1:]))

    def test_doubling_signal_adds_constant(self):
        # log property: doubling the ratio adds factor·log10(2) dB every time.
        step = CURRENT_DB_FACTOR * math.log10(2.0)
        values = [snr_pair(1.0, coch=s)[1] for s in (1.0, 2.0, 4.0, 8.0)]
        diffs = np.diff(values)
        np.testing.assert_allclose(diffs, step)

    def test_reciprocal_ratio_negates(self):
        _, up = snr_pair(1.0, coch=7.0)
        _, down = snr_pair(7.0, coch=1.0)
        assert up == pytest.approx(-down)


# ─────────────────────────────────────────────────────────────────────
# Amplitude vs power convention
# ─────────────────────────────────────────────────────────────────────

class TestAmplitudeConvention:
    """
    Peak-to-peak is an AMPLITUDE measure. The conventional decibel ratio for
    amplitudes is 20·log10(A_signal / A_noise); 10·log10 applies to POWER
    ratios. The current implementation uses 10·log10, so every SNR is half
    the conventional value. This test states the conventional expectation
    and is marked xfail until the convention is confirmed with the
    supervisor and the code is changed (or, if the lab deliberately uses
    10·log10, this test is deleted and the decision documented).
    """

    @pytest.mark.xfail(
        strict=True,
        reason="Open question / likely defect: 10·log10 applied to an "
               "amplitude (PtP) ratio; conventional amplitude dB is 20·log10.",
    )
    def test_tenfold_amplitude_ratio_is_20_db(self):
        vest, coch = snr_pair(1.0, coch=10.0, vest=10.0)
        assert coch == pytest.approx(20.0)
        assert vest == pytest.approx(20.0)

    def test_current_implementation_uses_10_log10(self):
        # Pins the CURRENT behaviour so any change to the formula is noticed.
        _, coch = snr_pair(1.0, coch=10.0)
        assert coch == pytest.approx(10.0)


# ─────────────────────────────────────────────────────────────────────
# End-to-end within the module: waveform → noise PtP → SNR
# ─────────────────────────────────────────────────────────────────────

class TestNoiseToSnrPipeline:
    def test_synthetic_waveform_pipeline(self):
        # Noise window spans [-1, 1] → noise PtP = 2.
        t, pcm = make_waveform(noise_values=[-1.0, 1.0])
        noise = calculate_noise_ptp(t, pcm)
        vest, coch = calculate_snr(
            noise_ptp=noise,
            cochlear_signal_ptp=200.0,
            vestibular_signal_ptp=20.0,
        )
        assert noise == pytest.approx(2.0)
        assert coch == pytest.approx(expected_snr(200.0, 2.0))
        assert vest == pytest.approx(expected_snr(20.0, 2.0))

    def test_flat_baseline_makes_snr_raise(self):
        # A flat 0–1 ms baseline gives noise PtP = 0, which calculate_snr
        # rejects. viewer.py catches this and shows N/A.
        t, pcm = make_waveform(noise_values=[0.0])
        noise = calculate_noise_ptp(t, pcm)
        with pytest.raises(ValueError):
            calculate_snr(noise_ptp=noise, cochlear_signal_ptp=10.0, vestibular_signal_ptp=10.0)
