"""Тесты FFT и спектрального анализа."""
import numpy as np
import pytest

from harmonic_lab.data_engine.generators import (
    add_noise,
    generate_multi_sine,
    generate_sine,
    generate_white_noise,
)
from harmonic_lab.core.types import HarmonicComponent
from harmonic_lab.freq_estimation.fft import (
    amplitude_spectrum,
    compute_fft,
    fft_phase_at_freq,
    find_peaks,
)


def test_compute_fft_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="1D"):
        compute_fft(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="пуст"):
        compute_fft(np.array([]))
    with pytest.raises(ValueError, match="dt"):
        compute_fft(np.ones(10), dt=0.0)


def test_amplitude_spectrum_sine_peak() -> None:
    """Пик чистой синусоиды даёт amplitude ≈ A на частоте сигнала (частота точно на бине)."""
    n = 1024
    freq = 0.125  # 1024/8 = 128, точно на бине
    ts = generate_sine(n=n, amplitude=2.0, frequency=freq)
    freqs, amps = amplitude_spectrum(ts.values)
    idx = int(np.argmax(amps))
    assert freqs[idx] == pytest.approx(freq, abs=1.0 / n)
    assert amps[idx] == pytest.approx(2.0, rel=1e-6)


def test_amplitude_spectrum_dc() -> None:
    values = np.full(100, 5.0)
    freqs, amps = amplitude_spectrum(values)
    assert freqs[0] == 0.0
    assert amps[0] == pytest.approx(5.0, rel=1e-10)


def test_amplitude_spectrum_white_noise_flat() -> None:
    rng = np.random.default_rng(42)
    ts = generate_white_noise(n=4096, std=1.0, rng=rng)
    freqs, amps = amplitude_spectrum(ts.values)
    assert np.max(amps) < 5.0 * np.mean(amps) + 0.1


def test_find_peaks_single_sine() -> None:
    """Частота точно на бине → амплитуда восстанавливается точно."""
    n = 1024
    freq = 0.125  # точно на бине
    ts = generate_sine(n=n, amplitude=1.5, frequency=freq)
    freqs, amps = amplitude_spectrum(ts.values)
    peaks = find_peaks(freqs, amps, top_k=1)
    assert len(peaks) == 1
    assert peaks[0].frequency == pytest.approx(freq, abs=1.0 / n)
    assert peaks[0].amplitude == pytest.approx(1.5, rel=1e-6)


def test_find_peaks_off_bin_leakage() -> None:
    """
    Частота НЕ на бине → амплитуда занижена (spectral leakage).
    Это ожидаемое физическое поведение, а не баг.
    """
    n = 1024
    freq = 0.1  # 1024 * 0.1 = 102.4, не на бине
    ts = generate_sine(n=n, amplitude=1.5, frequency=freq)
    freqs, amps = amplitude_spectrum(ts.values)
    peaks = find_peaks(freqs, amps, top_k=1)
    assert len(peaks) == 1
    # Амплитуда занижена, но порядок верный
    assert 0.5 < peaks[0].amplitude < 1.5


def test_find_peaks_multi_sine() -> None:
    comps = [
        HarmonicComponent(amplitude=1.0, frequency=0.05, phase=0.0),
        HarmonicComponent(amplitude=0.7, frequency=0.15, phase=0.0),
        HarmonicComponent(amplitude=0.4, frequency=0.25, phase=0.0),
    ]
    ts = generate_multi_sine(n=2048, components=comps)
    freqs, amps = amplitude_spectrum(ts.values)
    peaks = find_peaks(freqs, amps, top_k=3)
    assert len(peaks) == 3
    found_freqs = sorted(p.frequency for p in peaks)
    expected = sorted([0.05, 0.15, 0.25])
    for f_found, f_exp in zip(found_freqs, expected):
        assert f_found == pytest.approx(f_exp, abs=1.0 / 2048)


def test_find_peaks_respects_min_freq() -> None:
    """min_freq отсекает DC, min_amplitude отсекает численный шум."""
    values = np.full(100, 5.0)
    freqs, amps = amplitude_spectrum(values)
    peaks = find_peaks(freqs, amps, top_k=5, min_freq=0.01, min_amplitude=1e-6)
    assert len(peaks) == 0


def test_find_peaks_min_amplitude_filters_noise() -> None:
    """Без min_amplitude шумовые пики проходят; с min_amplitude — отсекаются."""
    values = np.full(100, 5.0)
    freqs, amps = amplitude_spectrum(values)
    # Без min_amplitude шумовые пики 1e-16 считаются
    peaks_naive = find_peaks(freqs, amps, top_k=10, min_freq=0.01)
    assert len(peaks_naive) >= 1
    # С min_amplitude — ничего
    peaks_filtered = find_peaks(freqs, amps, top_k=10, min_freq=0.01, min_amplitude=1e-6)
    assert len(peaks_filtered) == 0


def test_find_peaks_rejects_bad_min_amplitude() -> None:
    with pytest.raises(ValueError, match="min_amplitude"):
        find_peaks(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), min_amplitude=-1.0)


def test_fft_phase_at_freq() -> None:
    n = 1024
    freq = 0.125
    phase = np.pi / 4
    ts = generate_sine(n=n, amplitude=1.0, frequency=freq, phase=phase)
    freqs_full, spectrum = compute_fft(ts.values)
    fft_phase = fft_phase_at_freq(freqs_full, spectrum, freq)
    assert abs(fft_phase) > 1e-6


def test_find_peaks_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="top_k"):
        find_peaks(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), top_k=0)
    with pytest.raises(ValueError, match="разной длины"):
        find_peaks(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="минимум 3"):
        find_peaks(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
