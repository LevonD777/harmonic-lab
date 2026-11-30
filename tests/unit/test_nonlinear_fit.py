"""Тесты нелинейной гармонической регрессии (метод Прони)."""
import numpy as np
import pytest

from harmonic_lab.core.types import HarmonicComponent
from harmonic_lab.data_engine.generators import (
    add_noise,
    generate_multi_sine,
    generate_sine,
)
from harmonic_lab.harmonic_models.nonlinear_fit import (
    estimate_frequencies_fft,
    fit_nonlinear,
    fit_with_fft_initialization,
)


def test_estimate_frequencies_fft_single() -> None:
    n = 1024
    freq = 0.125
    ts = generate_sine(n=n, amplitude=1.0, frequency=freq)
    freqs = estimate_frequencies_fft(ts.values, top_k=1)
    assert len(freqs) == 1
    assert freqs[0] == pytest.approx(freq, abs=1.0 / n)


def test_fit_nonlinear_recovers_single_freq() -> None:
    n = 500
    true_freq = 0.1
    true_amp = 1.5
    true_phase = np.pi / 3
    ts = generate_sine(n=n, amplitude=true_amp, frequency=true_freq, phase=true_phase)
    init_freq = true_freq * 1.1
    result = fit_nonlinear(ts.t, ts.values, initial_frequencies=[init_freq])

    c = result.params.components[0]
    assert c.frequency == pytest.approx(true_freq, abs=1e-8)
    assert c.amplitude == pytest.approx(true_amp, abs=1e-6)
    assert result.rss < 1e-15


def test_fit_nonlinear_recovers_two_freqs() -> None:
    n = 1000
    comps = [
        HarmonicComponent(amplitude=1.0, frequency=0.05, phase=0.0),
        HarmonicComponent(amplitude=0.7, frequency=0.15, phase=np.pi / 4),
    ]
    ts = generate_multi_sine(n=n, components=comps)
    init = [0.05 * 1.05, 0.15 * 0.95]
    result = fit_nonlinear(ts.t, ts.values, initial_frequencies=init)

    freqs_found = sorted(c.frequency for c in result.params.components)
    assert freqs_found[0] == pytest.approx(0.05, abs=1e-6)
    assert freqs_found[1] == pytest.approx(0.15, abs=1e-6)
    assert result.rss < 1e-12


def test_fit_nonlinear_with_noise() -> None:
    rng = np.random.default_rng(42)
    n = 2000
    true_freq = 0.1
    true_amp = 1.0
    ts = generate_sine(n=n, amplitude=true_amp, frequency=true_freq)
    noisy = add_noise(ts, std=0.1, rng=rng)
    result = fit_nonlinear(noisy.t, noisy.values, initial_frequencies=[0.11])

    c = result.params.components[0]
    assert abs(c.frequency - true_freq) < 0.005


def test_fit_nonlinear_with_trend() -> None:
    n = 500
    true_freq = 0.08
    ts = generate_sine(n=n, amplitude=1.0, frequency=true_freq)
    trend = 2.0 + 0.05 * ts.t
    values = ts.values + trend
    result = fit_nonlinear(
        ts.t, values, initial_frequencies=[0.085], with_trend=True
    )

    c = result.params.components[0]
    assert c.frequency == pytest.approx(true_freq, abs=1e-4)
    assert result.params.trend_intercept == pytest.approx(2.0, abs=1e-3)
    assert result.params.trend_slope == pytest.approx(0.05, abs=1e-3)


def test_fit_with_fft_initialization() -> None:
    n = 1024
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.125)
    result = fit_with_fft_initialization(ts.t, ts.values, n_components=1)
    c = result.params.components[0]
    assert c.frequency == pytest.approx(0.125, abs=1e-6)


def test_fit_with_fft_initialization_too_many_components() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    with pytest.raises(ValueError, match="FFT"):
        fit_with_fft_initialization(ts.t, ts.values, n_components=5)


def test_fit_nonlinear_rejects_bad_initial_frequency() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    with pytest.raises(ValueError, match="initial_frequency"):
        fit_nonlinear(ts.t, ts.values, initial_frequencies=[0.0])
    with pytest.raises(ValueError, match="initial_frequency"):
        fit_nonlinear(ts.t, ts.values, initial_frequencies=[0.6])


def test_fit_nonlinear_rejects_empty() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    with pytest.raises(ValueError, match="пуст"):
        fit_nonlinear(ts.t, ts.values, initial_frequencies=[])


def test_fit_nonlinear_returns_metadata() -> None:
    n = 500
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    result = fit_nonlinear(ts.t, ts.values, initial_frequencies=[0.11])
    # Метод теперь 'prony' или 'fft_refine' (что лучше по RSS)
    assert result.method in ("prony", "fft_refine")
    assert "method_chosen" in result.extra
    assert "all_rss" in result.extra
    assert "initial_frequencies" in result.extra
