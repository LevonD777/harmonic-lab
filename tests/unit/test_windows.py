"""Тесты оконных функций."""
import numpy as np
import pytest

from harmonic_lab.freq_estimation.windows import (
    apply_window,
    blackman,
    coherent_gain,
    hamming,
    hann,
    rectangular,
)


def test_hann_shape_and_range() -> None:
    w = hann(101)
    assert len(w) == 101
    assert w[0] == pytest.approx(0.0, abs=1e-12)
    assert w[50] == pytest.approx(1.0, abs=1e-12)
    assert np.all(w >= 0.0)
    assert np.all(w <= 1.0)


def test_hann_symmetric() -> None:
    w = hann(101)
    np.testing.assert_allclose(w, w[::-1], atol=1e-12)


def test_hamming_range() -> None:
    w = hamming(101)
    assert len(w) == 101
    assert w[0] == pytest.approx(0.08, abs=1e-12)
    assert w[50] == pytest.approx(1.0, abs=1e-12)
    assert np.all(w >= 0.0)
    assert np.all(w <= 1.0)


def test_blackman_range() -> None:
    w = blackman(101)
    assert len(w) == 101
    assert w[0] == pytest.approx(0.0, abs=1e-12)
    assert w[50] == pytest.approx(1.0, abs=1e-12)
    assert np.all(w >= -1e-12)
    assert np.all(w <= 1.0 + 1e-12)


def test_windows_length_one() -> None:
    for f in [hann, hamming, blackman, rectangular]:
        w = f(1)
        assert len(w) == 1
        assert w[0] == 1.0


def test_windows_reject_zero_n() -> None:
    for f in [hann, hamming, blackman, rectangular]:
        with pytest.raises(ValueError, match="n"):
            f(0)


def test_rectangular_all_ones() -> None:
    w = rectangular(50)
    np.testing.assert_array_equal(w, np.ones(50))


def test_apply_window() -> None:
    values = np.ones(10)
    w = hann(10)
    result = apply_window(values, w)
    np.testing.assert_allclose(result, w, atol=1e-12)


def test_apply_window_rejects_mismatch() -> None:
    with pytest.raises(ValueError, match="Длины"):
        apply_window(np.ones(10), hann(11))


def test_coherent_gain_rectangular() -> None:
    """Для прямоугольного окна coherent_gain = 1.0."""
    assert coherent_gain(rectangular(100)) == pytest.approx(1.0)


def test_coherent_gain_hann() -> None:
    """Для Hann coherent_gain ≈ 0.5."""
    assert coherent_gain(hann(1000)) == pytest.approx(0.5, abs=1e-3)


def test_hann_reduces_leakage() -> None:
    """
    Окно Hann уменьшает боковые лепестки (leakage) для сигнала не на бине.
    Сравниваем амплитуду на соседнем бине (i+2) относительно пика.
    """
    from harmonic_lab.core.types import TimeSeries
    from harmonic_lab.data_engine.generators import generate_sine
    from harmonic_lab.freq_estimation.fft import amplitude_spectrum

    n = 512
    freq = 0.1  # не на бине (512 * 0.1 = 51.2)
    ts = generate_sine(n=n, amplitude=1.0, frequency=freq)

    # Без окна
    _, amps_rect = amplitude_spectrum(ts.values)
    idx_peak_rect = int(np.argmax(amps_rect))
    ratio_rect = amps_rect[idx_peak_rect + 2] / amps_rect[idx_peak_rect]

    # С окном Hann (компенсируем coherent_gain, чтобы сравнить формы, а не высоты)
    windowed = apply_window(ts.values, hann(n))
    _, amps_hann = amplitude_spectrum(windowed)
    idx_peak_hann = int(np.argmax(amps_hann))
    ratio_hann = amps_hann[idx_peak_hann + 2] / amps_hann[idx_peak_hann]

    # Hann должен дать меньше leakage: соседний бин относительно пика меньше
    assert ratio_hann < ratio_rect
