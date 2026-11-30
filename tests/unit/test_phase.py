"""Тесты фазового анализа."""
import numpy as np
import pytest

from harmonic_lab.data_engine.generators import (
    add_noise,
    generate_chirp,
    generate_sine,
)
from harmonic_lab.phase_analysis.phase import (
    estimate_phase_from_signal,
    instantaneous_phase,
    phase_difference,
    phase_stability,
    phase_velocity,
)


def test_instantaneous_phase_matches_formula() -> None:
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    phase = instantaneous_phase(t, frequency=0.125, phase_offset=np.pi / 4)
    expected = 2.0 * np.pi * 0.125 * t + np.pi / 4
    np.testing.assert_allclose(phase, expected, atol=1e-12)


def test_instantaneous_phase_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="1D"):
        instantaneous_phase(np.zeros((3, 3)), frequency=0.1)
    with pytest.raises(ValueError, match="frequency"):
        instantaneous_phase(np.arange(10.0), frequency=0.0)
    with pytest.raises(ValueError, match="frequency"):
        instantaneous_phase(np.arange(10.0), frequency=0.6)


def test_phase_difference_simple() -> None:
    p1 = np.array([np.pi / 2])
    p2 = np.array([np.pi / 4])
    diff = phase_difference(p1, p2)
    assert diff[0] == pytest.approx(np.pi / 4, abs=1e-12)


def test_phase_difference_normalizes() -> None:
    p1 = np.array([np.pi])
    p2 = np.array([-np.pi / 4])
    diff = phase_difference(p1, p2)
    assert diff[0] == pytest.approx(-3 * np.pi / 4, abs=1e-12)


def test_phase_difference_range() -> None:
    rng = np.random.default_rng(0)
    p1 = rng.uniform(-10 * np.pi, 10 * np.pi, size=100)
    p2 = rng.uniform(-10 * np.pi, 10 * np.pi, size=100)
    diff = phase_difference(p1, p2)
    assert np.all(diff > -np.pi - 1e-12)
    assert np.all(diff <= np.pi + 1e-12)


def test_phase_difference_broadcasts_scalar() -> None:
    """Скаляр транслируется на массив."""
    p1 = np.array([0.0, np.pi / 2, np.pi])
    diff = phase_difference(p1, np.pi / 4)
    assert diff.shape == (3,)


def test_phase_velocity_sine_is_constant() -> None:
    t = np.linspace(0, 10, 200)
    freq = 0.1
    phase = instantaneous_phase(t, freq)
    velocity = phase_velocity(t, phase)
    expected = 2.0 * np.pi * freq
    np.testing.assert_allclose(velocity, expected, atol=1e-10)


def test_phase_velocity_chirp_increases() -> None:
    """
    Для chirp мгновенная частота растёт → phase_velocity растёт.
    Проверяем средние на первом и последнем квартилях с учётом линейного роста.
    """
    n = 500
    ts = generate_chirp(n=n, amplitude=1.0, f0=0.02, f1=0.10)
    duration = (n - 1) * 1.0
    k = (0.10 - 0.02) / duration
    true_phase = 2.0 * np.pi * (0.02 * ts.t + 0.5 * k * ts.t * ts.t)
    velocity = phase_velocity(ts.t, true_phase)

    first_quarter = np.mean(velocity[: len(velocity) // 4])
    last_quarter = np.mean(velocity[-len(velocity) // 4 :])
    # Скорость растёт
    assert last_quarter > first_quarter
    # На первом квартиле средняя частота = (f0 + f(0.25*duration)) / 2
    f_mid_first = 0.02 + (0.10 - 0.02) * 0.125 / 2  # ≈ 0.03
    f_mid_last = 0.02 + (0.10 - 0.02) * 0.875  # ≈ 0.09
    assert first_quarter == pytest.approx(2 * np.pi * f_mid_first, abs=0.05)
    assert last_quarter == pytest.approx(2 * np.pi * f_mid_last, abs=0.05)


def test_phase_stability_stable_sine() -> None:
    """Константная фаза → circular_std ≈ 0, resultant_length ≈ 1."""
    phase = np.full(500, np.pi / 3)
    stability = phase_stability(phase)
    assert stability["circular_std"] < 1e-10
    assert stability["resultant_length"] == pytest.approx(1.0, abs=1e-10)
    assert stability["circular_mean"] == pytest.approx(np.pi / 3, abs=1e-10)


def test_phase_stability_unstable() -> None:
    """Равномерно распределённые фазы → resultant_length ≈ 0."""
    phase = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    stability = phase_stability(phase)
    assert stability["resultant_length"] < 0.01
    assert stability["circular_std"] > 1.0


def test_phase_stability_single_point() -> None:
    stability = phase_stability(np.array([np.pi / 4]))
    assert stability["circular_std"] == 0.0
    assert stability["resultant_length"] == 1.0
    assert stability["circular_mean"] == pytest.approx(np.pi / 4)


def test_estimate_phase_from_signal_exact() -> None:
    n = 500
    true_amp = 1.5
    true_freq = 0.1
    true_phase = np.pi / 3
    ts = generate_sine(n=n, amplitude=true_amp, frequency=true_freq, phase=true_phase)
    estimated = estimate_phase_from_signal(ts.t, ts.values, frequency=true_freq)
    assert estimated == pytest.approx(true_phase, abs=1e-10)


def test_estimate_phase_from_signal_with_noise() -> None:
    rng = np.random.default_rng(42)
    n = 2000
    true_phase = np.pi / 4
    true_freq = 0.1
    ts = generate_sine(n=n, amplitude=1.0, frequency=true_freq, phase=true_phase)
    noisy = add_noise(ts, std=0.1, rng=rng)
    estimated = estimate_phase_from_signal(noisy.t, noisy.values, frequency=true_freq)
    assert estimated == pytest.approx(true_phase, abs=0.05)


def test_phase_velocity_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="Формы"):
        phase_velocity(np.arange(10.0), np.arange(9.0))
    with pytest.raises(ValueError, match="2 точки"):
        phase_velocity(np.array([1.0]), np.array([0.0]))
