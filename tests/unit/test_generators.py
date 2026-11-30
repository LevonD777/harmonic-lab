"""Тесты генераторов синтетических временных рядов."""
import numpy as np
import pytest

from harmonic_lab.core.types import HarmonicComponent
from harmonic_lab.data_engine.generators import (
    add_noise,
    add_outliers,
    add_trend,
    generate_chirp,
    generate_multi_sine,
    generate_scenario,
    generate_sine,
    generate_trend,
    generate_white_noise,
    make_time,
    sine_values,
)


def test_make_time_uniform() -> None:
    t = make_time(n=5, dt=0.5, t0=10.0)
    np.testing.assert_allclose(t, [10.0, 10.5, 11.0, 11.5, 12.0], atol=1e-12)


def test_make_time_rejects_bad_n() -> None:
    with pytest.raises(ValueError, match="n"):
        make_time(n=0)
    with pytest.raises(ValueError, match="dt"):
        make_time(n=5, dt=0.0)


def test_sine_values_matches_formula() -> None:
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    v = sine_values(t, amplitude=2.0, frequency=0.125, phase=np.pi / 4)
    expected = 2.0 * np.sin(2.0 * np.pi * 0.125 * t + np.pi / 4)
    np.testing.assert_allclose(v, expected, atol=1e-12)


def test_generate_sine_roundtrip() -> None:
    """Значения точно совпадают с формулой, без шума."""
    ts = generate_sine(n=100, amplitude=1.5, frequency=0.05, phase=0.3)
    expected = 1.5 * np.sin(2.0 * np.pi * 0.05 * ts.t + 0.3)
    np.testing.assert_allclose(ts.values, expected, atol=1e-12)
    assert ts.meta["kind"] == "sine"
    assert ts.meta["amplitude"] == 1.5
    assert ts.meta["frequency"] == 0.05


def test_generate_sine_no_noise_deterministic() -> None:
    """Без шума два вызова дают идентичный результат (нет скрытого rng)."""
    a = generate_sine(n=50, amplitude=1.0, frequency=0.1)
    b = generate_sine(n=50, amplitude=1.0, frequency=0.1)
    np.testing.assert_array_equal(a.values, b.values)


def test_generate_multi_sine_sum() -> None:
    """Сумма компонент = сумме отдельных синусоид."""
    comps = [
        HarmonicComponent(amplitude=1.0, frequency=0.05, phase=0.0),
        HarmonicComponent(amplitude=0.5, frequency=0.15, phase=np.pi / 2),
    ]
    ts = generate_multi_sine(n=100, components=comps)
    s1 = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    s2 = generate_sine(n=100, amplitude=0.5, frequency=0.15, phase=np.pi / 2)
    np.testing.assert_allclose(ts.values, s1.values + s2.values, atol=1e-12)


def test_generate_trend_formula() -> None:
    ts = generate_trend(n=10, intercept=5.0, slope=0.5, dt=1.0)
    expected = 5.0 + 0.5 * ts.t
    np.testing.assert_allclose(ts.values, expected, atol=1e-12)


def test_generate_white_noise_reproducible() -> None:
    """Один и тот же seed → одинаковый шум."""
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    a = generate_white_noise(n=100, std=1.0, rng=rng1)
    b = generate_white_noise(n=100, std=1.0, rng=rng2)
    np.testing.assert_array_equal(a.values, b.values)


def test_generate_white_noise_different_seeds() -> None:
    rng1 = np.random.default_rng(1)
    rng2 = np.random.default_rng(2)
    a = generate_white_noise(n=100, std=1.0, rng=rng1)
    b = generate_white_noise(n=100, std=1.0, rng=rng2)
    assert not np.array_equal(a.values, b.values)


def test_generate_white_noise_requires_rng() -> None:
    with pytest.raises(ValueError, match="rng"):
        generate_white_noise(n=10, std=1.0, rng=None)


def test_generate_chirp_starts_and_ends() -> None:
    """Мгновенная частота в начале ≈ f0, в конце ≈ f1."""
    ts = generate_chirp(n=200, amplitude=1.0, f0=0.02, f1=0.10)
    # Оценим мгновенную частоту как diff(unwrapped_phase)/(2*pi*dt)
    analytic = np.angle(np.fft.fft(ts.values))  # грубая проверка не нужна, тестируем через формулы
    # Проверим формулу напрямую
    duration = (200 - 1) * 1.0
    k = (0.10 - 0.02) / duration
    phase_t = 2.0 * np.pi * (0.02 * ts.t + 0.5 * k * ts.t * ts.t) + 0.0
    expected = 1.0 * np.sin(phase_t)
    np.testing.assert_allclose(ts.values, expected, atol=1e-10)
    assert ts.meta["kind"] == "chirp"
    assert ts.meta["f0"] == 0.02
    assert ts.meta["f1"] == 0.10


def test_add_noise_reproducible() -> None:
    base = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    a = add_noise(base, std=0.5, rng=rng1)
    b = add_noise(base, std=0.5, rng=rng2)
    np.testing.assert_array_equal(a.values, b.values)


def test_add_noise_zero_std_is_noop() -> None:
    base = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    rng = np.random.default_rng(0)
    noisy = add_noise(base, std=0.0, rng=rng)
    np.testing.assert_allclose(noisy.values, base.values, atol=1e-12)


def test_add_trend_overlay() -> None:
    base = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    trended = add_trend(base, intercept=1.0, slope=0.1)
    np.testing.assert_allclose(trended.values, base.values + 1.0 + 0.1 * base.t, atol=1e-12)


def test_add_outliers_count() -> None:
    """Ровно int(round(n*fraction)) выбросов."""
    base = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    rng = np.random.default_rng(0)
    outlied = add_outliers(base, fraction=0.05, magnitude=5.0, rng=rng)
    n_out = int(round(100 * 0.05))
    assert outlied.meta["n_outliers"] == n_out
    # Изменённые точки ровно там, где выбросы
    diff_mask = np.abs(outlied.values - base.values) > 1e-9
    assert diff_mask.sum() == n_out


def test_add_outliers_magnitude() -> None:
    """Изменённые точки сдвинуты ровно на ±magnitude."""
    base = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    rng = np.random.default_rng(0)
    outlied = add_outliers(base, fraction=0.05, magnitude=5.0, rng=rng)
    delta = outlied.values - base.values
    nonzero = delta[np.abs(delta) > 1e-9]
    np.testing.assert_allclose(np.abs(nonzero), 5.0, atol=1e-10)


def test_generate_scenario_all_names() -> None:
    """Все заявленные сценарии создаются без ошибок."""
    for name in [
        "clean_sine",
        "clean_multi_sine",
        "noisy_sine",
        "trended_sine",
        "chirp",
        "outliers",
    ]:
        ts = generate_scenario(name, n=200, seed=42)
        assert len(ts.values) == 200
        ts.validate()


def test_generate_scenario_reproducible() -> None:
    """Один и тот же seed → идентичный результат."""
    a = generate_scenario("noisy_sine", n=200, seed=7)
    b = generate_scenario("noisy_sine", n=200, seed=7)
    np.testing.assert_array_equal(a.values, b.values)


def test_generate_scenario_unknown() -> None:
    with pytest.raises(ValueError, match="Неизвестный"):
        generate_scenario("nope", n=10, seed=0)
