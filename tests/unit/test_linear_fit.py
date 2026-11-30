"""Тесты линейной гармонической регрессии (МНК при известных частотах)."""
import numpy as np
import pytest

from harmonic_lab.core.types import HarmonicComponent, HarmonicModelParams
from harmonic_lab.data_engine.generators import (
    add_noise,
    generate_multi_sine,
    generate_sine,
    generate_trend,
)
from harmonic_lab.harmonic_models.linear_fit import (
    build_design_matrix,
    evaluate_model,
    fit_linear,
)


def test_build_design_matrix_shapes() -> None:
    t = np.linspace(0, 10, 100)
    X, names = build_design_matrix(t, frequencies=[0.05, 0.15], with_trend=True)
    assert X.shape == (100, 6)
    assert len(names) == 6
    assert names[0] == "intercept"
    assert names[1] == "slope"


def test_build_design_matrix_no_trend() -> None:
    t = np.linspace(0, 10, 100)
    X, names = build_design_matrix(t, frequencies=[0.1], with_trend=False)
    assert X.shape == (100, 2)
    assert len(names) == 2


def test_build_design_matrix_rejects_bad_freq() -> None:
    t = np.linspace(0, 10, 100)
    with pytest.raises(ValueError, match="frequency"):
        build_design_matrix(t, frequencies=[0.0], with_trend=True)
    with pytest.raises(ValueError, match="frequency"):
        build_design_matrix(t, frequencies=[0.5], with_trend=True)


def test_fit_linear_exact_no_noise() -> None:
    """
    Без шума МНК восстанавливает точные параметры с точностью 1e-10.
    RSS проверяем с допуском 1e-18: это порядок накопленной ошибки float64
    при n=500 (eps^2 * n ≈ 2e-20...1e-18).
    """
    n = 500
    amp = 1.5
    freq = 0.1
    phase = np.pi / 3
    ts = generate_sine(n=n, amplitude=amp, frequency=freq, phase=phase)
    result = fit_linear(ts.t, ts.values, frequencies=[freq], with_trend=False)

    assert len(result.params.components) == 1
    c = result.params.components[0]
    assert c.frequency == freq
    assert c.amplitude == pytest.approx(amp, abs=1e-10)
    assert c.phase == pytest.approx(phase, abs=1e-10)
    assert result.rss < 1e-18


def test_fit_linear_two_sines() -> None:
    n = 500
    comps = [
        HarmonicComponent(amplitude=1.0, frequency=0.05, phase=0.0),
        HarmonicComponent(amplitude=0.7, frequency=0.15, phase=np.pi / 4),
    ]
    ts = generate_multi_sine(n=n, components=comps)
    result = fit_linear(ts.t, ts.values, frequencies=[0.05, 0.15], with_trend=False)

    assert len(result.params.components) == 2
    amps = sorted(c.amplitude for c in result.params.components)
    phases = sorted(c.phase for c in result.params.components)
    assert amps[0] == pytest.approx(0.7, abs=1e-10)
    assert amps[1] == pytest.approx(1.0, abs=1e-10)
    assert phases[0] == pytest.approx(0.0, abs=1e-10)
    assert phases[1] == pytest.approx(np.pi / 4, abs=1e-10)
    assert result.rss < 1e-18


def test_fit_linear_with_trend() -> None:
    n = 500
    amp = 1.0
    freq = 0.05
    ts = generate_sine(n=n, amplitude=amp, frequency=freq)
    ts_trend = generate_trend(n=n, intercept=2.0, slope=0.1)
    values = ts.values + ts_trend.values
    result = fit_linear(ts.t, values, frequencies=[freq], with_trend=True)

    assert result.params.trend_intercept == pytest.approx(2.0, abs=1e-10)
    assert result.params.trend_slope == pytest.approx(0.1, abs=1e-10)
    assert result.params.components[0].amplitude == pytest.approx(amp, abs=1e-10)
    # RSS: накопленная ошибка float64, допуск 1e-18 (не 1e-20)
    assert result.rss < 1e-18


def test_fit_linear_with_noise_approximates_true() -> None:
    rng = np.random.default_rng(42)
    n = 5000
    true_amp = 2.0
    true_freq = 0.1
    noise_std = 0.1
    ts = generate_sine(n=n, amplitude=true_amp, frequency=true_freq)
    noisy = add_noise(ts, std=noise_std, rng=rng)

    result = fit_linear(noisy.t, noisy.values, frequencies=[true_freq], with_trend=False)
    c = result.params.components[0]
    assert c.amplitude == pytest.approx(true_amp, abs=5 * noise_std / np.sqrt(n))
    expected_rss = n * noise_std ** 2
    assert result.rss == pytest.approx(expected_rss, rel=0.1)


def test_fit_linear_rejects_wrong_freq() -> None:
    n = 1000
    true_freq = 0.1
    ts = generate_sine(n=n, amplitude=1.0, frequency=true_freq)
    result = fit_linear(ts.t, ts.values, frequencies=[0.2], with_trend=False)
    assert result.rss > 0.1


def test_fit_linear_rejects_degenerate_frequencies() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    with pytest.raises(ValueError, match="вырожден"):
        fit_linear(ts.t, ts.values, frequencies=[0.1, 0.1], with_trend=False)


def test_evaluate_model_matches_fit() -> None:
    n = 500
    amp = 1.5
    freq = 0.1
    phase = np.pi / 4
    ts = generate_sine(n=n, amplitude=amp, frequency=freq, phase=phase)
    result = fit_linear(ts.t, ts.values, frequencies=[freq], with_trend=False)
    y_reconstructed = evaluate_model(ts.t, result.params)
    np.testing.assert_allclose(y_reconstructed, ts.values, atol=1e-10)


def test_evaluate_model_with_trend() -> None:
    n = 200
    params = HarmonicModelParams(
        components=[HarmonicComponent(amplitude=1.0, frequency=0.1, phase=0.0)],
        trend_intercept=5.0,
        trend_slope=0.5,
    )
    t = np.linspace(0, 10, 200)
    y = evaluate_model(t, params)
    expected = 5.0 + 0.5 * t + 1.0 * np.sin(2 * np.pi * 0.1 * t + 0.0)
    np.testing.assert_allclose(y, expected, atol=1e-12)


def test_fit_linear_rejects_mismatched_shapes() -> None:
    t = np.linspace(0, 10, 100)
    values = np.ones(99)
    with pytest.raises(ValueError, match="разной формы"):
        fit_linear(t, values, frequencies=[0.1])


def test_fit_linear_rejects_too_few_points() -> None:
    t = np.linspace(0, 1, 3)
    values = np.ones(3)
    with pytest.raises(ValueError, match="недостаточно"):
        fit_linear(t, values, frequencies=[0.1, 0.2, 0.3], with_trend=True)


def test_fit_linear_returns_correct_metadata() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    result = fit_linear(ts.t, ts.values, frequencies=[0.1], with_trend=True)
    assert result.n_obs == n
    assert result.method == "linear_ls"
    assert len(result.residuals) == n
    assert "coefficients" in result.extra
    assert "names" in result.extra
