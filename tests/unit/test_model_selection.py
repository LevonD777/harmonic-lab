"""Тесты выбора числа гармоник через AIC/BIC."""
import numpy as np
import pytest

from harmonic_lab.core.types import HarmonicComponent
from harmonic_lab.data_engine.generators import generate_multi_sine, generate_sine
from harmonic_lab.harmonic_models.model_selection import (
    compute_aic,
    compute_bic,
    select_n_components,
)


def test_compute_aic_known_value() -> None:
    aic = compute_aic(rss=1.0, n_obs=100, n_params=2)
    expected = 100 * np.log(1.0 / 100) + 4
    assert aic == pytest.approx(expected)


def test_compute_bic_known_value() -> None:
    bic = compute_bic(rss=1.0, n_obs=100, n_params=2)
    expected = 100 * np.log(1.0 / 100) + 2 * np.log(100)
    assert bic == pytest.approx(expected)


def test_compute_aic_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="Некорректные"):
        compute_aic(rss=0.0, n_obs=100, n_params=2)
    with pytest.raises(ValueError, match="Некорректные"):
        compute_aic(rss=1.0, n_obs=0, n_params=2)


def test_select_one_sine() -> None:
    """На чистой синусоиде AIC выбирает k=1."""
    n = 512
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.125)
    result = select_n_components(ts.t, ts.values, max_k=3, criterion="aic")
    assert len(result.params.components) == 1
    assert result.extra["best_criterion"] == "aic"
    assert "model_selection" in result.extra
    ks = [c["k"] for c in result.extra["model_selection"]]
    assert 1 in ks


def test_select_two_sines() -> None:
    """На двух синусоидах AIC выбирает k=2."""
    n = 1024
    comps = [
        HarmonicComponent(amplitude=1.0, frequency=0.05, phase=0.0),
        HarmonicComponent(amplitude=0.7, frequency=0.15, phase=0.0),
    ]
    ts = generate_multi_sine(n=n, components=comps)
    result = select_n_components(ts.t, ts.values, max_k=4, criterion="aic")
    assert len(result.params.components) == 2


def test_select_bic_can_be_stricter() -> None:
    n = 512
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.125)
    result = select_n_components(ts.t, ts.values, max_k=3, criterion="bic")
    assert len(result.params.components) == 1


def test_select_rejects_bad_max_k() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    with pytest.raises(ValueError, match="max_k"):
        select_n_components(ts.t, ts.values, max_k=0)


def test_select_rejects_bad_criterion() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    with pytest.raises(ValueError, match="criterion"):
        select_n_components(ts.t, ts.values, criterion="xyz")


def test_select_rejects_mismatched_shapes() -> None:
    t = np.linspace(0, 10, 100)
    values = np.ones(99)
    with pytest.raises(ValueError, match="разной формы"):
        select_n_components(t, values)
