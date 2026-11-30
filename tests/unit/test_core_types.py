"""Тесты базовых типов данных."""
import numpy as np
import pytest

from harmonic_lab.core.types import (
    FitResult,
    HarmonicComponent,
    HarmonicModelParams,
    TimeSeries,
)


def test_timeseries_validate_ok() -> None:
    ts = TimeSeries(
        values=np.array([0.0, 1.0, 0.5]),
        t=np.array([0.0, 1.0, 2.0]),
    )
    ts.validate()


def test_timeseries_validate_rejects_nan() -> None:
    ts = TimeSeries(
        values=np.array([0.0, np.nan, 0.5]),
        t=np.array([0.0, 1.0, 2.0]),
    )
    with pytest.raises(ValueError, match="NaN"):
        ts.validate()


def test_timeseries_validate_rejects_length_mismatch() -> None:
    ts = TimeSeries(
        values=np.array([0.0, 1.0, 0.5]),
        t=np.array([0.0, 1.0]),
    )
    with pytest.raises(ValueError, match="Длины"):
        ts.validate()


def test_timeseries_validate_rejects_non_monotonic_t() -> None:
    ts = TimeSeries(
        values=np.array([0.0, 1.0, 0.5]),
        t=np.array([0.0, 2.0, 1.0]),
    )
    with pytest.raises(ValueError, match="возраст"):
        ts.validate()


def test_harmonic_component_frequency_range() -> None:
    for bad in (0.0, 0.5, -0.1, 0.7):
        with pytest.raises(ValueError, match="frequency"):
            HarmonicComponent(amplitude=1.0, frequency=bad, phase=0.0)


def test_harmonic_component_valid() -> None:
    c = HarmonicComponent(amplitude=2.0, frequency=0.1, phase=np.pi / 4, label="true")
    assert c.amplitude == 2.0
    assert c.frequency == 0.1
    assert c.label == "true"


def test_fit_result_constructs() -> None:
    params = HarmonicModelParams(
        components=[HarmonicComponent(amplitude=1.0, frequency=0.1, phase=0.0)],
        trend_intercept=0.5,
        trend_slope=0.01,
    )
    fr = FitResult(
        params=params,
        residuals=np.array([0.0, 0.1, -0.1]),
        rss=0.02,
        n_obs=3,
        method="linear_ls",
    )
    assert fr.method == "linear_ls"
    assert fr.n_obs == 3
    assert len(fr.params.components) == 1
