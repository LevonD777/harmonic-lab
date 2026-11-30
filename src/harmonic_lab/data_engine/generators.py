"""
Генераторы синтетических временных рядов с известными истинными параметрами.

Все функции принимают rng: np.random.Generator для воспроизводимости.
Возвращают TimeSeries, в meta которого записаны истинные параметры.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Sequence

import numpy as np

from harmonic_lab.core.types import HarmonicComponent, TimeSeries


def make_time(n: int, dt: float = 1.0, t0: float = 0.0) -> np.ndarray:
    """Равномерная сетка времени: t0, t0+dt, ..., t0+(n-1)*dt."""
    if n <= 0:
        raise ValueError(f"n должно быть > 0, получено {n}")
    if dt <= 0:
        raise ValueError(f"dt должно быть > 0, получено {dt}")
    return t0 + np.arange(n, dtype=np.float64) * dt


def sine_values(t: np.ndarray, amplitude: float, frequency: float, phase: float = 0.0) -> np.ndarray:
    """A * sin(2*pi*f*t + phase). frequency в cycles/sample."""
    return amplitude * np.sin(2.0 * np.pi * frequency * t + phase)


def generate_sine(
    n: int,
    amplitude: float,
    frequency: float,
    phase: float = 0.0,
    dt: float = 1.0,
    t0: float = 0.0,
) -> TimeSeries:
    """Чистая синусоида без шума."""
    t = make_time(n, dt=dt, t0=t0)
    values = sine_values(t, amplitude, frequency, phase)
    meta = {
        "kind": "sine",
        "amplitude": amplitude,
        "frequency": frequency,
        "phase": phase,
        "n": n,
        "dt": dt,
        "t0": t0,
    }
    return TimeSeries(values=values, t=t, meta=meta)


def generate_multi_sine(
    n: int,
    components: Sequence[HarmonicComponent],
    dt: float = 1.0,
    t0: float = 0.0,
) -> TimeSeries:
    """Сумма нескольких гармоник без тренда и шума."""
    t = make_time(n, dt=dt, t0=t0)
    values = np.zeros_like(t)
    for c in components:
        values += sine_values(t, c.amplitude, c.frequency, c.phase)
    meta = {
        "kind": "multi_sine",
        "components": [asdict(c) for c in components],
        "n": n,
        "dt": dt,
        "t0": t0,
    }
    return TimeSeries(values=values, t=t, meta=meta)


def generate_trend(
    n: int,
    intercept: float = 0.0,
    slope: float = 1.0,
    dt: float = 1.0,
    t0: float = 0.0,
) -> TimeSeries:
    """Линейный тренд: intercept + slope * t."""
    t = make_time(n, dt=dt, t0=t0)
    values = intercept + slope * t
    meta = {
        "kind": "trend",
        "intercept": intercept,
        "slope": slope,
        "n": n,
        "dt": dt,
        "t0": t0,
    }
    return TimeSeries(values=values, t=t, meta=meta)


def generate_white_noise(
    n: int,
    std: float = 1.0,
    mean: float = 0.0,
    rng: np.random.Generator | None = None,
    dt: float = 1.0,
    t0: float = 0.0,
) -> TimeSeries:
    """Белый гауссов шум с заданными mean и std."""
    if rng is None:
        raise ValueError("rng обязателен: передай np.random.default_rng(seed)")
    if std < 0:
        raise ValueError(f"std должна быть >= 0, получено {std}")
    t = make_time(n, dt=dt, t0=t0)
    values = rng.normal(loc=mean, scale=std, size=n)
    meta = {
        "kind": "white_noise",
        "mean": mean,
        "std": std,
        "n": n,
        "dt": dt,
        "t0": t0,
    }
    return TimeSeries(values=values, t=t, meta=meta)


def generate_chirp(
    n: int,
    amplitude: float,
    f0: float,
    f1: float,
    phase: float = 0.0,
    dt: float = 1.0,
    t0: float = 0.0,
) -> TimeSeries:
    """Линейный chirp: мгновенная частота меняется от f0 до f1 за время (n-1)*dt."""
    if not (0.0 < f0 < 0.5):
        raise ValueError(f"f0 должна быть в (0, 0.5), получено {f0}")
    if not (0.0 < f1 < 0.5):
        raise ValueError(f"f1 должна быть в (0, 0.5), получено {f1}")
    t = make_time(n, dt=dt, t0=t0)
    duration = (n - 1) * dt
    if duration <= 0:
        raise ValueError("n должно быть >= 2 для chirp")
    # фаза(t) = 2*pi*(f0*t + (f1-f0)/(2*duration)*t^2) + phase
    k = (f1 - f0) / duration
    phase_t = 2.0 * np.pi * (f0 * t + 0.5 * k * t * t) + phase
    values = amplitude * np.sin(phase_t)
    meta = {
        "kind": "chirp",
        "amplitude": amplitude,
        "f0": f0,
        "f1": f1,
        "phase": phase,
        "n": n,
        "dt": dt,
        "t0": t0,
    }
    return TimeSeries(values=values, t=t, meta=meta)


def add_noise(
    ts: TimeSeries,
    std: float,
    rng: np.random.Generator | None = None,
) -> TimeSeries:
    """Добавляет белый гауссов шум к существующему ряду. Возвращает новый TimeSeries."""
    if rng is None:
        raise ValueError("rng обязателен")
    if std < 0:
        raise ValueError(f"std должна быть >= 0, получено {std}")
    noise = rng.normal(loc=0.0, scale=std, size=len(ts.values))
    new_values = ts.values + noise
    new_meta = dict(ts.meta)
    new_meta["noise_std"] = std
    new_meta["base_kind"] = ts.meta.get("kind", "unknown")
    new_meta["kind"] = "noisy_" + new_meta["base_kind"]
    return TimeSeries(values=new_values, t=ts.t.copy(), meta=new_meta)


def add_trend(
    ts: TimeSeries,
    intercept: float = 0.0,
    slope: float = 1.0,
) -> TimeSeries:
    """Добавляет линейный тренд к ряду."""
    trend = intercept + slope * ts.t
    new_values = ts.values + trend
    new_meta = dict(ts.meta)
    new_meta["trend_intercept"] = intercept
    new_meta["trend_slope"] = slope
    new_meta["base_kind"] = ts.meta.get("kind", "unknown")
    new_meta["kind"] = "trended_" + new_meta["base_kind"]
    return TimeSeries(values=new_values, t=ts.t.copy(), meta=new_meta)


def add_outliers(
    ts: TimeSeries,
    fraction: float,
    magnitude: float,
    rng: np.random.Generator | None = None,
) -> TimeSeries:
    """Заменяет долю fraction случайных точек на выбросы magnitude * sign."""
    if rng is None:
        raise ValueError("rng обязателен")
    if not (0.0 <= fraction < 1.0):
        raise ValueError(f"fraction должна быть в [0, 1), получено {fraction}")
    n = len(ts.values)
    n_outliers = int(round(n * fraction))
    new_values = ts.values.copy()
    if n_outliers > 0:
        idx = rng.choice(n, size=n_outliers, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_outliers)
        new_values[idx] = new_values[idx] + magnitude * signs
    new_meta = dict(ts.meta)
    new_meta["outlier_fraction"] = fraction
    new_meta["outlier_magnitude"] = magnitude
    new_meta["n_outliers"] = n_outliers
    new_meta["base_kind"] = ts.meta.get("kind", "unknown")
    new_meta["kind"] = "outliered_" + new_meta["base_kind"]
    return TimeSeries(values=new_values, t=ts.t.copy(), meta=new_meta)


def generate_scenario(name: str, n: int = 512, seed: int = 0) -> TimeSeries:
    """Именованные сценарии с фиксированным seed для воспроизводимых экспериментов."""
    rng = np.random.default_rng(seed)

    if name == "clean_sine":
        return generate_sine(n=n, amplitude=1.0, frequency=0.05, phase=0.0)

    if name == "clean_multi_sine":
        comps = [
            HarmonicComponent(amplitude=1.0, frequency=0.05, phase=0.0),
            HarmonicComponent(amplitude=0.5, frequency=0.12, phase=np.pi / 3),
        ]
        return generate_multi_sine(n=n, components=comps)

    if name == "noisy_sine":
        base = generate_sine(n=n, amplitude=1.0, frequency=0.05, phase=0.0)
        return add_noise(base, std=0.3, rng=rng)

    if name == "trended_sine":
        base = generate_sine(n=n, amplitude=1.0, frequency=0.05, phase=0.0)
        return add_trend(base, intercept=0.0, slope=0.01)

    if name == "chirp":
        return generate_chirp(n=n, amplitude=1.0, f0=0.02, f1=0.10)

    if name == "outliers":
        base = generate_sine(n=n, amplitude=1.0, frequency=0.05, phase=0.0)
        return add_outliers(base, fraction=0.02, magnitude=5.0, rng=rng)

    raise ValueError(f"Неизвестный сценарий: {name}")
