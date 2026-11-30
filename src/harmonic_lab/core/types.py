"""
Базовые типы данных проекта Harmonic Lab.

Соглашения:
- Время t — всегда 1D массив, строго возрастающий.
- Частота frequency — ВСЕГДА в cycles/sample (нормированная), НЕ в радианах.
- Фаза phase — в радианах.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TimeSeries:
    """
    Временной ряд: значения values в моменты времени t.
    """
    values: np.ndarray
    t: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Проверяет корректность ряда. Бросает ValueError при нарушении."""
        if self.values.ndim != 1:
            raise ValueError(f"values должен быть 1D, получено ndim={self.values.ndim}")
        if self.t.ndim != 1:
            raise ValueError(f"t должен быть 1D, получено ndim={self.t.ndim}")
        if len(self.values) != len(self.t):
            raise ValueError(f"Длины не совпадают: len(values)={len(self.values)}, len(t)={len(self.t)}")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("values содержит NaN или inf")
        if not np.all(np.isfinite(self.t)):
            raise ValueError("t содержит NaN или inf")
        if len(self.t) > 1 and not np.all(np.diff(self.t) > 0):
            raise ValueError("t должен строго возрастать")


@dataclass
class HarmonicComponent:
    """
    Одна гармоническая компонента: A * sin(2*pi*frequency*t + phase).
    frequency — в cycles/sample, 0 < frequency < 0.5. НЕ в радианах.
    """
    amplitude: float
    frequency: float
    phase: float
    label: str = ""

    def __post_init__(self) -> None:
        if not (0.0 < self.frequency < 0.5):
            raise ValueError(f"frequency должна быть в (0, 0.5), получено {self.frequency}")
        if self.amplitude < 0:
            raise ValueError(f"amplitude должна быть >= 0, получено {self.amplitude}")


@dataclass
class HarmonicModelParams:
    """Параметры гармонической модели: сумма компонент + линейный тренд."""
    components: list[HarmonicComponent] = field(default_factory=list)
    trend_intercept: float = 0.0
    trend_slope: float = 0.0


@dataclass
class FitResult:
    """Результат подгонки модели: параметры, остатки и метрики качества."""
    params: HarmonicModelParams
    residuals: np.ndarray
    rss: float
    n_obs: int
    method: str
    extra: dict[str, Any] = field(default_factory=dict)
