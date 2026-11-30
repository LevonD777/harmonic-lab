"""
Линейная гармоническая регрессия при ИЗВЕСТНЫХ частотах.

Модель:
    X(t) = a0 + b*t + Σ [A_i * sin(2π*f_i*t) + B_i * cos(2π*f_i*t)]

При известных f_i задача ЛИНЕЙНА относительно (a0, b, A_i, B_i).
Решение — обычный МНК через np.linalg.lstsq. Никаких итераций, начальных
приближений и scipy.optimize — это самый надёжный и быстрый метод.

Переход (A, B) → (amplitude, phase):
    A*sin(θ) + B*cos(θ) = R*sin(θ + φ)
    R = sqrt(A² + B²)
    φ = atan2(B, A)

ВНИМАНИЕ: порядок в atan2(B, A), не (A, B). Если перепутать — фаза
будет неверной, и все дальнейшие этапы (Phase Analysis, Projection) дадут мусор.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from harmonic_lab.core.types import (
    FitResult,
    HarmonicComponent,
    HarmonicModelParams,
)


def build_design_matrix(
    t: np.ndarray,
    frequencies: Sequence[float],
    with_trend: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """
    Строит матрицу признаков для МНК.

    Колонки:
    - [1]                если with_trend=True (intercept)
    - [t]                если with_trend=True (slope)
    - [sin(2πf_i t), cos(2πf_i t)]  для каждой частоты

    Возвращает (X, names), где X — (n, k) матрица, names — имена колонок.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"t должен быть 1D, получено ndim={t.ndim}")
    if len(t) == 0:
        raise ValueError("t пуст")

    for f in frequencies:
        if not (0.0 < f < 0.5):
            raise ValueError(f"frequency должна быть в (0, 0.5), получено {f}")

    columns: list[np.ndarray] = []
    names: list[str] = []

    if with_trend:
        columns.append(np.ones_like(t))
        names.append("intercept")
        columns.append(t.copy())
        names.append("slope")

    for i, f in enumerate(frequencies):
        columns.append(np.sin(2.0 * np.pi * f * t))
        names.append(f"sin_{i}_f={f:.6g}")
        columns.append(np.cos(2.0 * np.pi * f * t))
        names.append(f"cos_{i}_f={f:.6g}")

    X = np.column_stack(columns)
    return X, names


def fit_linear(
    t: np.ndarray,
    values: np.ndarray,
    frequencies: Sequence[float],
    with_trend: bool = True,
    method_name: str = "linear_ls",
) -> FitResult:
    """
    МНК-подгонка модели при известных частотах.

    Возвращает FitResult с компонентами (amplitude, phase) и трендом.
    Остатки residuals = values - fitted.
    """
    t = np.asarray(t, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    if t.shape != values.shape:
        raise ValueError(f"t и values разной формы: {t.shape} vs {values.shape}")
    if t.ndim != 1:
        raise ValueError(f"ожидается 1D, получено ndim={t.ndim}")
    if not np.all(np.isfinite(values)):
        raise ValueError("values содержит NaN или inf")
    if not np.all(np.isfinite(t)):
        raise ValueError("t содержит NaN или inf")

    X, names = build_design_matrix(t, frequencies, with_trend=with_trend)
    if X.shape[0] < X.shape[1]:
        raise ValueError(
            f"недостаточно наблюдений: n={X.shape[0]}, k={X.shape[1]}"
        )

    # np.linalg.lstsq решает переопределённую систему (least squares)
    coeffs, _residuals_lstsq, rank, _sv = np.linalg.lstsq(X, values, rcond=None)
    if rank < X.shape[1]:
        # матрица вырождена — частоты линейно зависимы, или мало точек
        raise ValueError(
            f"матрица вырождена: rank={rank}, k={X.shape[1]}. "
            f"Проверь, что частоты различны и точек достаточно."
        )

    fitted = X @ coeffs
    residuals = values - fitted
    rss = float(np.sum(residuals ** 2))

    # Разбираем коэффициенты обратно
    idx = 0
    trend_intercept = 0.0
    trend_slope = 0.0
    if with_trend:
        trend_intercept = float(coeffs[0])
        trend_slope = float(coeffs[1])
        idx = 2

    components: list[HarmonicComponent] = []
    for f in frequencies:
        A = float(coeffs[idx])
        B = float(coeffs[idx + 1])
        idx += 2
        R = float(np.hypot(A, B))
        phi = float(np.arctan2(B, A))
        components.append(
            HarmonicComponent(
                amplitude=R,
                frequency=float(f),
                phase=phi,
                label=f"fitted_f={f:.6g}",
            )
        )

    params = HarmonicModelParams(
        components=components,
        trend_intercept=trend_intercept,
        trend_slope=trend_slope,
    )

    return FitResult(
        params=params,
        residuals=residuals,
        rss=rss,
        n_obs=len(values),
        method=method_name,
        extra={"coefficients": coeffs.tolist(), "names": names},
    )


def evaluate_model(t: np.ndarray, params: HarmonicModelParams) -> np.ndarray:
    """
    Вычисляет значения модели в точках t по заданным параметрам.
    Используется для проверки и для прогноза (projection).
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"t должен быть 1D, получено ndim={t.ndim}")

    values = np.zeros_like(t)
    values += params.trend_intercept + params.trend_slope * t
    for c in params.components:
        values += c.amplitude * np.sin(2.0 * np.pi * c.frequency * t + c.phase)
    return values
