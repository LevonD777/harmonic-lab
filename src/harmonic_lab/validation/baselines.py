"""
Базовые прогнозы (baselines) для сравнения с моделями.

Три baseline:
- naive: последнее значение train → на весь горизонт.
- mean: среднее train → на весь горизонт.
- oracle: истинные параметры из meta генератора (верхняя граница качества).

Oracle применим только к синтетике, где в meta записаны истинные параметры.
"""
from __future__ import annotations

import numpy as np

from harmonic_lab.core.types import TimeSeries


def naive_forecast(y_train: np.ndarray, horizon: int) -> np.ndarray:
    """Прогноз 'завтра = сегодня': последнее значение train на весь горизонт."""
    if len(y_train) == 0:
        raise ValueError("y_train пуст")
    if horizon <= 0:
        raise ValueError(f"horizon должен быть > 0, получено {horizon}")
    return np.full(horizon, float(y_train[-1]), dtype=np.float64)


def mean_forecast(y_train: np.ndarray, horizon: int) -> np.ndarray:
    """Прогноз средним по train на весь горизонт."""
    if len(y_train) == 0:
        raise ValueError("y_train пуст")
    if horizon <= 0:
        raise ValueError(f"horizon должен быть > 0, получено {horizon}")
    return np.full(horizon, float(np.mean(y_train)), dtype=np.float64)


def oracle_forecast(meta: dict, t: np.ndarray) -> np.ndarray:
    """
    Прогноз по истинным параметрам из meta генератора.
    Поддерживает сценарии: sine, multi_sine, chirp + опциональный тренд и шум не моделируется.

    Использует ТОЛЬКО истинные параметры — это верхняя граница качества.
    Для сценариев без аналитической формы (outliers, white_noise) бросает ValueError.
    """
    if not isinstance(meta, dict) or "kind" not in meta:
        raise ValueError("meta должен содержать ключ 'kind'")

    kind = meta["kind"]

    # noisy_sine / trended_sine / outliered_... — восстанавливаем базовый тип
    base_kind = meta.get("base_kind", kind)
    if base_kind in ("sine", "multi_sine", "chirp"):
        kind = base_kind

    values = np.zeros_like(t, dtype=np.float64)

    if kind == "sine":
        a = meta["amplitude"]
        f = meta["frequency"]
        p = meta["phase"]
        values = a * np.sin(2.0 * np.pi * f * t + p)
    elif kind == "multi_sine":
        for c in meta["components"]:
            values += c["amplitude"] * np.sin(
                2.0 * np.pi * c["frequency"] * t + c["phase"]
            )
    elif kind == "chirp":
        a = meta["amplitude"]
        f0 = meta["f0"]
        f1 = meta["f1"]
        p = meta["phase"]
        n = meta["n"]
        dt = meta["dt"]
        duration = (n - 1) * dt
        k = (f1 - f0) / duration
        values = a * np.sin(2.0 * np.pi * (f0 * t + 0.5 * k * t * t) + p)
    elif kind == "trend":
        values = meta["intercept"] + meta["slope"] * t
    elif kind == "white_noise":
        # у белого шума oracle бессмыслен (нет детерминированной структуры)
        raise ValueError("Oracle не определён для white_noise: нет аналитической формы")
    else:
        raise ValueError(f"Oracle не реализован для kind={kind}")

    # Если в meta сохранён тренд — добавляем его
    if "trend_intercept" in meta and "trend_slope" in meta:
        values = values + meta["trend_intercept"] + meta["trend_slope"] * t

    return values


def rmse_oracle_vs_generated(ts: TimeSeries) -> float:
    """
    Внутренняя проверка: oracle, применённый к t самого ряда, должен дать RMSE ≈ 0
    для детерминированных сценариев без шума и выбросов.
    """
    if "noise_std" in ts.meta:
        raise ValueError("Нельзя проверять RMSE oracle на зашумлённом ряду")
    if "outlier_fraction" in ts.meta:
        raise ValueError("Нельзя проверять RMSE oracle на ряду с выбросами")
    y_oracle = oracle_forecast(ts.meta, ts.t)
    return float(np.sqrt(np.mean((ts.values - y_oracle) ** 2)))
