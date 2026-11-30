"""
Выбор числа гармоник через информационные критерии (AIC, BIC).

Проблема: если взять слишком много гармоник, модель начнёт описывать шум
(переобучение). Если слишком мало — недоописание сигнала.

AIC = n * ln(RSS/n) + 2*k, где k — число параметров.
BIC = n * ln(RSS/n) + k * ln(n).

Меньше — лучше. Мы выбираем k с минимальным AIC.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from harmonic_lab.core.types import FitResult
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization


def compute_aic(rss: float, n_obs: int, n_params: int) -> float:
    """Akaike Information Criterion."""
    if rss <= 0 or n_obs <= 0:
        raise ValueError(f"Некорректные аргументы: rss={rss}, n_obs={n_obs}")
    return float(n_obs * np.log(rss / n_obs) + 2 * n_params)


def compute_bic(rss: float, n_obs: int, n_params: int) -> float:
    """Bayesian Information Criterion."""
    if rss <= 0 or n_obs <= 0:
        raise ValueError(f"Некорректные аргументы: rss={rss}, n_obs={n_obs}")
    return float(n_obs * np.log(rss / n_obs) + n_params * np.log(n_obs))


def _n_params(n_components: int, with_trend: bool) -> int:
    """Число свободных параметров: 2 на компоненту + (2 если тренд)."""
    return 2 * n_components + (2 if with_trend else 0)


def select_n_components(
    t: np.ndarray,
    values: np.ndarray,
    max_k: int = 5,
    with_trend: bool = False,
    criterion: Literal["aic", "bic"] = "aic",
    dt: float = 1.0,
) -> FitResult:
    """
    Подбирает оптимальное число гармоник k от 1 до max_k.

    Для каждого k:
    1. FFT находит k пиков.
    2. fit_nonlinear уточняет частоты.
    3. Считаем AIC или BIC.
    Возвращает лучший FitResult (с минимальным критерием).

    Дополнительно возвращает метаданные в extra['model_selection']:
    список словарей {k, rss, aic, bic, n_params}.
    """
    if max_k < 1:
        raise ValueError(f"max_k должен быть >= 1, получено {max_k}")
    if criterion not in ("aic", "bic"):
        raise ValueError(f"criterion должен быть 'aic' или 'bic', получено {criterion}")
    t = np.asarray(t, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if t.shape != values.shape:
        raise ValueError(f"t и values разной формы: {t.shape} vs {values.shape}")

    n = len(values)
    candidates: list[dict] = []
    best_result: FitResult | None = None
    best_score = np.inf

    for k in range(1, max_k + 1):
        try:
            result = fit_with_fft_initialization(
                t=t, values=values, n_components=k, with_trend=with_trend, dt=dt
            )
        except (ValueError, RuntimeError):
            continue

        # Если RSS == 0 (идеальная подгонка), AIC → -inf. Заменяем на маленькое число.
        rss_safe = max(result.rss, 1e-300)
        n_params = _n_params(k, with_trend)
        aic = compute_aic(rss_safe, n, n_params)
        bic = compute_bic(rss_safe, n, n_params)
        score = aic if criterion == "aic" else bic

        candidates.append({"k": k, "rss": result.rss, "aic": aic, "bic": bic,
                           "n_params": n_params, "score": score})

        if score < best_score:
            best_score = score
            best_result = result

    if best_result is None:
        raise RuntimeError("ни один вариант не подошёл, проверь данные")

    best_result.extra["model_selection"] = candidates
    best_result.extra["best_criterion"] = criterion
    best_result.extra["best_score"] = best_score
    return best_result
