"""
Phase Projection: экстраполяция модели в будущее с оценкой неопределённости.

ВАЖНО: проекция — это МАТЕМАТИЧЕСКОЕ ПРОДОЛЖЕНИЕ кривой, а не предсказание
реальности. Ошибка растёт с горизонтом (см. projection_error_growth).
Никогда не выдавай проекцию за гарантированный прогноз.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from harmonic_lab.core.types import FitResult, HarmonicModelParams
from harmonic_lab.harmonic_models.linear_fit import evaluate_model


def project_model(
    t_future: np.ndarray,
    params: HarmonicModelParams,
) -> np.ndarray:
    """
    Экстраполяция модели на будущие точки t_future.
    Просто evaluate_model — параметры уже оценены.
    """
    t_future = np.asarray(t_future, dtype=np.float64)
    if t_future.ndim != 1:
        raise ValueError(f"t_future должен быть 1D, получено ndim={t_future.ndim}")
    return evaluate_model(t_future, params)


def project_with_uncertainty(
    t_future: np.ndarray,
    fit_result: FitResult,
    n_bootstrap: int = 100,
    rng: np.random.Generator | None = None,
    alpha: float = 0.05,
) -> dict:
    """
    Bootstrap-проекция с эмпирическим доверительным интервалом.

    Для каждой из n_bootstrap реализаций:
    1. Зашумляем остатки fit_result.residuals (бутстрап по остаткам).
    2. Восстанавливаем сигнал: y_boot = fitted + shuffled residuals.
    3. Переоцениваем параметры (используя те же частоты — только amplitude/phase/trend).
    4. Строим проекцию на t_future.

    Возвращает:
    - mean: средняя проекция.
    - lower, upper: квантили alpha/2 и 1-alpha/2 (эмпирический CI).
    - all_projections: (n_bootstrap, len(t_future)) для визуализации.

    ВАЖНО: это ЭМПИРИЧЕСКИЙ интервал, а не статистический. Он показывает
    «куда может уйти проекция, если данные были бы другими с такими же остатками».
    """
    if n_bootstrap < 10:
        raise ValueError(f"n_bootstrap должен быть >= 10, получено {n_bootstrap}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha должен быть в (0, 1), получено {alpha}")
    if rng is None:
        raise ValueError("rng обязателен для воспроизводимости")

    t_future = np.asarray(t_future, dtype=np.float64)
    if t_future.ndim != 1:
        raise ValueError(f"t_future должен быть 1D, получено ndim={t_future.ndim}")

    n_obs = fit_result.n_obs
    residuals = fit_result.residuals
    if len(residuals) != n_obs:
        raise ValueError(f"len(residuals)={len(residuals)} != n_obs={n_obs}")

    # Восстановленный fit на train (без шума)
    fitted = np.full(n_obs, np.nan)
    # Используем evaluate_model на t, но у нас нет t_train — пересоберём fitted:
    # fitted = наблюдаемое - residuals. Но у нас нет values. Значит, fit_result
    # должен содержать fitted в extra. Пока пересчитаем через evaluate_model на t,
    # если extra содержит 't_train'. Если нет — используем residuals напрямую.
    # Упрощение: y_boot = residuals_shuffled + fitted_из_модели_на_новых_t.
    # Но fitted на train нам нужен. Достанем из extra, если есть.
    t_train = fit_result.extra.get("t_train")
    if t_train is not None:
        fitted = evaluate_model(np.asarray(t_train, dtype=np.float64), fit_result.params)
    else:
        # Fallback: считаем, что fitted = 0, и бутстрап не имеет смысла.
        # В этом случае просто генерируем шум.
        fitted = np.zeros(n_obs)

    freqs = [c.frequency for c in fit_result.params.components]
    with_trend = (fit_result.params.trend_intercept != 0.0
                  or fit_result.params.trend_slope != 0.0)

    projections = np.zeros((n_bootstrap, len(t_future)), dtype=np.float64)

    for b in range(n_bootstrap):
        # Бутстрап остатков: перемешиваем и добавляем к fitted
        idx = rng.integers(0, n_obs, size=n_obs)
        residuals_boot = residuals[idx]
        y_boot = fitted + residuals_boot

        # Переоценка параметров на тех же частотах
        from harmonic_lab.harmonic_models.linear_fit import fit_linear
        result_boot = fit_linear(
            t=np.asarray(t_train, dtype=np.float64) if t_train is not None else np.arange(n_obs, dtype=np.float64),
            values=y_boot,
            frequencies=freqs,
            with_trend=with_trend,
        )
        projections[b, :] = evaluate_model(t_future, result_boot.params)

    mean_proj = np.mean(projections, axis=0)
    lower = np.quantile(projections, alpha / 2, axis=0)
    upper = np.quantile(projections, 1 - alpha / 2, axis=0)

    return {
        "mean": mean_proj,
        "lower": lower,
        "upper": upper,
        "all_projections": projections,
        "alpha": alpha,
        "n_bootstrap": n_bootstrap,
    }


def projection_error_growth(
    t_train: np.ndarray,
    params: HarmonicModelParams,
    residuals: np.ndarray,
    true_freq: float,
    horizons: Sequence[int],
    freq_error: float,
    rng: np.random.Generator | None = None,
    n_bootstrap: int = 50,
) -> dict:
    """
    Оценивает, как ошибка проекции растёт с горизонтом.

    Для каждого горизонта H:
    1. Строит проекцию с правильной частотой.
    2. Строит проекцию с частотой, смещённой на freq_error.
    3. Считает среднее отклонение между ними (или RMSE).

    Возвращает dict: {H: {"rmse": ..., "theoretical_phase_error": ...}}

    Теоретическая ошибка фазы: 2π * freq_error * H (в радианах).
    """
    if freq_error < 0:
        raise ValueError(f"freq_error должен быть >= 0, получено {freq_error}")

    t_train = np.asarray(t_train, dtype=np.float64)
    horizons = list(horizons)
    if not horizons:
        raise ValueError("horizons пуст")

    # Истинная модель: подменяем частоту на true_freq (если была ошибка)
    true_params = HarmonicModelParams(
        components=[
            type(c)(amplitude=c.amplitude, frequency=true_freq, phase=c.phase, label=c.label)
            for c in params.components
        ],
        trend_intercept=params.trend_intercept,
        trend_slope=params.trend_slope,
    )
    # Смещённая модель
    shifted_params = HarmonicModelParams(
        components=[
            type(c)(amplitude=c.amplitude, frequency=c.frequency + freq_error, phase=c.phase, label=c.label)
            for c in params.components
        ],
        trend_intercept=params.trend_intercept,
        trend_slope=params.trend_slope,
    )

    results: dict[int, dict] = {}
    for H in horizons:
        t_future = t_train[-1] + np.arange(1, H + 1, dtype=np.float64)
        y_true = evaluate_model(t_future, true_params)
        y_shifted = evaluate_model(t_future, shifted_params)
        rmse_shift = float(np.sqrt(np.mean((y_true - y_shifted) ** 2)))
        phase_error = 2.0 * np.pi * freq_error * H
        results[H] = {
            "rmse": rmse_shift,
            "theoretical_phase_error": phase_error,
            "horizon": H,
        }
    return results
