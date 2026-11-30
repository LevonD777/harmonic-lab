"""
Метрики качества прогноза для временных рядов.

Все функции принимают 1D массивы одинаковой длины и возвращают float.
NaN и inf в входах → ValueError (защита от тихих ошибок).
"""
from __future__ import annotations

import numpy as np


def _check_inputs(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Формы не совпадают: {y_true.shape} vs {y_pred.shape}")
    if y_true.ndim != 1:
        raise ValueError(f"Ожидается 1D, получено ndim={y_true.ndim}")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Входные данные содержат NaN или inf")
    if len(y_true) == 0:
        raise ValueError("Пустые массивы")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    _check_inputs(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    _check_inputs(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Symmetric Mean Absolute Percentage Error, в процентах [0, 200].
    Устойчив к нулям, в отличие от классического MAPE.
    """
    _check_inputs(y_true, y_pred)
    denom = np.abs(y_true) + np.abs(y_pred)
    # где оба нуля — ошибки нет
    mask = denom > 1e-12
    if not np.any(mask):
        return 0.0
    return float(100.0 * np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_naive: np.ndarray) -> float:
    """
    Mean Absolute Scaled Error.
    Масштаб — MAE naive-прогноза на обучающей части.
    Если y_naive — константа (нулевая дисперсия), бросает ValueError.
    """
    _check_inputs(y_true, y_pred)
    if len(y_naive) < 2:
        raise ValueError("y_naive должен содержать минимум 2 точки")
    naive_mae = np.mean(np.abs(np.diff(y_naive)))
    if naive_mae < 1e-12:
        raise ValueError("y_naive константен — MASE не определён")
    return float(np.mean(np.abs(y_true - y_pred)) / naive_mae)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Коэффициент детерминации R^2.
    Для константного y_true бросает ValueError.
    """
    _check_inputs(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-12:
        raise ValueError("y_true константен — R^2 не определён")
    return float(1.0 - ss_res / ss_tot)
