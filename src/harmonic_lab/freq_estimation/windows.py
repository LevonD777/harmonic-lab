"""
Оконные функции для спектрального анализа.

Окна уменьшают spectral leakage: если частота сигнала не совпадает с бином FFT,
без окна энергия размазывается по соседним бинам. Окно сглаживает края сигнала
к нулю и сужает главный лепесток.

Все окна возвращают массив длиной n, симметричный относительно центра
(для n > 1). Значения в [0, 1], максимум = 1 в центре.
"""
from __future__ import annotations

import numpy as np


def _check_n(n: int) -> None:
    if n < 1:
        raise ValueError(f"n должен быть >= 1, получено {n}")


def hann(n: int) -> np.ndarray:
    """Окно Ханна: 0.5 * (1 - cos(2*pi*k/(n-1)))."""
    _check_n(n)
    if n == 1:
        return np.array([1.0])
    k = np.arange(n, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * k / (n - 1)))


def hamming(n: int) -> np.ndarray:
    """Окно Хэмминга: 0.54 - 0.46 * cos(2*pi*k/(n-1))."""
    _check_n(n)
    if n == 1:
        return np.array([1.0])
    k = np.arange(n, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * k / (n - 1))


def blackman(n: int) -> np.ndarray:
    """Окно Блэкмана: 0.42 - 0.5*cos(2*pi*k/(n-1)) + 0.08*cos(4*pi*k/(n-1))."""
    _check_n(n)
    if n == 1:
        return np.array([1.0])
    k = np.arange(n, dtype=np.float64)
    w = (
        0.42
        - 0.5 * np.cos(2.0 * np.pi * k / (n - 1))
        + 0.08 * np.cos(4.0 * np.pi * k / (n - 1))
    )
    return w


def rectangular(n: int) -> np.ndarray:
    """Прямоугольное окно: все единицы (эквивалент отсутствия окна)."""
    _check_n(n)
    return np.ones(n, dtype=np.float64)


def apply_window(values: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Умножает сигнал на окно поэлементно."""
    values = np.asarray(values, dtype=np.float64)
    window = np.asarray(window, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"values должен быть 1D, получено ndim={values.ndim}")
    if window.ndim != 1:
        raise ValueError(f"window должен быть 1D, получено ndim={window.ndim}")
    if len(values) != len(window):
        raise ValueError(
            f"Длины не совпадают: len(values)={len(values)}, len(window)={len(window)}"
        )
    if len(values) == 0:
        raise ValueError("пустой вход")
    return values * window


def coherent_gain(window: np.ndarray) -> float:
    """Сумма окна / длина — коэффициент, на который окно уменьшает амплитуду сигнала."""
    window = np.asarray(window, dtype=np.float64)
    if len(window) == 0:
        raise ValueError("пустое окно")
    return float(np.sum(window) / len(window))
