"""
Фазовый анализ: мгновенная фаза, разность фаз, фазовая скорость, стабильность.

Терминология:
- phase_offset (начальная фаза): константа φ в A*sin(2πft + φ).
- instantaneous_phase: полная фаза 2πft + φ, растущая со временем.
- phase_velocity: dφ/dt = 2πf для чистой синусоиды (константа),
  для chirp — линейно растёт (это и есть изменение частоты).
- phase_difference: разность двух фаз, нормализованная в (-π, π].
"""
from __future__ import annotations

import numpy as np


def instantaneous_phase(
    t: np.ndarray, frequency: float, phase_offset: float = 0.0
) -> np.ndarray:
    """Мгновенная фаза 2πft + φ (в радианах)."""
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"t должен быть 1D, получено ndim={t.ndim}")
    if not (0.0 < frequency < 0.5):
        raise ValueError(f"frequency должна быть в (0, 0.5), получено {frequency}")
    return 2.0 * np.pi * frequency * t + phase_offset


def phase_difference(phase1: np.ndarray, phase2: np.ndarray) -> np.ndarray:
    """
    Разность фаз phase1 - phase2, нормализованная в (-π, π].

    Поддерживает broadcasting: если phase2 — скаляр или массив длины 1,
    он транслируется на форму phase1.
    """
    phase1 = np.asarray(phase1, dtype=np.float64)
    phase2 = np.asarray(phase2, dtype=np.float64)
    # Трансляция: скаляр или (1,) → форма phase1
    if phase2.ndim == 0 or phase2.size == 1:
        phase2 = np.full_like(phase1, float(phase2.reshape(-1)[0]))
    if phase1.shape != phase2.shape:
        raise ValueError(f"Формы не совпадают: {phase1.shape} vs {phase2.shape}")
    diff = phase1 - phase2
    return (diff + np.pi) % (2.0 * np.pi) - np.pi


def phase_velocity(t: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """
    Скорость изменения фазы dφ/dt.

    Для чистой синусоиды — константа 2πf.
    Для chirp — линейно растёт.
    """
    t = np.asarray(t, dtype=np.float64)
    phase = np.asarray(phase, dtype=np.float64)
    if t.shape != phase.shape:
        raise ValueError(f"Формы не совпадают: {t.shape} vs {phase.shape}")
    if len(t) < 2:
        raise ValueError("нужно минимум 2 точки")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t должен строго возрастать")

    dt = np.diff(t)
    dphi = phase_difference(phase[1:], phase[:-1])
    return dphi / dt


def phase_stability(phase: np.ndarray) -> dict:
    """
    Оценка стабильности фазы во времени через КРУГОВУЮ статистику.

    Возвращает:
    - circular_mean: средняя фаза (через atan2 от mean(exp(iφ))).
    - circular_std: sqrt(-2 ln R), где R = |mean(exp(iφ))|.
        R = 1 → circular_std = 0 (все фазы одинаковы).
        R ≈ 0 → circular_std → ∞ (фазы равномерны по кругу).
    - resultant_length: R (мера концентрации, [0, 1]).

    ВНИМАНИЕ: обычные std и range для фаз НЕ ИСПОЛЬЗУЮТСЯ — они
    некорректны из-за периодичности (0 и 2π — одно и то же).
    """
    phase = np.asarray(phase, dtype=np.float64)
    if len(phase) == 0:
        raise ValueError("пустой массив фаз")
    if phase.ndim != 1:
        raise ValueError(f"phase должен быть 1D, получено ndim={phase.ndim}")
    if len(phase) == 1:
        return {
            "circular_mean": float(phase[0]),
            "circular_std": 0.0,
            "resultant_length": 1.0,
        }

    z = np.exp(1j * phase)
    mean_z = np.mean(z)
    R = float(np.abs(mean_z))
    # Из-за округления R может быть чуть > 1
    R = min(R, 1.0)
    if R > 1e-12:
        circular_std = float(np.sqrt(-2.0 * np.log(R)))
    else:
        circular_std = float("inf")
    circular_mean = float(np.angle(mean_z))

    return {
        "circular_mean": circular_mean,
        "circular_std": circular_std,
        "resultant_length": R,
    }


def estimate_phase_from_signal(
    t: np.ndarray,
    values: np.ndarray,
    frequency: float,
) -> float:
    """Оценивает начальную фазу φ через МНК (fit_linear)."""
    from harmonic_lab.harmonic_models.linear_fit import fit_linear

    t = np.asarray(t, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if t.shape != values.shape:
        raise ValueError(f"t и values разной формы: {t.shape} vs {values.shape}")

    result = fit_linear(
        t=t, values=values, frequencies=[frequency], with_trend=False
    )
    return float(result.params.components[0].phase)
