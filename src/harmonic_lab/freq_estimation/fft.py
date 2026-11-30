"""
Спектральный анализ: FFT, односторонний амплитудный спектр, поиск пиков.

Соглашения:
- frequency всегда в cycles/sample, диапазон (0, 0.5) — частота Найквиста.
- dt — шаг времени (по умолчанию 1.0, тогда frequency — cycles/sample).
- Возвращаемые частоты отсортированы по возрастанию.
"""
from __future__ import annotations

import numpy as np

from harmonic_lab.core.types import HarmonicComponent


def compute_fft(
    values: np.ndarray, dt: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Полное FFT (двустороннее). Возвращает (freqs, complex_spectrum).

    freqs — частоты в cycles/sample, диапазон [-0.5/dt, 0.5/dt) или около того,
    в зависимости от чётности n. Для анализа обычно нужен односторонний спектр
    (см. amplitude_spectrum).
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"values должен быть 1D, получено ndim={values.ndim}")
    if len(values) == 0:
        raise ValueError("values пуст")
    if dt <= 0:
        raise ValueError(f"dt должен быть > 0, получено {dt}")

    n = len(values)
    spectrum = np.fft.fft(values)
    freqs = np.fft.fftfreq(n, d=dt)
    return freqs, spectrum


def amplitude_spectrum(
    values: np.ndarray, dt: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Односторонний амплитудный спектр.

    Возвращает (freqs, amplitudes), где freqs >= 0, амплитуды нормированы так,
    что пик чистой синусоиды A*sin(...) даёт amplitude ≈ A (для точной частоты
    на бине; иначе — с утечкой, см. windows).
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"values должен быть 1D, получено ndim={values.ndim}")
    if len(values) == 0:
        raise ValueError("values пуст")
    if dt <= 0:
        raise ValueError(f"dt должен быть > 0, получено {dt}")

    n = len(values)
    spectrum = np.fft.rfft(values)
    freqs = np.fft.rfftfreq(n, d=dt)
    amps = np.abs(spectrum) * 2.0 / n
    amps[0] /= 2.0
    if n % 2 == 0:
        amps[-1] /= 2.0
    return freqs, amps


def find_peaks(
    freqs: np.ndarray,
    amps: np.ndarray,
    top_k: int = 1,
    min_freq: float = 0.0,
    max_freq: float = 0.5,
    min_amplitude: float = 0.0,
) -> list[HarmonicComponent]:
    """
    Находит top_k локальных максимумов амплитудного спектра в диапазоне
    [min_freq, max_freq] с амплитудой >= min_amplitude.

    min_amplitude полезен для отсечения численного шума (например, 1e-16
    на плоском спектре). По умолчанию 0.0 (отсекаются только точные нули).
    """
    if top_k < 1:
        raise ValueError(f"top_k должен быть >= 1, получено {top_k}")
    if len(freqs) != len(amps):
        raise ValueError("freqs и amps разной длины")
    if len(freqs) < 3:
        raise ValueError("нужно минимум 3 точки для поиска пиков")
    if min_amplitude < 0:
        raise ValueError(f"min_amplitude должна быть >= 0, получено {min_amplitude}")

    in_range = (freqs >= min_freq) & (freqs <= max_freq) & (amps >= min_amplitude)
    if not np.any(in_range):
        return []

    local_max = np.zeros_like(amps, dtype=bool)
    for i in range(1, len(amps) - 1):
        if amps[i] > amps[i - 1] and amps[i] > amps[i + 1]:
            local_max[i] = True
    if amps[0] > amps[1]:
        local_max[0] = True
    if amps[-1] > amps[-2]:
        local_max[-1] = True

    candidate_idx = np.where(local_max & in_range)[0]
    if len(candidate_idx) == 0:
        return []

    sorted_idx = candidate_idx[np.argsort(amps[candidate_idx])[::-1]][:top_k]

    return [
        HarmonicComponent(
            amplitude=float(amps[i]),
            frequency=float(freqs[i]),
            phase=0.0,
            label=f"fft_peak_{i}",
        )
        for i in sorted_idx
    ]


def fft_phase_at_freq(
    freqs: np.ndarray,
    spectrum: np.ndarray,
    target_freq: float,
) -> float:
    """Возвращает фазу FFT в ближайшем бине к target_freq."""
    if len(freqs) != len(spectrum):
        raise ValueError("freqs и spectrum разной длины")
    idx = int(np.argmin(np.abs(freqs - target_freq)))
    return float(np.angle(spectrum[idx]))
