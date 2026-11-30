"""
Нелинейная гармоническая регрессия: поиск частот через scipy.optimize.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from harmonic_lab.core.types import FitResult
from harmonic_lab.freq_estimation.fft import amplitude_spectrum, find_peaks
from harmonic_lab.harmonic_models.linear_fit import fit_linear


def _rss_at_frequencies(
    freqs: np.ndarray, t: np.ndarray, values: np.ndarray, with_trend: bool,
) -> float:
    freqs = np.asarray(freqs, dtype=np.float64)
    if np.any(freqs <= 1e-6) or np.any(freqs >= 0.5):
        return 1e12
    freqs_sorted = np.sort(freqs)
    if len(freqs_sorted) > 1 and np.any(np.diff(freqs_sorted) < 1e-6):
        return 1e12
    try:
        result = fit_linear(
            t=t, values=values, frequencies=freqs_sorted, with_trend=with_trend,
        )
        return result.rss
    except ValueError:
        return 1e12


def _remove_trend(
    values: np.ndarray, with_trend: bool
) -> tuple[np.ndarray, float, float]:
    n = len(values)
    if not with_trend:
        return values, 0.0, 0.0
    t_idx = np.arange(n, dtype=np.float64)
    A = np.column_stack([np.ones(n), t_idx])
    coeffs, _res, _rank, _sv = np.linalg.lstsq(A, values, rcond=None)
    intercept, slope = float(coeffs[0]), float(coeffs[1])
    detrended = values - (intercept + slope * t_idx)
    return detrended, intercept, slope


def _prony_frequencies(values: np.ndarray, n_freqs: int) -> np.ndarray:
    n = len(values)
    if 2 * n_freqs >= n:
        raise ValueError(f"нужно n > 2*n_freqs, получено n={n}, n_freqs={n_freqs}")
    m = n - 2 * n_freqs
    H = np.zeros((m, 2 * n_freqs + 1), dtype=np.complex128)
    for i in range(m):
        H[i, :] = values[i : i + 2 * n_freqs + 1]
    _U, _S, Vh = np.linalg.svd(H, full_matrices=False)
    a = Vh[-1, :]
    roots = np.roots(a)
    valid = []
    for r in roots:
        if 1e-12 < abs(r) <= 1.5:
            freq = np.angle(r) / (2.0 * np.pi)
            if 1e-6 < freq < 0.5 - 1e-6:
                valid.append(freq)
    valid = sorted(valid)[:n_freqs]
    return np.array(valid, dtype=np.float64)


def _refine_one_freq(
    t: np.ndarray, values: np.ndarray, init: float, with_trend: bool, tol: float,
) -> float:
    lo = max(1e-6, init * 0.8)
    hi = min(0.5 - 1e-6, init * 1.2)
    if hi <= lo:
        lo, hi = 1e-6, 0.5 - 1e-6

    def f1(f: float) -> float:
        return _rss_at_frequencies(np.array([f]), t, values, with_trend)

    res = minimize_scalar(f1, bounds=(lo, hi), method="bounded", options={"xatol": tol})
    return float(res.x)


def _multi_start_refine(
    t: np.ndarray, values: np.ndarray, init: float, with_trend: bool, tol: float,
    n_starts: int = 3, bin_width: float = 0.002,
) -> list[float]:
    starts = [init + k * bin_width for k in range(-n_starts, n_starts + 1)]
    starts = [max(1e-6, min(0.5 - 1e-6, s)) for s in starts]
    return [_refine_one_freq(t, values, s, with_trend, tol) for s in starts]


def fit_nonlinear(
    t: np.ndarray,
    values: np.ndarray,
    initial_frequencies: Sequence[float],
    with_trend: bool = False,
    method: str = "hybrid",
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> FitResult:
    t = np.asarray(t, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if t.shape != values.shape:
        raise ValueError(f"t и values разной формы: {t.shape} vs {values.shape}")
    if len(initial_frequencies) == 0:
        raise ValueError("initial_frequencies пуст")
    for f in initial_frequencies:
        if not (0.0 < f < 0.5):
            raise ValueError(f"initial_frequency вне (0, 0.5): {f}")

    k = len(initial_frequencies)
    detrended, _icpt, _slope = _remove_trend(values, with_trend)

    prony_result = None
    try:
        prony_freqs = _prony_frequencies(detrended, k)
        if len(prony_freqs) == k:
            prony_result = fit_linear(
                t=t, values=values, frequencies=prony_freqs.tolist(),
                with_trend=with_trend, method_name="prony",
            )
    except (ValueError, np.linalg.LinAlgError):
        pass

    fft_result = None
    try:
        freqs_fft, amps_fft = amplitude_spectrum(detrended)
        peaks = find_peaks(freqs_fft, amps_fft, top_k=k + 3, min_amplitude=1e-3)
        if len(peaks) < k:
            init = np.sort(np.array(initial_frequencies, dtype=np.float64))
        else:
            init = np.sort(np.array([p.frequency for p in peaks[:k]], dtype=np.float64))

        bin_width = 1.0 / max(len(detrended), 1)
        refined = []
        for f0 in init:
            candidates = _multi_start_refine(
                t, values, f0, with_trend, tol, n_starts=3, bin_width=bin_width,
            )
            best_f = min(candidates, key=lambda f: _rss_at_frequencies(
                np.array([f]), t, values, with_trend))
            refined.append(best_f)

        refined = sorted(refined)
        uniq = [refined[0]]
        for f in refined[1:]:
            if f - uniq[-1] > 1e-3:
                uniq.append(f)
        if len(uniq) < k:
            for f in sorted(initial_frequencies):
                if len(uniq) >= k:
                    break
                if not any(abs(f - u) < 1e-3 for u in uniq):
                    uniq.append(f)
        freqs = np.sort(np.array(uniq[:k], dtype=np.float64))

        fft_result = fit_linear(
            t=t, values=values, frequencies=freqs.tolist(),
            with_trend=with_trend, method_name="fft_refine",
        )
    except (ValueError, np.linalg.LinAlgError):
        pass

    candidates = [r for r in [prony_result, fft_result] if r is not None]
    if not candidates:
        raise RuntimeError("ни Прони, ни FFT-refine не сработали")
    best = min(candidates, key=lambda r: r.rss)
    best.extra["method_chosen"] = best.method
    best.extra["initial_frequencies"] = list(initial_frequencies)
    best.extra["all_rss"] = {
        "prony": prony_result.rss if prony_result is not None else None,
        "fft_refine": fft_result.rss if fft_result is not None else None,
    }
    return best


def estimate_frequencies_fft(
    values: np.ndarray, top_k: int = 1, dt: float = 1.0, min_amplitude: float = 0.01,
) -> list[float]:
    freqs, amps = amplitude_spectrum(values, dt=dt)
    # Игнорируем частоты близкие к 0 (DC)
    peaks = find_peaks(freqs, amps, top_k=top_k, min_amplitude=min_amplitude)
    # Фильтруем пики < 1e-6 (DC)
    peaks = [p for p in peaks if p.frequency > 1e-6]
    return [p.frequency for p in peaks]


def fit_with_fft_initialization(
    t: np.ndarray, values: np.ndarray, n_components: int,
    with_trend: bool = False, dt: float = 1.0, min_amplitude: float = 0.01,
) -> FitResult:
    init_freqs = estimate_frequencies_fft(
        values, top_k=n_components, dt=dt, min_amplitude=min_amplitude,
    )
    if len(init_freqs) < n_components:
        raise ValueError(
            f"FFT нашёл только {len(init_freqs)} пиков, запрошено {n_components}"
        )
    return fit_nonlinear(
        t=t, values=values, initial_frequencies=init_freqs, with_trend=with_trend,
    )
