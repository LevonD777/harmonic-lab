"""
MVP-эксперимент: проверка базового конвейера на синтетике.

Для каждого сценария:
1. Оцениваем частоты через FFT + Прони.
2. Считаем RMSE восстановленного сигнала.
3. Сравниваем с naive (среднее) и oracle (истинные параметры).

Запуск: python experiments/run_mvp_experiment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Добавляем src в путь, чтобы импортировать harmonic_lab
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from harmonic_lab.data_engine.generators import generate_scenario
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization
from harmonic_lab.harmonic_models.linear_fit import evaluate_model
from harmonic_lab.validation.baselines import mean_forecast, oracle_forecast
from harmonic_lab.validation.metrics import rmse


SCENARIOS = [
    ("clean_sine", 1),
    ("clean_multi_sine", 2),
    ("noisy_sine", 1),
]


def run_one(name: str, n_components: int, n: int = 1024, seed: int = 42) -> dict:
    ts = generate_scenario(name, n=n, seed=seed)
    ts.validate()

    # 1. Восстановление через FFT + Прони
    result = fit_with_fft_initialization(
        t=ts.t, values=ts.values, n_components=n_components
    )
    y_model = evaluate_model(ts.t, result.params)
    rmse_model = rmse(ts.values, y_model)

    # 2. Naive baseline (среднее по всему ряду)
    y_naive = mean_forecast(ts.values, horizon=len(ts.values))
    rmse_naive = rmse(ts.values, y_naive)

    # 3. Oracle baseline (истинные параметры)
    try:
        y_oracle = oracle_forecast(ts.meta, ts.t)
        rmse_oracle = rmse(ts.values, y_oracle)
    except ValueError as e:
        rmse_oracle = float("nan")
        print(f"  [oracle недоступен: {e}]")

    return {
        "scenario": name,
        "n": n,
        "n_components": n_components,
        "rmse_naive": rmse_naive,
        "rmse_model": rmse_model,
        "rmse_oracle": rmse_oracle,
        "improvement_vs_naive_pct": 100.0 * (1.0 - rmse_model / rmse_naive),
        "fitted_freqs": [c.frequency for c in result.params.components],
        "true_freqs": _extract_true_freqs(ts.meta),
    }


def _extract_true_freqs(meta: dict) -> list[float]:
    """Достаёт истинные частоты из meta сценария (для сравнения)."""
    kind = meta.get("kind", "")
    if kind == "sine":
        return [meta["frequency"]]
    if kind == "multi_sine":
        return [c["frequency"] for c in meta["components"]]
    # noisy_sine хранит базовый сценарий в base_kind, но частоты — в исходном
    # (add_noise копирует meta, сохраняя amplitude/frequency/phase)
    if "frequency" in meta:
        return [meta["frequency"]]
    return []


def main() -> None:
    print("=" * 90)
    print("MVP EXPERIMENT: Harmonic Lab")
    print("=" * 90)
    print(f"{'Scenario':<20} {'n':>5} {'Naive RMSE':>12} {'Model RMSE':>12} "
          f"{'Oracle RMSE':>13} {'Improve %':>10}")
    print("-" * 90)

    results = []
    for name, k in SCENARIOS:
        try:
            r = run_one(name, k)
            results.append(r)
            oracle_str = f"{r['rmse_oracle']:.3e}" if not np.isnan(r['rmse_oracle']) else "N/A"
            print(f"{name:<20} {r['n']:>5} {r['rmse_naive']:>12.4e} "
                  f"{r['rmse_model']:>12.4e} {oracle_str:>13} "
                  f"{r['improvement_vs_naive_pct']:>9.2f}%")
        except Exception as e:
            print(f"{name:<20} ERROR: {type(e).__name__}: {e}")

    print("-" * 90)

    # Детали по частотам
    print()
    print("FREQUENCY RECOVERY:")
    for r in results:
        if not r["fitted_freqs"]:
            continue
        print(f"  {r['scenario']}:")
        for i, (tf, ff) in enumerate(zip(r["true_freqs"], r["fitted_freqs"])):
            err = abs(tf - ff)
            print(f"    component {i}: true={tf:.6f}, fitted={ff:.6f}, "
                  f"error={err:.3e}")

    print()
    print("=" * 90)
    print("INTERPRETATION:")
    print("  - rmse_model << rmse_naive: модель лучше naive (ожидаемо)")
    print("  - rmse_model ≈ rmse_oracle: модель достигает теоретического максимума")
    print("  - На clean_* Oracle RMSE ~0 (идеально)")
    print("  - На noisy_sine Oracle ≈ std шума (oracle не может убрать шум)")
    print("=" * 90)


if __name__ == "__main__":
    main()
