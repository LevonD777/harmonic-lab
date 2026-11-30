"""
SNR-свип: как качество гармонической регрессии зависит от уровня шума.

Сетка:
- 3 сценария: clean_sine, clean_multi_sine, chirp
- 7 уровней SNR: None (без шума), 20, 10, 5, 0, -5, -10 дБ
- 3 метода: nonlinear_fit, mean_baseline, oracle

Итого: 3 × 7 × 3 = 63 эксперимента.
Результаты: experiments/results/snr_sweep.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from harmonic_lab.experiments.runner import (
    ExperimentConfig,
    run_grid,
    save_results,
    summarize_by,
)


SCENARIOS = ["clean_sine", "clean_multi_sine", "chirp"]
SNR_LEVELS = [None, 20, 10, 5, 0, -5, -10]
METHODS = ["nonlinear_fit", "mean_baseline", "oracle"]
N_COMPONENTS = {"clean_sine": 1, "clean_multi_sine": 2, "chirp": 1}
N = 2048


def main() -> None:
    print("=" * 70)
    print("SNR SWEEP: Harmonic Lab")
    print("=" * 70)
    print(f"Сценарии: {SCENARIOS}")
    print(f"SNR (дБ): {SNR_LEVELS}")
    print(f"Методы:   {METHODS}")
    print(f"n = {N}")
    print(f"Итого: {len(SCENARIOS) * len(SNR_LEVELS) * len(METHODS)} экспериментов")
    print("=" * 70)

    configs = []
    for scenario in SCENARIOS:
        for snr in SNR_LEVELS:
            for method in METHODS:
                configs.append(
                    ExperimentConfig(
                        scenario=scenario,
                        n=N,
                        seed=42,
                        snr_db=snr,
                        method=method,
                        n_components=N_COMPONENTS[scenario],
                    )
                )

    print(f"Запуск {len(configs)} конфигураций...")
    df = run_grid(configs)
    print(f"Готово. Успешных: {(df['status'] == 'ok').sum()} / {len(df)}")
    print()

    out_path = Path(__file__).parent / "results" / "snr_sweep.parquet"
    save_results(df, out_path)
    print(f"Сохранено: {out_path}")

    # Сводная таблица: средний RMSE по (scenario, snr_db, method)
    summary = summarize_by(df, by=["scenario", "snr_db", "method"], metric="rmse")
    print()
    print("=" * 70)
    print("СРЕДНИЙ RMSE ПО (СЦЕНАРИЙ, SNR, МЕТОД):")
    print("=" * 70)
    pivot = summary.pivot_table(
        index=["scenario", "snr_db"],
        columns="method",
        values="mean",
    )
    print(pivot.to_string(float_format=lambda x: f"{x:.4e}"))
    print()

    # Ключевые выводы
    print("=" * 70)
    print("КЛЮЧЕВЫЕ ВЫВОДЫ:")
    print("=" * 70)
    _print_conclusions(df)


def _print_conclusions(df: pd.DataFrame) -> None:
    ok = df[df["status"] == "ok"]
    for scenario in SCENARIOS:
        print(f"\n[{scenario}]")
        sub = ok[ok["scenario"] == scenario]
        for snr in SNR_LEVELS:
            s = sub[sub["snr_db"] == snr] if snr is not None else sub[sub["snr_db"].isna()]
            if len(s) == 0:
                continue
            model_rmse = s[s["method"] == "nonlinear_fit"]["rmse"].mean()
            naive_rmse = s[s["method"] == "mean_baseline"]["rmse"].mean()
            oracle_rmse = s[s["method"] == "oracle"]["rmse"].mean()
            snr_str = "no_noise" if snr is None else f"{snr:+.0f} dB"
            print(f"  SNR={snr_str:>8}: model={model_rmse:.3e}  "
                  f"naive={naive_rmse:.3e}  oracle={oracle_rmse:.3e}  "
                  f"model/oracle={model_rmse/oracle_rmse:.3f}" if oracle_rmse > 0
                  else f"  SNR={snr_str:>8}: model={model_rmse:.3e}  "
                  f"naive={naive_rmse:.3e}  oracle={oracle_rmse:.3e}")


if __name__ == "__main__":
    main()
