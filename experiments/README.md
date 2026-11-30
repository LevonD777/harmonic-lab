# Эксперименты Harmonic Lab

## Скрипты
run_mvp_experiment.py — проверка MVP: nonlinear_fit vs naive vs oracle на трёх сценариях.
Запуск: python experiments/run_mvp_experiment.py

run_snr_sweep.py — SNR-свип: 3 сценария x 7 SNR x 3 метода = 63 эксперимента.
Результаты: experiments/results/snr_sweep.parquet.
Запуск: python experiments/run_snr_sweep.py

## Результаты
Все результаты в experiments/results/ (parquet).
Чтение:
import pandas as pd
df = pd.read_parquet("experiments/results/snr_sweep.parquet")

## Добавление эксперимента
1. Создай experiments/run_<name>.py.
2. Используй ExperimentConfig и run_grid из harmonic_lab.experiments.runner.
3. Сохрани через save_results(df, "experiments/results/<name>.parquet").
4. Обнови этот README.

## Воспроизводимость
Все эксперименты: seed=42 (или явный seed).
