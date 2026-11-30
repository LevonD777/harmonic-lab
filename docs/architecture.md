# Архитектура Harmonic Lab

## Структура
src/harmonic_lab/core/ — типы данных (TimeSeries, HarmonicComponent, FitResult).
src/harmonic_lab/data_engine/ — генераторы (sine, multi_sine, trend, noise, chirp, outliers).
src/harmonic_lab/freq_estimation/ — FFT, окна, поиск пиков.
src/harmonic_lab/harmonic_models/ — linear_fit (МНК), nonlinear_fit (Прони+FFT-refine), model_selection (AIC/BIC).
src/harmonic_lab/phase_analysis/ — фаза, скорость, стабильность.
src/harmonic_lab/projection/ — экстраполяция + bootstrap CI.
src/harmonic_lab/validation/ — метрики, baseline'ы, splits.
src/harmonic_lab/experiments/ — Experiment Manager.
src/harmonic_lab/ui/ — Streamlit (позже).
experiments/ — скрипты + результаты (parquet).
tests/ — unit-тесты.
docs/ — документация.

## Модули

### core
TimeSeries: values, t, meta. Валидация: 1D, без NaN, t возрастает.
HarmonicComponent: amplitude, frequency (cycles/sample, 0<f<0.5), phase, label.
HarmonicModelParams: компоненты + тренд.
FitResult: params, residuals, rss, n_obs, method, extra.

### data_engine
Все генераторы принимают rng для воспроизводимости.
generate_scenario(name, n, seed) — именованные сценарии.

### freq_estimation
compute_fft — полное FFT.
amplitude_spectrum — односторонний спектр с нормировкой.
find_peaks — поиск K пиков с min_amplitude.
Окна: hann, hamming, blackman, rectangular.

### harmonic_models
linear_fit — МНК при известных частотах.
nonlinear_fit — гибридный: Прони + FFT-refine (multi-start). Выбирает лучший по RSS.
model_selection — выбор k через AIC/BIC.

### phase_analysis
instantaneous_phase, phase_difference (нормализация в (-pi, pi]), phase_velocity, phase_stability (круговая статистика).
estimate_phase_from_signal — через fit_linear.

### projection
project_model — экстраполяция.
project_with_uncertainty — bootstrap CI.
projection_error_growth — как ошибка растёт с горизонтом.

### validation
metrics — MAE, RMSE, sMAPE, MASE, R2.
baselines — naive, mean, oracle.
splits — chronological, walk-forward.

### experiments
ExperimentConfig — одна конфигурация.
run_single — один прогон, возвращает dict.
run_grid — список -> DataFrame.
save_results / load_results — parquet.
summarize_by — groupby.

## Запуск

Тесты: python -m pytest (НЕ pytest — Windows блокирует .exe).
Эксперименты: python experiments/run_snr_sweep.py.
UI (позже): streamlit run src/harmonic_lab/ui/app.py

## Правила
1. Тесты перед коммитом. Если pytest красный — не коммить.
2. Файлы через _make.py. Out-File -Encoding utf8 добавляет BOM.
3. _make.py в .gitignore.
4. Никаких магических чисел.
5. atol=1e-10 для точных проверок. 1e-20 недостижимо для float64 при n=500.

## Известные ограничения
- chirp — модель не описывает меняющуюся частоту.
- sMAPE взрывается на сигналах с нулями.
- Один seed в экспериментах.
- Гауссов шум.
