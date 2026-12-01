# Harmonic Lab v1.0.0

Исследовательская платформа для анализа временных рядов: гармоническая регрессия, спектральный анализ, оценка фаз и математическая проекция.

## Статус
v1.0.0 — первая стабильная версия. Все математические модули готовы, протестированы и собраны в интерактивный Dashboard.

## Что умеет
- Data Engine — генерация синтетических временных рядов с известными истинными параметрами.
- Frequency Estimation — FFT, амплитудный спектр, поиск доминирующих пиков, оконные функции.
- Harmonic Regression — восстановление параметров модели (МНК) и поиск частот (метод Прони + FFT-refine).
- Phase Analysis — мгновенная фаза, фазовая скорость, стабильность.
- Phase Projection — экстраполяция с эмпирическим доверительным интервалом (bootstrap).
- Validation — метрики (RMSE, MAE, sMAPE, MASE, R²), baseline'ы, хронологические splits.
- Experiment Manager — прогон сеток экспериментов, сохранение результатов в parquet.
- Streamlit UI — интерактивный Dashboard с 8 разделами.

## Ключевые результаты
- MVP работает: на синтетических стационарных сигналах гармоническая регрессия достигает теоретического предела (oracle RMSE) при SNR >= 0 дБ.
- Ограничение (честно): на реальных рыночных данных (BTC/USDT) модель не находит устойчивых циклов. Инструмент не предназначен для торговли «из коробки».

## Установка
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .[dev]

## Запуск
Тесты: python -m pytest
Эксперименты: python experiments/run_snr_sweep.py
Dashboard: python -m streamlit run src/harmonic_lab/ui/app.py

## Структура
src/harmonic_lab/ — core, data_engine, freq_estimation, harmonic_models, phase_analysis, projection, validation, experiments, ui
tests/ — 156 unit-тестов
experiments/ — скрипты + результаты (parquet)
docs/ — архитектура и протокол экспериментов

## Лицензия
Proprietary. Все права защищены.
