"""
Скачивание истории Сбербанка и проверка на наличие циклов через Harmonic Lab.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import pandas as pd

load_dotenv()
TOKEN = os.getenv("TINKOFF_TOKEN")

from t_tech.invest import Client, CandleInterval
from t_tech.invest.constants import INVEST_GRPC_API_SANDBOX
from t_tech.invest.utils import quotation_to_decimal
from datetime import datetime, timedelta, timezone

# Наш математический модуль
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization
from harmonic_lab.harmonic_models.linear_fit import evaluate_model
from harmonic_lab.validation.metrics import rmse
from harmonic_lab.validation.baselines import naive_forecast

def main():
    print("Скачиваем историю SBER за 3 года...")

    with Client(TOKEN, target=INVEST_GRPC_API_SANDBOX) as client:
        now = datetime.now(timezone.utc)
        from_date = now - timedelta(days=365 * 3)

        # Скачиваем дневные свечи
        all_candles = []
        current_from = from_date

        # API отдает данные частями, поэтому цикл
        while current_from < now:
            current_to = current_from + timedelta(days=365)
            if current_to > now:
                current_to = now

            candles = client.market_data.get_candles(
                instrument_id="BBG004730N88",
                from_=current_from,
                to=current_to,
                interval=CandleInterval.CANDLE_INTERVAL_DAY
            )
            all_candles.extend(candles.candles)
            current_from = current_to

    if not all_candles:
        print("ОШИБКА: свечи не получены.")
        return

    print(f"Загружено {len(all_candles)} свечей.")

    # Превращаем в массивы
    dates = [c.time for c in all_candles]
    closes = [float(quotation_to_decimal(c.close)) for c in all_candles]

    t = np.arange(len(closes), dtype=np.float64)
    values = np.array(closes, dtype=np.float64)

    # Нормализуем данные (убираем масштаб цен для лучшей работы модели)
    mean_price = np.mean(values)
    values_norm = values / mean_price

    print(f"Период: с {dates[0].date()} по {dates[-1].date()}")
    print(f"Средняя цена: {mean_price:.2f} руб.")

    # 1. Прогоняем через нашу модель (ищем 1 гармонику)
    print("Прогоняем через Harmonic Lab (k=1)...")
    try:
        result = fit_with_fft_initialization(t, values_norm, n_components=1)
        y_model = evaluate_model(t, result.params)
        rmse_model = rmse(values_norm, y_model)
        freq = result.params.components[0].frequency
        period_days = 1.0 / freq

        print(f"  Найдена частота: {freq:.6f} (период {period_days:.1f} дней)")
        print(f"  Амплитуда: {result.params.components[0].amplitude:.4f}")
        print(f"  RMSE модели: {rmse_model:.4f}")
    except Exception as e:
        print(f"  Ошибка подгонки: {e}")
        rmse_model = float('nan')

    # 2. Naive baseline
    y_naive = naive_forecast(values_norm, horizon=len(values_norm))
    rmse_naive = rmse(values_norm, y_naive)
    print(f"  Naive baseline RMSE: {rmse_naive:.4f}")

    if not np.isnan(rmse_model):
        if rmse_model < rmse_naive:
            print("  ВЫВОД: Модель ЛУЧШЕ naive baseline. Есть структура!")
        else:
            print("  ВЫВОД: Модель ХУЖЕ naive baseline. Циклов не найдено.")

if __name__ == "__main__":
    main()
