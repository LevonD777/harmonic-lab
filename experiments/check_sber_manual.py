"""
Проверка Сбербанка на наличие годового цикла (ручное задание частоты).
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

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from harmonic_lab.harmonic_models.linear_fit import fit_linear, evaluate_model
from harmonic_lab.validation.metrics import rmse
from harmonic_lab.validation.baselines import naive_forecast

def main():
    print("Скачиваем историю SBER за 3 года...")

    with Client(TOKEN, target=INVEST_GRPC_API_SANDBOX) as client:
        now = datetime.now(timezone.utc)
        from_date = now - timedelta(days=365 * 3)

        all_candles = []
        current_from = from_date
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

    dates = [c.time for c in all_candles]
    closes = [float(quotation_to_decimal(c.close)) for c in all_candles]

    t = np.arange(len(closes), dtype=np.float64)
    values = np.array(closes, dtype=np.float64)

    mean_price = np.mean(values)
    values_norm = values / mean_price

    print(f"Загружено {len(values)} свечей.")
    print(f"Период: с {dates[0].date()} по {dates[-1].date()}")
    print(f"Средняя цена: {mean_price:.2f} руб.")

    # 1. Годовой цикл: 365 дней. Частота = 1 / 365 = 0.0027397
    freq_yearly = 1.0 / 365.0
    print(f"\nТест 1: Годовой цикл (частота {freq_yearly:.6f}, период 365 дней)")

    try:
        result = fit_linear(t, values_norm, frequencies=[freq_yearly], with_trend=True)
        y_model = evaluate_model(t, result.params)
        rmse_model = rmse(values_norm, y_model)
        print(f"  Амплитуда годового цикла: {result.params.components[0].amplitude:.4f} ({result.params.components[0].amplitude * mean_price:.2f} руб.)")
        print(f"  RMSE модели: {rmse_model:.4f}")
    except Exception as e:
        print(f"  Ошибка: {e}")
        rmse_model = float('nan')

    # 2. Naive baseline
    y_naive = naive_forecast(values_norm, horizon=len(values_norm))
    rmse_naive = rmse(values_norm, y_naive)
    print(f"\nNaive baseline RMSE: {rmse_naive:.4f}")

    if not np.isnan(rmse_model):
        if rmse_model < rmse_naive:
            print(f"  ВЫВОД: Модель с годовым циклом ЛУЧШЕ naive на {(1 - rmse_model/rmse_naive)*100:.1f}%. Цикл ЕСТЬ!")
        else:
            print(f"  ВЫВОД: Модель с годовым циклом ХУЖЕ naive на {(rmse_model/rmse_naive - 1)*100:.1f}%. Годового цикла нет (или он слабый).")

if __name__ == "__main__":
    main()
