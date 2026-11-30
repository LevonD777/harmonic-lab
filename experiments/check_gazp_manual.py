"""
Проверка Газпрома (GAZP) на наличие годового цикла.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
import numpy as np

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
    print("Скачиваем историю GAZP за 3 года...")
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
                instrument_id="BBG004730RP0", # FIGI Газпрома
                from_=current_from, to=current_to,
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

    # Тест на годовой цикл
    freq_yearly = 1.0 / 365.0
    print(f"\nТест: Годовой цикл (частота {freq_yearly:.6f})")

    result = fit_linear(t, values_norm, frequencies=[freq_yearly], with_trend=True)
    y_model = evaluate_model(t, result.params)
    rmse_model = rmse(values_norm, y_model)

    amp = result.params.components[0].amplitude
    print(f"  Амплитуда: {amp:.4f} ({amp * mean_price:.2f} руб.)")
    print(f"  RMSE модели: {rmse_model:.4f}")

    y_naive = naive_forecast(values_norm, horizon=len(values_norm))
    rmse_naive = rmse(values_norm, y_naive)
    print(f"  Naive baseline RMSE: {rmse_naive:.4f}")

    if rmse_model < rmse_naive:
        print(f"  ВЫВОД: Модель ЛУЧШЕ naive на {(1 - rmse_model/rmse_naive)*100:.1f}%. Цикл ЕСТЬ!")
    else:
        print(f"  ВЫВОД: Модель ХУЖЕ naive. Годового цикла нет.")

if __name__ == "__main__":
    main()
