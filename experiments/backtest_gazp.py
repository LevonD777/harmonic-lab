"""
Бэктест торговой стратегии на Газпроме (GAZP).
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

def main():
    print("Загрузка истории GAZP...")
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
                instrument_id="BBG004730RP0",
                from_=current_from, to=current_to,
                interval=CandleInterval.CANDLE_INTERVAL_DAY
            )
            all_candles.extend(candles.candles)
            current_from = current_to

    dates = [c.time for c in all_candles]
    closes = [float(quotation_to_decimal(c.close)) for c in all_candles]

    t = np.arange(len(closes), dtype=np.float64)
    values = np.array(closes, dtype=np.float64)

    # Train (2 года) и Test (1 год)
    split_idx = int(len(values) * 2 / 3)
    t_train, t_test = t[:split_idx], t[split_idx:]
    v_train, v_test = values[:split_idx], values[split_idx:]

    print(f"Train: {len(t_train)} дней, Test: {len(t_test)} дней.")

    # Обучаем модель на Train
    freq_yearly = 1.0 / 365.0
    mean_price = np.mean(v_train)
    v_train_norm = v_train / mean_price

    result = fit_linear(t_train, v_train_norm, frequencies=[freq_yearly], with_trend=True)
    y_model_norm = evaluate_model(t_test, result.params)
    y_model = y_model_norm * mean_price

    # Стратегия: порог 1%
    threshold = 0.01
    position = 0
    cash = 100000.0
    shares = 0
    commission = 0.0005
    trades = []

    for i in range(len(v_test)):
        price = v_test[i]
        model = y_model[i]
        signal = (price - model) / model

        if signal < -threshold and position == 0:
            shares = cash / (price * (1 + commission))
            cash = 0
            position = 1
            trades.append(("BUY", i, price))
        elif signal > threshold and position == 1:
            cash = shares * price * (1 - commission)
            shares = 0
            position = 0
            trades.append(("SELL", i, price))

    if position == 1:
        cash = shares * v_test[-1] * (1 - commission)

    total_return = (cash - 100000.0) / 100000.0 * 100
    print(f"\nРезультаты бэктеста (порог {threshold*100:.0f}%):")
    print(f"  Сделок: {len(trades)}")
    print(f"  Итоговый капитал: {cash:.2f} руб.")
    print(f"  Доходность: {total_return:.2f}%")

    buy_hold_shares = 100000.0 / (v_test[0] * (1 + commission))
    buy_hold_final = buy_hold_shares * v_test[-1] * (1 - commission)
    buy_hold_return = (buy_hold_final - 100000.0) / 100000.0 * 100
    print(f"  Buy & Hold доходность: {buy_hold_return:.2f}%")

    if total_return > buy_hold_return:
        print("  ВЫВОД: Стратегия ЛУЧШЕ Buy & Hold!")
    else:
        print("  ВЫВОД: Стратегия ХУЖЕ Buy & Hold. Нужна доработка.")

if __name__ == "__main__":
    main()
