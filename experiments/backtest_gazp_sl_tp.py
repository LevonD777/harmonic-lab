"""
Бэктест Газпрома с тейк-профитом и стоп-лоссом.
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

    closes = [float(quotation_to_decimal(c.close)) for c in all_candles]
    t = np.arange(len(closes), dtype=np.float64)
    values = np.array(closes, dtype=np.float64)

    split_idx = int(len(values) * 2 / 3)
    t_train, t_test = t[:split_idx], t[split_idx:]
    v_train, v_test = values[:split_idx], values[split_idx:]

    freq_yearly = 1.0 / 365.0
    mean_price = np.mean(v_train)
    v_train_norm = v_train / mean_price

    result = fit_linear(t_train, v_train_norm, frequencies=[freq_yearly], with_trend=True)
    y_model_norm = evaluate_model(t_test, result.params)
    y_model = y_model_norm * mean_price

    # Параметры стратегии
    buy_threshold = -0.01    # Покупаем, если цена ниже модели на 1%
    take_profit = 0.02       # Продаем при +2% от входа
    stop_loss = -0.03        # Продаем при -3% от входа

    position = 0
    cash = 100000.0
    shares = 0
    entry_price = 0
    trades = []

    for i in range(len(v_test)):
        price = v_test[i]
        model = y_model[i]
        signal = (price - model) / model

        # Если позиция открыта, проверяем стопы
        if position == 1:
            pnl_pct = (price - entry_price) / entry_price
            if pnl_pct >= take_profit or pnl_pct <= stop_loss:
                cash = shares * price * (1 - 0.0005)
                shares = 0
                position = 0
                trades.append(("SELL_TP_SL", i, price, pnl_pct))
                continue

        # Если позиции нет, ищем вход
        if position == 0 and signal < buy_threshold:
            shares = cash / (price * 1.0005)
            cash = 0
            position = 1
            entry_price = price
            trades.append(("BUY", i, price, 0))

    # Закрываем в конце
    if position == 1:
        cash = shares * v_test[-1] * (1 - 0.0005)
        trades.append(("SELL_END", len(v_test)-1, v_test[-1], (v_test[-1] - entry_price)/entry_price))

    total_return = (cash - 100000.0) / 100000.0 * 100
    print(f"\nРезультаты (TP {take_profit*100:.0f}% / SL {stop_loss*100:.0f}%):")
    print(f"  Сделок: {len(trades)}")
    print(f"  Итоговый капитал: {cash:.2f} руб.")
    print(f"  Доходность: {total_return:.2f}%")

    buy_hold_final = (100000.0 / v_test[0]) * v_test[-1]
    buy_hold_return = (buy_hold_final - 100000.0) / 100000.0 * 100
    print(f"  Buy & Hold: {buy_hold_return:.2f}%")

    for tr in trades:
        print(f"  {tr[0]}: day {tr[1]}, price {tr[2]:.2f}, pnl {tr[3]*100:.1f}%")

if __name__ == "__main__":
    main()
