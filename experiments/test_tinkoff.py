"""
Проверка подключения к песочнице Т-Инвестиций (новый SDK t-tech-investments).
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("TINKOFF_TOKEN")
if not TOKEN:
    print("ОШИБКА: токен не найден в файле .env")
    exit(1)

# ВАЖНО: импортируем из t_tech, а не из tinkoff
from t_tech.invest import Client, CandleInterval
from t_tech.invest.constants import INVEST_GRPC_API_SANDBOX
from t_tech.invest.utils import quotation_to_decimal
from datetime import datetime, timedelta

def main():
    print("Подключение к песочнице Т-Инвестиций...")

    # Используем Client с target=INVEST_GRPC_API_SANDBOX для песочницы
    with Client(TOKEN, target=INVEST_GRPC_API_SANDBOX) as client:
        # 1. Получаем список счетов
        accounts = client.users.get_accounts()
        if not accounts.accounts:
            print("Счетов не найдено. Создаем новый счет в песочнице...")
            account = client.sandbox.open_sandbox_account()
            print(f"Создан счет: {account.account_id}")
            account_id = account.account_id
        else:
            account_id = accounts.accounts[0].id
            print(f"Используем существующий счет: {account_id}")

        # 2. Скачиваем свечи по SBER (Сбербанк)
        print("Скачиваем 5 последних дневных свечей по SBER...")

        now = datetime.utcnow()
        from_date = now - timedelta(days=10)

        # В новом SDK используется instrument_id (можно передать FIGI)
        candles = client.market_data.get_candles(
            instrument_id="BBG004730N88",  # FIGI Сбербанка
            from_=from_date,
            to=now,
            interval=CandleInterval.CANDLE_INTERVAL_DAY
        )

        print(f"Получено {len(candles.candles)} свечей:")
        for c in candles.candles[-5:]:
            close_price = quotation_to_decimal(c.close)
            print(f"  {c.time.date()} — Цена закрытия: {close_price:.2f} руб.")

if __name__ == "__main__":
    main()
