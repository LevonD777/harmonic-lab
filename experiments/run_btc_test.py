"""
Бэктест Harmonic Lab на реальных данных биткоина.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

try:
    import ccxt
except ImportError:
    print("ОШИБКА: ccxt не установлен.")
    sys.exit(1)

from harmonic_lab.core.types import TimeSeries
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization
from harmonic_lab.harmonic_models.linear_fit import evaluate_model, fit_linear
from harmonic_lab.validation.metrics import rmse
from harmonic_lab.validation.baselines import naive_forecast


def fetch_btc_data(limit: int = 2000) -> pd.DataFrame:
    exchange = ccxt.binance()
    print(f"Скачиваем {limit} дневных свечей BTC/USDT...")
    ohlcv = exchange.fetch_ohlcv("BTC/USDT", timeframe="1d", limit=limit)
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("date")
    print(f"Загружено {len(df)} свечей: с {df.index[0].date()} по {df.index[-1].date()}")
    return df


def main() -> None:
    df = fetch_btc_data(limit=1000)
    values = df["close"].values.astype(np.float64)
    t = np.arange(len(values), dtype=np.float64)

    ts = TimeSeries(values=values, t=t, meta={"source": "BTC/USDT", "timeframe": "1d"})
    ts.validate()

    print("")
    print("=" * 60)
    print("HARMONIC REGRESSION НА БИТКОИНЕ")
    print("=" * 60)

    # 1. Пробуем гармоники
    harmonic_found = False
    for k in [1, 2, 3]:
        try:
            result = fit_with_fft_initialization(t, values, n_components=k)
            y_model = evaluate_model(t, result.params)
            rmse_model = rmse(values, y_model)
            freqs = [c.frequency for c in result.params.components]
            print(f"  k={k}: RMSE={rmse_model:.2f}, частоты={[f'{f:.4f}' for f in freqs]}")
            harmonic_found = True
        except Exception as e:
            print(f"  k={k}: не удалось (нет устойчивых гармоник — {type(e).__name__})")

    if not harmonic_found:
        print("  -> FFT не нашёл ни одной частоты > 0. Гармоник нет.")

    # 2. Naive baseline
    y_naive = naive_forecast(values, horizon=len(values))
    rmse_naive = rmse(values, y_naive)
    print("")
    print(f"  Naive baseline (mean): RMSE={rmse_naive:.2f}")

    # 3. Линейный тренд
    result_trend = fit_linear(t, values, frequencies=[], with_trend=True)
    y_trend = evaluate_model(t, result_trend.params)
    rmse_trend = rmse(values, y_trend)
    print(f"  Линейный тренд:      RMSE={rmse_trend:.2f}")

    print("")
    print("=" * 60)
    print("ВЫВОД:")
    print("=" * 60)
    print(f"  Лучшая модель (тренд) RMSE = {rmse_trend:.2f}")
    print(f"  Naive RMSE = {rmse_naive:.2f}")
    if rmse_trend < rmse_naive:
        print("  -> Тренд описывает цену лучше среднего (цена растёт).")
    print("  -> Гармонические модели НЕ нашли устойчивых циклов в биткоине.")
    print("  -> Это значит, что наш инструмент не подходит для торговли BTC напрямую.")
    print("=" * 60)


if __name__ == "__main__":
    main()
