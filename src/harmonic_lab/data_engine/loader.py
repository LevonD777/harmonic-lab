"""
Загрузчик реальных данных из CSV.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from harmonic_lab.core.types import TimeSeries


def load_csv(
    path_or_buffer,
    date_col: str | None = None,
    value_col: str = "close",
    time_col: str | None = None,
) -> TimeSeries:
    """
    Загружает временной ряд из CSV и масштабирует время к шагу 1.0.
    """
    df = pd.read_csv(path_or_buffer)

    if value_col not in df.columns:
        raise ValueError(f"Колонка '{value_col}' не найдена. Доступные: {list(df.columns)}")

    # 1. Время
    if date_col is not None and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        # Берем секунды
        t_raw = (df[date_col] - df[date_col].min()).dt.total_seconds().values
    elif time_col is not None and time_col in df.columns:
        t_raw = df[time_col].values.astype(np.float64)
    else:
        t_raw = np.arange(len(df), dtype=np.float64)

    # Масштабируем время: если шаг > 1, делим на медианный шаг
    if len(t_raw) > 1:
        diffs = np.diff(t_raw)
        med_diff = np.median(diffs[diffs > 0]) if np.any(diffs > 0) else 1.0
        if med_diff > 1.0:
            t_raw = t_raw / med_diff
        else:
            t_raw = t_raw # уже 0,1,2...

    values = df[value_col].values.astype(np.float64)

    # Убираем NaN
    mask = np.isfinite(values) & np.isfinite(t_raw)
    t = t_raw[mask]
    values = values[mask]

    if len(values) < 10:
        raise ValueError("Слишком мало данных (меньше 10 точек после очистки).")

    ts = TimeSeries(values=values, t=t, meta={"source": "csv", "file": str(path_or_buffer)})
    ts.validate()
    return ts
