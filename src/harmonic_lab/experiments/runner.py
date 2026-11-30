"""
Experiment Manager: запуск экспериментов по сетке параметров.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from harmonic_lab.data_engine.generators import generate_scenario
from harmonic_lab.harmonic_models.linear_fit import evaluate_model, fit_linear
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization
from harmonic_lab.validation.baselines import mean_forecast, oracle_forecast
from harmonic_lab.validation.metrics import mae, rmse, smape


Method = Literal["linear_fit", "nonlinear_fit", "mean_baseline", "oracle"]


@dataclass(frozen=True)
class ExperimentConfig:
    """Одна конфигурация эксперимента."""
    scenario: str
    n: int = 1024
    seed: int = 42
    snr_db: float | None = None
    method: Method = "nonlinear_fit"
    n_components: int = 1

    def __post_init__(self) -> None:
        if self.n < 10:
            raise ValueError(f"n должен быть >= 10, получено {self.n}")
        if self.n_components < 1:
            raise ValueError(f"n_components должен быть >= 1, получено {self.n_components}")
        if self.snr_db is not None and not np.isfinite(self.snr_db):
            raise ValueError(f"snr_db должен быть конечным или None, получено {self.snr_db}")


def _apply_snr(clean: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Добавляет белый шум с заданным SNR (в дБ)."""
    p_signal = float(np.mean(clean ** 2))
    if p_signal <= 0:
        raise ValueError("сигнал имеет нулевую мощность, SNR не определён")
    p_noise = p_signal / (10.0 ** (snr_db / 10.0))
    std = float(np.sqrt(p_noise))
    return clean + rng.normal(0.0, std, size=len(clean))


def run_single(config: ExperimentConfig) -> dict:
    """
    Запускает один эксперимент, возвращает dict с метриками.
    ВСЁ обёрнуто в try/except: любой сбой → status="error", не падение.
    """
    try:
        ts = generate_scenario(config.scenario, n=config.n, seed=config.seed)
        rng = np.random.default_rng(config.seed + 1)

        values = ts.values.copy()
        if config.snr_db is not None:
            values = _apply_snr(values, config.snr_db, rng)

        y_true = values
        n = len(y_true)

        if config.method == "mean_baseline":
            y_pred = mean_forecast(y_true, horizon=n)
        elif config.method == "oracle":
            y_pred = oracle_forecast(ts.meta, ts.t)
        elif config.method == "linear_fit":
            result = fit_linear(ts.t, y_true, frequencies=[0.05], with_trend=False)
            y_pred = evaluate_model(ts.t, result.params)
        elif config.method == "nonlinear_fit":
            result = fit_with_fft_initialization(
                ts.t, y_true, n_components=config.n_components
            )
            y_pred = evaluate_model(ts.t, result.params)
        else:
            raise ValueError(f"Неизвестный метод: {config.method}")

        return {
            **asdict(config),
            "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
            "smape": smape(y_true, y_pred),
            "status": "ok",
            "error": "",
        }
    except Exception as e:
        return {
            **asdict(config),
            "rmse": float("nan"),
            "mae": float("nan"),
            "smape": float("nan"),
            "status": "error",
            "error": f"{type(e).__name__}: {e}",
        }


def run_grid(configs: list[ExperimentConfig]) -> pd.DataFrame:
    """Прогоняет список конфигураций, возвращает DataFrame."""
    if not configs:
        raise ValueError("configs пуст")
    rows = [run_single(c) for c in configs]
    return pd.DataFrame(rows)


def save_results(df: pd.DataFrame, path: str | Path) -> None:
    """Сохраняет результаты в parquet (или csv)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Неподдерживаемое расширение: {path.suffix}")


def load_results(path: str | Path) -> pd.DataFrame:
    """Загружает результаты из parquet или csv."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    elif path.suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Неподдерживаемое расширение: {path.suffix}")


def summarize_by(df: pd.DataFrame, by: list[str], metric: str = "rmse") -> pd.DataFrame:
    """Сводная таблица: среднее и std метрики по группам."""
    if metric not in df.columns:
        raise ValueError(f"Колонка {metric} не найдена")
    for col in by:
        if col not in df.columns:
            raise ValueError(f"Колонка {col} не найдена")
    return (
        df.groupby(by, dropna=False)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
