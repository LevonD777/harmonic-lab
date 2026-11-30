"""
Разбиение временного ряда на train/test с сохранением хронологии.

- train_test_split_chronological: фиксированный разрез по времени.
- walk_forward_splits: расширяющееся окно для многократной валидации.

ВНИМАНИЕ: случайное перемешивание ЗАПРЕЩЕНО — это создаёт data leakage
(будущее попадает в train и модель "видит" ответы).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from harmonic_lab.core.types import TimeSeries


@dataclass(frozen=True)
class Split:
    """Один разрез временного ряда: индексы train и test."""
    train_start: int
    train_end: int   # exclusive
    test_start: int
    test_end: int    # exclusive

    def __post_init__(self) -> None:
        if self.train_start < 0:
            raise ValueError(f"train_start < 0: {self.train_start}")
        if self.train_end <= self.train_start:
            raise ValueError(f"пустой train: [{self.train_start}, {self.train_end})")
        if self.test_end <= self.test_start:
            raise ValueError(f"пустой test: [{self.test_start}, {self.test_end})")
        if self.test_start < self.train_end:
            raise ValueError(
                f"test начинается раньше конца train: test_start={self.test_start}, "
                f"train_end={self.train_end}. Перемешивание запрещено."
            )


def train_test_split_chronological(ts: TimeSeries, test_fraction: float = 0.2) -> Split:
    """
    Разрезает ряд на train (первые 1-test_fraction) и test (последние test_fraction).
    Бросает ValueError, если test_fraction не в (0, 1) или данных слишком мало.
    """
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(f"test_fraction должен быть в (0, 1), получено {test_fraction}")
    n = len(ts.values)
    if n < 2:
        raise ValueError(f"нужно минимум 2 точки, получено {n}")
    n_test = int(round(n * test_fraction))
    n_test = max(1, min(n - 1, n_test))
    n_train = n - n_test
    return Split(
        train_start=0,
        train_end=n_train,
        test_start=n_train,
        test_end=n,
    )


def walk_forward_splits(
    ts: TimeSeries,
    n_splits: int = 3,
    test_size: int | None = None,
) -> list[Split]:
    """
    Расширяющееся окно: train растёт, test — фиксированный блок после train.

    Пример: n=100, n_splits=3, test_size=20
    - split 1: train[0:40],  test[40:60]
    - split 2: train[0:60],  test[60:80]
    - split 3: train[0:80],  test[80:100]
    """
    if n_splits < 1:
        raise ValueError(f"n_splits должен быть >= 1, получено {n_splits}")
    n = len(ts.values)
    if test_size is None:
        test_size = max(1, n // (n_splits + 1))
    if test_size < 1:
        raise ValueError(f"test_size должен быть >= 1, получено {test_size}")
    if n_splits * test_size >= n:
        raise ValueError(
            f"n_splits*test_size={n_splits * test_size} >= n={n}: недостаточно данных"
        )

    splits: list[Split] = []
    # Сдвигаем окно так, чтобы последний test заканчивался на n
    first_test_start = n - n_splits * test_size
    for i in range(n_splits):
        test_start = first_test_start + i * test_size
        test_end = test_start + test_size
        # train — всё до test_start (расширяющееся окно)
        train_start = 0
        train_end = test_start
        splits.append(
            Split(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return splits


def slice_ts(ts: TimeSeries, split: Split) -> tuple[TimeSeries, TimeSeries]:
    """Возвращает (train_ts, test_ts) — срезы исходного ряда по индексам Split."""
    tr = TimeSeries(
        values=ts.values[split.train_start:split.train_end].copy(),
        t=ts.t[split.train_start:split.train_end].copy(),
        meta=dict(ts.meta),
    )
    te = TimeSeries(
        values=ts.values[split.test_start:split.test_end].copy(),
        t=ts.t[split.test_start:split.test_end].copy(),
        meta=dict(ts.meta),
    )
    return tr, te
