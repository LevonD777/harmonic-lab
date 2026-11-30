"""Тесты разбиения временного ряда."""
import numpy as np
import pytest

from harmonic_lab.core.types import TimeSeries
from harmonic_lab.data_engine.generators import generate_sine
from harmonic_lab.validation.splits import (
    Split,
    slice_ts,
    train_test_split_chronological,
    walk_forward_splits,
)


def _make_ts(n: int = 100) -> TimeSeries:
    return generate_sine(n=n, amplitude=1.0, frequency=0.05)


def test_split_rejects_non_chronological() -> None:
    with pytest.raises(ValueError, match="раньше"):
        Split(train_start=0, train_end=50, test_start=40, test_end=60)


def test_split_rejects_empty_train() -> None:
    with pytest.raises(ValueError, match="пустой train"):
        Split(train_start=0, train_end=0, test_start=0, test_end=10)


def test_train_test_split_chronological_default() -> None:
    ts = _make_ts(100)
    s = train_test_split_chronological(ts, test_fraction=0.2)
    assert s.train_start == 0
    assert s.train_end == 80
    assert s.test_start == 80
    assert s.test_end == 100


def test_train_test_split_preserves_order() -> None:
    """Главное свойство: t_test[0] > t_train[-1] (нет перемешивания)."""
    ts = _make_ts(100)
    s = train_test_split_chronological(ts, test_fraction=0.3)
    tr, te = slice_ts(ts, s)
    assert te.t[0] > tr.t[-1]


def test_train_test_split_rejects_bad_fraction() -> None:
    ts = _make_ts(100)
    with pytest.raises(ValueError, match="test_fraction"):
        train_test_split_chronological(ts, test_fraction=0.0)
    with pytest.raises(ValueError, match="test_fraction"):
        train_test_split_chronological(ts, test_fraction=1.0)


def test_walk_forward_splits_count() -> None:
    ts = _make_ts(100)
    splits = walk_forward_splits(ts, n_splits=3, test_size=20)
    assert len(splits) == 3


def test_walk_forward_last_test_ends_at_n() -> None:
    ts = _make_ts(100)
    splits = walk_forward_splits(ts, n_splits=3, test_size=20)
    assert splits[-1].test_end == 100


def test_walk_forward_train_grows() -> None:
    ts = _make_ts(100)
    splits = walk_forward_splits(ts, n_splits=3, test_size=20)
    train_ends = [s.train_end for s in splits]
    assert train_ends == sorted(train_ends)
    assert len(set(train_ends)) == 3  # все разные


def test_walk_forward_no_overlap_between_train_and_test() -> None:
    ts = _make_ts(100)
    for s in walk_forward_splits(ts, n_splits=3, test_size=20):
        assert s.test_start >= s.train_end


def test_walk_forward_rejects_insufficient_data() -> None:
    ts = _make_ts(20)
    with pytest.raises(ValueError, match="недостаточно"):
        walk_forward_splits(ts, n_splits=3, test_size=10)


def test_slice_ts_shapes() -> None:
    ts = _make_ts(100)
    s = train_test_split_chronological(ts, test_fraction=0.2)
    tr, te = slice_ts(ts, s)
    assert len(tr.values) == 80
    assert len(te.values) == 20
