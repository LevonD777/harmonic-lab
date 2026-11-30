"""Тесты метрик качества."""
import numpy as np
import pytest

from harmonic_lab.validation.metrics import mae, mase, r2, rmse, smape


def test_mae_zero_for_perfect() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0.0


def test_mae_known_value() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 3.0])
    assert mae(y_true, y_pred) == pytest.approx(1.0 / 3.0)


def test_rmse_known_value() -> None:
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([1.0, 1.0, 1.0])
    assert rmse(y_true, y_pred) == pytest.approx(1.0)


def test_rmse_geq_mae() -> None:
    """Математическое свойство: RMSE >= MAE для любого вектора."""
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=100)
    y_pred = rng.normal(size=100)
    assert rmse(y_true, y_pred) >= mae(y_true, y_pred)


def test_smape_symmetric() -> None:
    """sMAPE симметричен: smape(a,b) == smape(b,a)."""
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.5, 1.8, 3.3])
    assert smape(a, b) == pytest.approx(smape(b, a), rel=1e-12)


def test_smape_zero_for_perfect() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert smape(y, y) == 0.0


def test_smape_handles_zeros() -> None:
    """Классический MAPE взорвался бы на нуле — sMAPE должен вернуть разумное число."""
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([0.0, 0.0, 0.0])
    assert smape(y_true, y_pred) == 0.0
    y_pred2 = np.array([1.0, 0.0, 0.0])
    v = smape(y_true, y_pred2)
    assert 0.0 <= v <= 200.0


def test_mase_perfect_forecast() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_naive = np.array([0.0, 1.0, 2.0])
    assert mase(y_true, y_true, y_naive) == 0.0


def test_mase_raises_on_constant_naive() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_naive = np.array([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="констант"):
        mase(y_true, y_true, y_naive)


def test_r2_perfect() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2(y, y) == pytest.approx(1.0)


def test_r2_worse_than_mean() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([100.0, 100.0, 100.0, 100.0])
    assert r2(y_true, y_pred) < 0.0


def test_r2_raises_on_constant_true() -> None:
    y_true = np.array([5.0, 5.0, 5.0])
    with pytest.raises(ValueError, match="констант"):
        r2(y_true, y_true)


def test_metrics_reject_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="Формы"):
        mae(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))


def test_metrics_reject_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        mae(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_metrics_reject_empty() -> None:
    with pytest.raises(ValueError, match="Пустые"):
        mae(np.array([]), np.array([]))
