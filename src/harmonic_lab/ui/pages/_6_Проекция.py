"""
Phase Projection: экстраполяция с bootstrap CI.
"""
from __future__ import annotations

import sys
from pathlib import Path

_src_dir = Path(__file__).resolve().parent.parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from harmonic_lab.data_engine.generators import generate_scenario
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization
from harmonic_lab.harmonic_models.linear_fit import evaluate_model
from harmonic_lab.projection.project import project_with_uncertainty

st.set_page_config(page_title="Phase Projection", page_icon="🔮", layout="wide")

st.title("🔮 Phase Projection")
st.markdown("Экстраполяция модели с эмпирическим доверительным интервалом (bootstrap).")

# --- Параметры ---
col1, col2, col3 = st.columns(3)
with col1:
    scenario = st.selectbox(
        "Сценарий",
        ["clean_sine", "noisy_sine", "clean_multi_sine"],
        key="proj_scenario",
    )
with col2:
    n = st.slider("Длина ряда (n)", min_value=256, max_value=2048, value=512, step=128)
with col3:
    horizon = st.slider("Горизонт проекции (H)", min_value=10, max_value=500, value=100, step=10)

seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1, key="proj_seed")

# --- Генерация и подгонка ---
ts = generate_scenario(scenario, n=n, seed=seed)

# Подгоняем модель на первых 80% (train)
split_idx = int(0.8 * n)
t_train = ts.t[:split_idx]
values_train = ts.values[:split_idx]

# Определяем k компонент по сценарию
k = 2 if scenario == "clean_multi_sine" else 1

try:
    result = fit_with_fft_initialization(t_train, values_train, n_components=k)
    y_model = evaluate_model(ts.t, result.params)
    # Bootstrap (на train-части)
    result.extra["t_train"] = t_train.copy()
    rng = np.random.default_rng(seed + 10)
    t_future = ts.t[-1] + np.arange(1, horizon + 1, dtype=np.float64)
    proj = project_with_uncertainty(t_future, result, n_bootstrap=50, rng=rng, alpha=0.05)
    error_msg = None
except Exception as e:
    error_msg = f"{type(e).__name__}: {e}"

if error_msg:
    st.error(f"Ошибка: {error_msg}")
else:
    # --- График: train, истина, модель, проекция с CI ---
    fig = go.Figure()

    # Train (реальные данные)
    fig.add_trace(go.Scatter(
        x=ts.t[:split_idx], y=ts.values[:split_idx],
        mode="lines", name="Train (реальные данные)",
        line=dict(color="#58a6ff", width=2),
    ))

    # Test (истинные значения, если есть)
    fig.add_trace(go.Scatter(
        x=ts.t[split_idx:], y=ts.values[split_idx:],
        mode="lines", name="Test (истинные значения)",
        line=dict(color="#3fb950", width=2),
    ))

    # Модель на train
    fig.add_trace(go.Scatter(
        x=t_train, y=y_model[:split_idx],
        mode="lines", name="Модель (на train)",
        line=dict(color="#f0883e", width=2, dash="dash"),
    ))

    # Проекция (mean)
    fig.add_trace(go.Scatter(
        x=t_future, y=proj["mean"],
        mode="lines", name="Проекция (среднее)",
        line=dict(color="#ff6b6b", width=2),
    ))

    # CI (нижняя граница)
    fig.add_trace(go.Scatter(
        x=t_future, y=proj["lower"],
        mode="lines", name="CI (нижний)",
        line=dict(color="#ff6b6b", width=0),
        showlegend=False,
    ))
    # CI (верхняя граница) — заполняем область
    fig.add_trace(go.Scatter(
        x=t_future, y=proj["upper"],
        mode="lines", name="95% CI",
        line=dict(color="#ff6b6b", width=0),
        fill="tonexty",
        fillcolor="rgba(255, 107, 107, 0.2)",
    ))

    fig.update_layout(
        template="plotly_dark",
        height=600,
        title=f"Проекция на горизонт H={horizon}",
        xaxis_title="t",
        yaxis_title="value",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Метрики ---
    st.subheader("Параметры модели")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("RMSE на train", f"{np.sqrt(np.mean((values_train - y_model[:split_idx])**2)):.4e}")
    with col_b:
        st.metric("Частот найдено", f"{len(result.params.components)}")

    # --- Таблица компонент ---
    comp_data = [{
        "Амплитуда": f"{c.amplitude:.4f}",
        "Частота": f"{c.frequency:.6f}",
        "Период": f"{1.0 / c.frequency:.2f}",
        "Фаза": f"{c.phase:.4f}",
    } for c in result.params.components]
    st.dataframe(comp_data, use_container_width=True)

st.markdown(
    """
    **ВАЖНО:** проекция — это **математическое продолжение кривой**, а не предсказание реальности.
    Ошибка растёт с горизонтом (см. раздел Projection в документации).
    """
)
