"""
Harmonic Regression: интерактивная подгонка гармонической модели.
"""
from __future__ import annotations

import sys
from pathlib import Path

_src_dir = Path(__file__).resolve().parent.parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from harmonic_lab.data_engine.generators import generate_scenario
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization
from harmonic_lab.harmonic_models.linear_fit import evaluate_model
from harmonic_lab.validation.metrics import rmse, mae

st.set_page_config(page_title="Harmonic Regression", page_icon="📈", layout="wide")

st.title("📈 Harmonic Regression")
st.markdown("Восстановление параметров гармонической модели.")

# --- Параметры ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    scenario = st.selectbox(
        "Сценарий (если не загружен CSV)",
        ["clean_sine", "clean_multi_sine", "noisy_sine", "trended_sine"],
        key="harmonic_scenario",
    )
with col2:
    n = st.slider("Длина ряда (n)", min_value=128, max_value=2048, value=1024, step=128)
with col3:
    seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1, key="harmonic_seed")
with col4:
    n_comp = st.number_input("Число гармоник (k)", min_value=1, max_value=5, value=1, step=1)

# --- Данные: из сессии или генератор ---
if "current_ts" in st.session_state:
    ts = st.session_state["current_ts"]
    st.info("Используются данные из загруженного CSV.")
else:
    ts = generate_scenario(scenario, n=n, seed=seed)

# --- Подгонка ---
try:
    result = fit_with_fft_initialization(ts.t, ts.values, n_components=n_comp)
    y_model = evaluate_model(ts.t, result.params)
    residuals = ts.values - y_model
    error_msg = None
except Exception as e:
    result = None
    y_model = None
    residuals = None
    error_msg = f"{type(e).__name__}: {e}"

if error_msg:
    st.error(f"Ошибка подгонки: {error_msg}")
else:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=("Сигнал и модель", "Остатки"),
    )
    fig.add_trace(go.Scatter(x=ts.t, y=ts.values, mode="lines", name="Истинный сигнал",
                             line=dict(color="#58a6ff", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts.t, y=y_model, mode="lines", name="Модель",
                             line=dict(color="#f0883e", width=2, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts.t, y=residuals, mode="lines", name="Остатки",
                             line=dict(color="#ff6b6b", width=1)), row=2, col=1)
    fig.update_layout(template="plotly_dark", height=600,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b, col_c = st.columns(3)
    with col_a: st.metric("RMSE", f"{rmse(ts.values, y_model):.4e}")
    with col_b: st.metric("MAE", f"{mae(ts.values, y_model):.4e}")
    with col_c: st.metric("RSS", f"{result.rss:.2e}")

    st.subheader("Восстановленные параметры")
    params_data = []
    for i, c in enumerate(result.params.components):
        params_data.append({
            "Компонента": i + 1,
            "Амплитуда": f"{c.amplitude:.4f}",
            "Частота": f"{c.frequency:.6f}",
            "Период": f"{1.0 / c.frequency:.2f}" if c.frequency > 0 else "∞",
            "Фаза (рад)": f"{c.phase:.4f}",
        })
    st.dataframe(params_data, use_container_width=True)

    with st.expander("Метаданные"):
        st.json(ts.meta)
