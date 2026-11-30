"""
Phase Analysis: фаза, скорость, стабильность.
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
from harmonic_lab.phase_analysis.phase import (
    instantaneous_phase,
    phase_velocity,
    phase_stability,
)

st.set_page_config(page_title="Phase Analysis", page_icon="🌀", layout="wide")

st.title("🌀 Phase Analysis")
st.markdown("Мгновенная фаза, фазовая скорость и стабильность.")

# --- Параметры ---
col1, col2, col3 = st.columns(3)
with col1:
    scenario = st.selectbox(
        "Сценарий",
        ["clean_sine", "chirp", "noisy_sine"],
        key="phase_scenario",
    )
with col2:
    n = st.slider("Длина ряда (n)", min_value=256, max_value=2048, value=1024, step=128)
with col3:
    seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1, key="phase_seed")

# --- Генерация ---
ts = generate_scenario(scenario, n=n, seed=seed)

# Частота: для чистой синусоиды берём из meta, для chirp — среднюю
if scenario == "clean_sine" or scenario == "noisy_sine":
    freq = ts.meta.get("frequency", 0.05)
elif scenario == "chirp":
    freq = (ts.meta["f0"] + ts.meta["f1"]) / 2  # средняя частота
else:
    freq = 0.05

# --- Расчёты ---
phase = instantaneous_phase(ts.t, frequency=freq, phase_offset=0.0)
velocity = phase_velocity(ts.t, phase)
stability = phase_stability(phase)

# --- График: сигнал + мгновенная фаза + скорость ---
fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=("Сигнал", "Мгновенная фаза", "Фазовая скорость"),
)

fig.add_trace(
    go.Scatter(x=ts.t, y=ts.values, mode="lines", name="Сигнал",
               line=dict(color="#58a6ff", width=2)),
    row=1, col=1,
)
fig.add_trace(
    go.Scatter(x=ts.t, y=phase, mode="lines", name="Мгновенная фаза",
               line=dict(color="#f0883e", width=2)),
    row=2, col=1,
)
fig.add_trace(
    go.Scatter(x=ts.t[:-1], y=velocity, mode="lines", name="Фазовая скорость",
               line=dict(color="#ff6b6b", width=2)),
    row=3, col=1,
)

fig.update_layout(
    template="plotly_dark",
    height=800,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
fig.update_xaxes(title_text="t", row=3, col=1)
fig.update_yaxes(title_text="value", row=1, col=1)
fig.update_yaxes(title_text="рад", row=2, col=1)
fig.update_yaxes(title_text="рад/шаг", row=3, col=1)
st.plotly_chart(fig, use_container_width=True)

# --- Метрики стабильности ---
st.subheader("Стабильность фазы")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.metric("Circular Std", f"{stability['circular_std']:.4f}")
with col_b:
    st.metric("Resultant Length (R)", f"{stability['resultant_length']:.4f}")
with col_c:
    st.metric("Circular Mean (рад)", f"{stability['circular_mean']:.4f}")

st.markdown(
    """
    **Интерпретация:**
    - **Circular Std ≈ 0, R ≈ 1** — фаза стабильна (синусоида).
    - **Circular Std большое, R ≈ 0** — фаза «плывёт» (chirp).
    """
)

# --- Сырые данные ---
with st.expander("Метаданные сценария"):
    st.json(ts.meta)
