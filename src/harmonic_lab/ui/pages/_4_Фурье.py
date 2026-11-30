"""
Fourier Analysis: спектральный анализ и поиск доминирующих частот.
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
from harmonic_lab.freq_estimation.fft import amplitude_spectrum, find_peaks

st.set_page_config(page_title="Fourier Analysis", page_icon="🌊", layout="wide")

st.title("🌊 Fourier Analysis")
st.markdown("Спектральный анализ: FFT и поиск доминирующих частот.")

# --- Параметры ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    scenario = st.selectbox(
        "Сценарий",
        ["clean_sine", "clean_multi_sine", "noisy_sine", "trended_sine", "chirp"],
        key="fourier_scenario",
    )
with col2:
    n = st.slider("Длина ряда (n)", min_value=256, max_value=4096, value=1024, step=128)
with col3:
    seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1, key="fourier_seed")
with col4:
    top_k = st.number_input("Топ-K пиков", min_value=1, max_value=10, value=3, step=1)

# --- Генерация и FFT ---
ts = generate_scenario(scenario, n=n, seed=seed)
freqs, amps = amplitude_spectrum(ts.values)
peaks = find_peaks(freqs, amps, top_k=top_k, min_amplitude=1e-3)

# --- График: сигнал + спектр ---
fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=False,
    vertical_spacing=0.1,
    row_heights=[0.4, 0.6],
    subplot_titles=("Сигнал", "Амплитудный спектр"),
)

fig.add_trace(
    go.Scatter(x=ts.t, y=ts.values, mode="lines", name="Сигнал",
               line=dict(color="#58a6ff", width=2)),
    row=1, col=1,
)

fig.add_trace(
    go.Scatter(x=freqs, y=amps, mode="lines", name="Спектр",
               line=dict(color="#f0883e", width=2)),
    row=2, col=1,
)

# Отмечаем пики
for p in peaks:
    fig.add_trace(
        go.Scatter(
            x=[p.frequency], y=[p.amplitude],
            mode="markers",
            marker=dict(color="#ff6b6b", size=10, symbol="x"),
            name=f"пик {p.frequency:.4f}",
            showlegend=True,
        ),
        row=2, col=1,
    )

fig.update_layout(
    template="plotly_dark",
    height=700,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
fig.update_xaxes(title_text="t", row=1, col=1)
fig.update_xaxes(title_text="frequency (cycles/sample)", row=2, col=1)
fig.update_yaxes(title_text="value", row=1, col=1)
fig.update_yaxes(title_text="amplitude", row=2, col=1)
st.plotly_chart(fig, use_container_width=True)

# --- Таблица пиков ---
st.subheader(f"Топ-{top_k} пиков")
if peaks:
    peaks_data = [{
        "Ранг": i + 1,
        "Частота": f"{p.frequency:.6f}",
        "Амплитуда": f"{p.amplitude:.4f}",
        "Период": f"{1.0 / p.frequency:.2f}",
    } for i, p in enumerate(peaks)]
    st.dataframe(peaks_data, use_container_width=True)
else:
    st.warning("Пиков не найдено (спектр плоский).")
