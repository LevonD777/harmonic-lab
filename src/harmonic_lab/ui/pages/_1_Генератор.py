"""
Data Generator: генерация синтетики + загрузка реальных данных.
"""
from __future__ import annotations

import sys
from pathlib import Path

_src_dir = Path(__file__).resolve().parent.parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from harmonic_lab.data_engine.generators import generate_scenario
from harmonic_lab.data_engine.loader import load_csv
from harmonic_lab.core.types import TimeSeries

st.set_page_config(page_title="Data Generator", page_icon="🎲", layout="wide")

st.title("🎲 Data Generator & Loader")
st.markdown("Генерация синтетики или загрузка реальных данных из CSV.")

tab_gen, tab_load = st.tabs(["🎲 Сгенерировать", "📂 Загрузить CSV"])

# ---------------- Генератор ----------------
with tab_gen:
    col1, col2, col3 = st.columns(3)
    with col1:
        scenario = st.selectbox(
            "Сценарий",
            ["clean_sine", "clean_multi_sine", "noisy_sine", "trended_sine", "chirp", "outliers"],
        )
    with col2:
        n = st.slider("Длина ряда (n)", min_value=64, max_value=4096, value=1024, step=64)
    with col3:
        seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1)

    ts = generate_scenario(scenario, n=n, seed=seed)
    st.session_state["current_ts"] = ts

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.t, y=ts.values, mode="lines", name="values",
                             line=dict(color="#58a6ff", width=2)))
    fig.update_layout(title=f"Сценарий: {scenario} (n={n}, seed={seed})",
                      xaxis_title="t", yaxis_title="value",
                      template="plotly_dark", height=500)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Метаданные"):
        st.json(ts.meta)

# ---------------- Загрузка ----------------
with tab_load:
    uploaded_file = st.file_uploader("Выбери CSV-файл", type="csv")
    if uploaded_file is not None:
        try:
            # Читаем первые строки для предпросмотра
            df_preview = pd.read_csv(uploaded_file, nrows=5)
            uploaded_file.seek(0)  # возвращаем указатель
            st.write("Предпросмотр данных:")
            st.dataframe(df_preview)

            # Выбор колонок
            cols = list(df_preview.columns)
            value_col = st.selectbox("Колонка со значениями", cols)
            date_col = st.selectbox("Колонка с датой (опционально)", [None] + cols)

            if st.button("Загрузить и построить"):
                ts_loaded = load_csv(
                    uploaded_file,
                    date_col=date_col if date_col else None,
                    value_col=value_col,
                )
                st.session_state["current_ts"] = ts_loaded
                st.success(f"Загружено {len(ts_loaded.values)} точек.")

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=ts_loaded.t, y=ts_loaded.values, mode="lines",
                                         name="values", line=dict(color="#3fb950", width=2)))
                fig.update_layout(title="Загруженный ряд",
                                  xaxis_title="t", yaxis_title="value",
                                  template="plotly_dark", height=500)
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Ошибка загрузки: {type(e).__name__}: {e}")
