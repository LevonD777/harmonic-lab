"""
Validation: метрики и сравнение с baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

def find_project_root(start: Path) -> Path:
    current = start
    for _ in range(10):
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    return start

_src_dir = Path(__file__).resolve().parent.parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from harmonic_lab.data_engine.generators import generate_scenario
from harmonic_lab.harmonic_models.nonlinear_fit import fit_with_fft_initialization
from harmonic_lab.harmonic_models.linear_fit import evaluate_model
from harmonic_lab.validation.metrics import rmse, mae, smape, r2
from harmonic_lab.validation.baselines import mean_forecast, oracle_forecast

st.set_page_config(page_title="Model Validation", page_icon="✅", layout="wide")

st.title("✅ Model Validation")
st.markdown("Сравнение модели с baseline'ами на синтетических данных.")

# --- Параметры ---
col1, col2, col3 = st.columns(3)
with col1:
    scenario = st.selectbox(
        "Сценарий",
        ["clean_sine", "clean_multi_sine", "noisy_sine"],
        key="val_scenario",
    )
with col2:
    n = st.slider("Длина ряда (n)", min_value=256, max_value=2048, value=1024, step=128)
with col3:
    seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1, key="val_seed")

k = 2 if scenario == "clean_multi_sine" else 1

# --- Генерация и методы ---
ts = generate_scenario(scenario, n=n, seed=seed)
y_true = ts.values

results = {}
try:
    result = fit_with_fft_initialization(ts.t, y_true, n_components=k)
    results["nonlinear_fit"] = evaluate_model(ts.t, result.params)
except Exception:
    results["nonlinear_fit"] = None

results["mean_baseline"] = mean_forecast(y_true, horizon=len(y_true))
try:
    results["oracle"] = oracle_forecast(ts.meta, ts.t)
except Exception:
    results["oracle"] = None

# --- Таблица метрик ---
st.subheader("Метрики качества")
rows = []
for name, y_pred in results.items():
    if y_pred is None:
        continue
    rows.append({
        "Метод": name,
        "RMSE": f"{rmse(y_true, y_pred):.4e}",
        "MAE": f"{mae(y_true, y_pred):.4e}",
        "sMAPE": f"{smape(y_true, y_pred):.2f}",
        "R²": f"{r2(y_true, y_pred):.4f}" if np.std(y_true) > 1e-12 else "N/A",
    })
st.dataframe(rows, use_container_width=True)

# --- График ---
st.subheader("Сравнение прогнозов")
fig = go.Figure()
fig.add_trace(go.Scatter(x=ts.t, y=y_true, mode="lines", name="Истина",
                         line=dict(color="#58a6ff", width=2)))
colors = {"nonlinear_fit": "#f0883e", "mean_baseline": "#ff6b6b", "oracle": "#3fb950"}
for name, y_pred in results.items():
    if y_pred is not None:
        fig.add_trace(go.Scatter(
            x=ts.t, y=y_pred, mode="lines", name=name,
            line=dict(color=colors.get(name, "#ffffff"), width=1.5, dash="dash"),
        ))
fig.update_layout(
    template="plotly_dark",
    height=500,
    xaxis_title="t",
    yaxis_title="value",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
st.plotly_chart(fig, use_container_width=True)
