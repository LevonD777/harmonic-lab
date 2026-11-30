"""
Experiments: просмотр результатов SNR-свипа.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ищем корень проекта (там, где pyproject.toml)
def find_project_root(start: Path) -> Path:
    current = start
    for _ in range(10):
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    raise RuntimeError("Не найден pyproject.toml — запусти из корня проекта")

_src_dir = Path(__file__).resolve().parent.parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Experiments", page_icon="🔬", layout="wide")

st.title("🔬 Experiments")
st.markdown("Результаты SNR-свипа: как качество зависит от уровня шума.")

# --- Загрузка ---
project_root = find_project_root(Path(__file__).resolve().parent)
parquet_path = project_root / "experiments" / "results" / "snr_sweep.parquet"

if not parquet_path.exists():
    st.warning(
        f"Файл результатов не найден: {parquet_path}. "
        f"Сначала запусти: `python experiments/run_snr_sweep.py`"
    )
    st.stop()

df = pd.read_parquet(parquet_path)
st.success(f"Загружено {len(df)} экспериментов из {parquet_path.name}")

# --- Сводная таблица ---
st.header("Сводная таблица: средний RMSE")

summary = (
    df[df["status"] == "ok"]
    .groupby(["scenario", "snr_db", "method"])["rmse"]
    .mean()
    .reset_index()
)

pivot = summary.pivot_table(
    index=["scenario", "snr_db"],
    columns="method",
    values="rmse",
)
st.dataframe(pivot.style.format("{:.4e}"), use_container_width=True)

# --- График ---
st.header("Визуализация: RMSE vs SNR")

for scenario in df["scenario"].unique():
    sub = summary[summary["scenario"] == scenario]
    fig = px.line(
        sub,
        x="snr_db",
        y="rmse",
        color="method",
        markers=True,
        title=f"Сценарий: {scenario}",
        template="plotly_dark",
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# --- Сырые данные ---
with st.expander("Сырые данные (DataFrame)"):
    st.dataframe(df)
