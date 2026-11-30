"""
Harmonic Lab Dashboard: главный файл Streamlit.
"""
from __future__ import annotations

import sys
from pathlib import Path

_src_dir = Path(__file__).resolve().parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import streamlit as st
from harmonic_lab.ui.i18n import get_text

st.set_page_config(
    page_title="Harmonic Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Инициализация языка
if "lang" not in st.session_state:
    st.session_state["lang"] = "ru"

# CSS
st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    .stSidebar { background-color: #161b22; }
    h1, h2, h3 { color: #58a6ff; }
    .stMetric { background-color: #161b22; padding: 10px; border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

lang = st.session_state["lang"]

# Боковая панель
st.sidebar.title(get_text("nav", lang))

# Переключатель языка
if st.sidebar.button(get_text("lang_switch", lang), use_container_width=True):
    st.session_state["lang"] = "en" if lang == "ru" else "ru"
    st.rerun()

st.sidebar.markdown("---")

# Навигация через page_link
st.sidebar.page_link("pages/_1_Генератор.py", label=get_text("page_gen", lang))
st.sidebar.page_link("pages/_2_Эксперименты.py", label=get_text("page_exp", lang))
st.sidebar.page_link("pages/_3_Регрессия.py", label=get_text("page_harm", lang))
st.sidebar.page_link("pages/_4_Фурье.py", label=get_text("page_fourier", lang))
st.sidebar.page_link("pages/_5_Фаза.py", label=get_text("page_phase", lang))
st.sidebar.page_link("pages/_6_Проекция.py", label=get_text("page_proj", lang))
st.sidebar.page_link("pages/_7_Валидация.py", label=get_text("page_val", lang))
st.sidebar.page_link("pages/_8_Документация.py", label=get_text("page_doc", lang))

# Главная страница
st.title(get_text("title", lang))
st.markdown(f"### {get_text('subtitle', lang)}")

st.markdown(
    """
    **Harmonic Lab** — инструмент для изучения математических закономерностей
    во временных рядах: гармоническая регрессия, спектральный анализ, оценка фаз
    и математическая проекция периодических компонентов.
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(get_text("modules", lang), "7", "math + UI")
with col2:
    st.metric(get_text("tests", lang), "156", "all green")
with col3:
    st.metric(get_text("experiments", lang), "63", "SNR sweep")

st.markdown("---")
st.header(get_text("available_sections", lang))
st.markdown(
    f"""
    - **{get_text('page_gen', lang)}** — CSV loader and synthetic data.
    - **{get_text('page_exp', lang)}** — SNR sweep results.
    - **{get_text('page_harm', lang)}** — parameter recovery.
    - **{get_text('page_fourier', lang)}** — spectral analysis.
    - **{get_text('page_phase', lang)}** — instantaneous phase.
    - **{get_text('page_proj', lang)}** — extrapolation with CI.
    - **{get_text('page_val', lang)}** — metrics and baselines.
    - **{get_text('page_doc', lang)}** — architecture and protocol.
    """
)
