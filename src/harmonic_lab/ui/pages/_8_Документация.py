"""
Documentation: встроенный просмотр документации.
"""
from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st  # <-- ДОБАВЛЕН ИМПОРТ

def find_project_root(start: Path) -> Path:
    current = start
    for _ in range(10):
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    return start

st.set_page_config(page_title="Documentation", page_icon="📚", layout="wide")

st.title("📚 Документация")
st.markdown("Архитектура проекта и протокол экспериментов.")

project_root = find_project_root(Path(__file__).resolve().parent)

tab1, tab2 = st.tabs(["Архитектура", "Протокол экспериментов"])

with tab1:
    path = project_root / "docs" / "architecture.md"
    if path.exists():
        st.markdown(path.read_text(encoding="utf-8"))
    else:
        st.warning(f"Файл не найден: {path}")

with tab2:
    path = project_root / "docs" / "experiment_protocol.md"
    if path.exists():
        st.markdown(path.read_text(encoding="utf-8"))
    else:
        st.warning(f"Файл не найден: {path}")
