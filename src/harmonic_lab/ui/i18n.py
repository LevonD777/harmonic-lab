"""
Словари переводов для интерфейса.
"""
from __future__ import annotations

TRANSLATIONS = {
    "ru": {
        "page_title": "Harmonic Lab — Анализ временных рядов",
        "title": "📊 Harmonic Lab",
        "subtitle": "Исследовательская платформа для анализа временных рядов",
        "lang_switch": "🇬🇧 English",
        "modules": "Модулей",
        "tests": "Тестов",
        "experiments": "Экспериментов",
        "available_sections": "📋 Доступные разделы",
        "nav": "Навигация",
        "current": "Текущий раздел: Обзор",
        "page_gen": "🎲 Генератор данных",
        "page_exp": "🔬 Эксперименты",
        "page_harm": "📈 Гармоническая регрессия",
        "page_fourier": "🌊 Спектральный анализ",
        "page_phase": "🌀 Фазовый анализ",
        "page_proj": "🔮 Проекция",
        "page_val": "✅ Валидация",
        "page_doc": "📚 Документация"
    },
    "en": {
        "page_title": "Harmonic Lab — Time Series Analysis",
        "title": "📊 Harmonic Lab",
        "subtitle": "Research platform for time series analysis",
        "lang_switch": "🇷🇺 Русский",
        "modules": "Modules",
        "tests": "Tests",
        "experiments": "Experiments",
        "available_sections": "📋 Available sections",
        "nav": "Navigation",
        "current": "Current section: Overview",
        "page_gen": "🎲 Data Generator",
        "page_exp": "🔬 Experiments",
        "page_harm": "📈 Harmonic Regression",
        "page_fourier": "🌊 Fourier Analysis",
        "page_phase": "🌀 Phase Analysis",
        "page_proj": "🔮 Projection",
        "page_val": "✅ Validation",
        "page_doc": "📚 Documentation"
    }
}

def get_text(key: str, lang: str = "ru") -> str:
    return TRANSLATIONS.get(lang, TRANSLATIONS["ru"]).get(key, key)
