"""
Запуск Harmonic Lab в отдельном окне (Desktop Mode).
"""
import subprocess
import sys
import time
from pathlib import Path
import webview

def main():
    project_root = Path(__file__).resolve().parent
    app_path = project_root / "src" / "harmonic_lab" / "ui" / "app.py"

    print("Запуск Streamlit-сервера в фоне...")
    # Запускаем Streamlit в фоновом режиме
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.headless", "true", "--server.port", "8501"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Ждем, пока сервер запустится
    time.sleep(3)

    print("Открываем окно Harmonic Lab...")
    # Создаем окно
    window = webview.create_window(
        title="Harmonic Lab",
        url="http://localhost:8501",
        width=1280,
        height=800,
        resizable=True,
    )
    webview.start()

    # При закрытии окна убиваем Streamlit
    process.terminate()
    print("Harmonic Lab закрыт.")

if __name__ == "__main__":
    main()
