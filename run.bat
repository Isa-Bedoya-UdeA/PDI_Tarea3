@echo off
REM ============================================================
REM  PDI Tarea 3 - Lanzador de la app Streamlit
REM ============================================================
REM  Doble clic o ejecuta desde la carpeta del proyecto.
REM  Usa "python -m streamlit" para evitar problemas de PATH.
REM  --server.runOnSave recarga la app automaticamente
REM  cuando se modifica un archivo .py (evita caches viejos).
REM ============================================================

cd /d "%~dp0"

echo.
echo [PDI Tarea 3] Iniciando Laboratorio de Frutas Sinteticas...
echo [PDI Tarea 3] Carpeta: %cd%
echo.

python -m streamlit run app.py --server.port=8501 --server.runOnSave true --browser.gatherUsageStats=false

REM Si streamlit falla, mantener la ventana abierta para ver el error
if errorlevel 1 (
    echo.
    echo [ERROR] No se pudo iniciar Streamlit.
    echo Verifica que las dependencias esten instaladas:
    echo     pip install -r requirements.txt
    echo.
    pause
)
