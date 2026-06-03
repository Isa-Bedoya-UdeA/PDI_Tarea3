# ============================================================
#  PDI Tarea 3 - Lanzador PowerShell de la app Streamlit
# ============================================================
#  Uso:  .\run.ps1
#  --server.runOnSave recarga la app automaticamente
#  cuando se modifica un archivo .py (evita caches viejos).
# ============================================================

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host ""
Write-Host "[PDI Tarea 3] Iniciando Laboratorio de Frutas Sinteticas..." -ForegroundColor Cyan
Write-Host "[PDI Tarea 3] Carpeta: $PWD" -ForegroundColor Gray
Write-Host ""

try {
    python -m streamlit run app.py --server.port=8501 --server.runOnSave true --browser.gatherUsageStats=false
}
catch {
    Write-Host ""
    Write-Host "[ERROR] No se pudo iniciar Streamlit." -ForegroundColor Red
    Write-Host "Verifica que las dependencias esten instaladas:" -ForegroundColor Yellow
    Write-Host "    pip install -r requirements.txt" -ForegroundColor Yellow
    Write-Host ""
    Read-Host "Presiona Enter para salir"
    exit 1
}
