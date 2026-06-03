"""Test: arranca Streamlit, valida que sirve correctamente y lo mata."""
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

GUI = Path(r"C:\SharedFolders\Personal Account\UdeA\S7\ProcesamientoImagenes\Tarea3\PDI_Tarea3\app.py")
PORT = 8766
URL = f"http://localhost:{PORT}/_stcore/health"

print(f"[1/4] Verificando archivo: {GUI}")
print(f"      Existe: {GUI.exists()}, Tamaño: {GUI.stat().st_size if GUI.exists() else 0} bytes")

print(f"[2/4] Arrancando Streamlit en puerto {PORT}...")
proc = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", str(GUI),
     "--server.headless=true",
     f"--server.port={PORT}",
     "--browser.gatherUsageStats=false"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)

print(f"[3/4] Esperando arranque (PID={proc.pid})...")
time.sleep(10)

if proc.poll() is not None:
    out, err = proc.communicate(timeout=2)
    print(f"      [ERROR] Streamlit terminó prematuramente (exit={proc.returncode})")
    print(f"      STDOUT:\n{out[-2000:]}")
    print(f"      STDERR:\n{err[-2000:]}")
    sys.exit(1)

print(f"[4/4] Probando health endpoint en {URL}...")
try:
    with urllib.request.urlopen(URL, timeout=5) as r:
        body = r.read().decode("utf-8")
        print(f"      [OK] HTTP {r.status} - {body}")
except urllib.error.URLError as e:
    print(f"      [FAIL] {e}")
    # Capturar log antes de matar
    proc.terminate()
    try:
        out, err = proc.communicate(timeout=3)
        print(f"      STDOUT:\n{out[-1500:]}")
        print(f"      STDERR:\n{err[-1500:]}")
    except Exception:
        pass
    sys.exit(1)

# Verificar que el HTML principal también responde
try:
    with urllib.request.urlopen(f"http://localhost:{PORT}/", timeout=5) as r:
        html = r.read().decode("utf-8")
        if "streamlit" in html.lower() or "<!DOCTYPE" in html:
            print(f"      [OK] Página principal responde (HTML {len(html)} chars)")
        else:
            print(f"      [WARN] HTML no parece de Streamlit")
except Exception as e:
    print(f"      [WARN] Página principal: {e}")

# Apagar
print(f"\n[cleanup] Apagando Streamlit (PID={proc.pid})...")
proc.terminate()
try:
    out, err = proc.communicate(timeout=5)
    print("      STDOUT (último):")
    for line in out.strip().splitlines()[-20:]:
        print(f"        {line}")
    if err.strip():
        print("      STDERR (último):")
        for line in err.strip().splitlines()[-20:]:
            print(f"        {line}")
except subprocess.TimeoutExpired:
    proc.kill()
    print("      [force-kill] No respondió a terminate")

print("\n[RESULTADO] Streamlit arrancó y respondió correctamente.")
