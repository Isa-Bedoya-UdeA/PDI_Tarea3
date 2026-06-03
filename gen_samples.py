"""Genera imagenes de muestra usando la funcion _make_fruit_image de app.py."""
import io
import os
import sys
import types

import matplotlib
matplotlib.use("Agg")

# Stub de streamlit para poder importar app.py sin contexto
fake_st = types.SimpleNamespace()
fake_st.set_page_config = lambda **kw: None
fake_st.cache_data = lambda **kw: (lambda f: f)
fake_st.sidebar = types.SimpleNamespace()
fake_st.columns = lambda n: [types.SimpleNamespace() for _ in range(n if isinstance(n, int) else len(n))]
fake_st.image = lambda *a, **k: None
fake_st.tabs = lambda n: [types.SimpleNamespace() for _ in range(len(n))]
fake_st.slider = lambda *a, **k: 0.5
fake_st.selectbox = lambda *a, **k: 0
fake_st.button = lambda *a, **k: False
fake_st.metric = lambda *a, **k: None
fake_st.dataframe = lambda *a, **k: None
fake_st.spinner = lambda *a, **k: type("Ctx", (), {"__enter__": lambda s: s, "__exit__": lambda *a: None})()
fake_st.success = fake_st.info = fake_st.warning = fake_st.error = fake_st.caption = fake_st.markdown = fake_st.download_button = fake_st.subheader = fake_st.header = fake_st.write = fake_st.expander = fake_st.title = fake_st.caption = lambda *a, **k: None
fake_st.session_state = {}
fake_st.rerun = lambda: None
fake_st.stop = lambda: None
sys.modules["streamlit"] = fake_st

# Ahora importar app.py
sys.path.insert(0, r"C:\SharedFolders\Personal Account\UdeA\S7\ProcesamientoImagenes\Tarea3\PDI_Tarea3")
import importlib.util
spec = importlib.util.spec_from_file_location("app", r"C:\SharedFolders\Personal Account\UdeA\S7\ProcesamientoImagenes\Tarea3\PDI_Tarea3\app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

from PIL import Image

out_dir = r"C:\SharedFolders\Personal Account\UdeA\S7\ProcesamientoImagenes\Tarea3\PDI_Tarea3\outputs\generations"
os.makedirs(out_dir, exist_ok=True)

# Indices de las 6 primeras frutas (en orden del dict)
selected_indices = [0, 1, 2, 3, 4, 6]  # Manzana, Platano, Fresa, Uva, Naranja, Kiwi
fruit_keys = list(app.FRUITS.keys())
fruit_names = ["manzana", "platano", "fresa", "uva", "naranja", "kiwi"]

for idx, name in zip(selected_indices, fruit_names):
    fruit_key = fruit_keys[idx]
    img = app._make_fruit_image(fruit_key, 0, 0.3)
    path = os.path.join(out_dir, f"muestra_{name}.png")
    Image.fromarray(img).save(path)
    print(f"OK: {path} ({img.shape})")

print(f"\nArchivos en {out_dir}:")
for f in sorted(os.listdir(out_dir)):
    p = os.path.join(out_dir, f)
    print(f"  {f}: {os.path.getsize(p)} bytes")
