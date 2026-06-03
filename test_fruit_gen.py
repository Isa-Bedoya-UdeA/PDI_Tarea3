"""Test exhaustivo de la funcion de generacion de frutas."""
import io
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image

FRUITS = {
    "apple":       {"color": "#e74c3c", "shape": "circle"},
    "banana":      {"color": "#f1c40f", "shape": "oval"},
    "strawberry":  {"color": "#ff4757", "shape": "heart"},
    "grape":       {"color": "#8e44ad", "shape": "circle"},
    "orange":      {"color": "#e67e22", "shape": "circle"},
    "kiwi":        {"color": "#27ae60", "shape": "oval"},
    "peach":       {"color": "#ff9f80", "shape": "circle"},
    "cherry":      {"color": "#c0392b", "shape": "circle"},
    "pear":        {"color": "#badc58", "shape": "oval"},
    "watermelon":  {"color": "#2ecc71", "shape": "circle"},
    "mango":       {"color": "#ffa502", "shape": "oval"},
    "blueberry":   {"color": "#3742fa", "shape": "circle"},
}


def make_fruit(name, seed, noise=0.3):
    fruit = FRUITS[name]
    color = fruit["color"]
    shape = fruit["shape"]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(1.2, 1.2), dpi=100)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    base_color = np.array([int(color[i:i+2], 16) / 255 for i in (1, 3, 5)])
    if shape == "circle":
        ax.add_patch(mpatches.Circle((0, 0), 0.7, color=color, ec="black"))
    elif shape == "oval":
        ax.add_patch(mpatches.Ellipse((0, 0), 1.0, 1.5, color=color, ec="black"))
    elif shape == "heart":
        t = np.linspace(0, 2 * np.pi, 200)
        x = 16 * np.sin(t) ** 3
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        ax.fill(x / 18, y / 18, color=color, ec="black")
    for _ in range(int(8 + noise * 20)):
        x0, y0 = rng.uniform(-1, 1, 2)
        # FIX: clip a [0, 1]
        dot_color = np.clip(base_color * rng.uniform(0.6, 1.2), 0.0, 1.0)
        ax.plot(x0, y0, "o", color=dot_color, alpha=0.3, markersize=2)
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


if __name__ == "__main__":
    print("Test exhaustivo: 12 frutas x 5 seeds x 4 niveles de ruido = 240 generaciones")
    errores = []
    for name in FRUITS:
        for seed in range(5):
            for noise in [0.0, 0.3, 0.7, 1.0]:
                try:
                    img = make_fruit(name, seed, noise)
                    if img.size[0] == 0 or img.size[1] == 0:
                        errores.append(f"{name} seed={seed} noise={noise}: imagen vacia")
                except Exception as e:
                    errores.append(f"{name} seed={seed} noise={noise}: {type(e).__name__}: {e}")
    total = len(FRUITS) * 5 * 4
    if not errores:
        print(f"[OK] {total}/{total} generaciones exitosas")
    else:
        print(f"[FAIL] {len(errores)}/{total} errores:")
        for e in errores:
            print(f"  - {e}")
        sys.exit(1)
