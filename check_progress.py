"""Muestra el progreso del entrenamiento desde history.json."""
import json
from pathlib import Path

history_file = Path("outputs/logs/history.json")
if not history_file.exists():
    print(f"No existe {history_file}")
    exit(1)

h = json.loads(history_file.read_text())
n = len(h["train_loss"])
print(f"Epocas completadas: {n}")
if n > 0:
    print(f"  train_loss epoca 1:   {h['train_loss'][0]:.2f}")
    print(f"  train_loss ultima:    {h['train_loss'][-1]:.2f}")
    print(f"  val_loss ultima:      {h['val_loss'][-1]:.2f}")
    print(f"  val_recon ultima:     {h['val_recon'][-1]:.2f}")
    print(f"  val_kl ultima:        {h['val_kl'][-1]:.2f}")
    print(f"  tiempo ultima epoca:  {h['epoch_time'][-1]:.1f}s")
    total = sum(h["epoch_time"])
    print(f"  tiempo total:         {total:.0f}s ({total/60:.1f} min)")
