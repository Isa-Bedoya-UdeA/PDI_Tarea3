"""Limpia el directorio data/raw/ de copias parciales y reporta el estado.

El codigo usa el cache de kagglehub (~/.cache/kagglehub/) directamente,
asi que no necesitamos duplicar 2.8 GB en data/raw/.
"""
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"


def get_dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
    return total / 1024 / 1024


def main():
    print("=" * 60)
    print("LIMPIEZA DE ARCHIVOS GRANDES EN data/raw/")
    print("=" * 60)

    if not DATA_RAW.exists():
        print(f"[INFO] {DATA_RAW} no existe, nada que limpiar")
        return

    # 1. Listar contenido
    print(f"\n[1/4] Contenido actual de {DATA_RAW}:")
    for item in DATA_RAW.iterdir():
        if item.is_dir():
            size = get_dir_size_mb(item)
            n_files = sum(1 for _ in item.rglob('*') if _.is_file())
            print(f"  [DIR]  {item.name}  -  {size:,.1f} MB  ({n_files:,} archivos)")
        else:
            print(f"  [FILE] {item.name}  -  {item.stat().st_size / 1024:.1f} KB")

    # 2. Tamano total
    total = get_dir_size_mb(DATA_RAW)
    print(f"\n[2/4] Tamano total: {total:,.1f} MB")

    # 3. Borrar copias (mantener solo .gitkeep)
    print(f"\n[3/4] Limpiando...")
    removed = 0
    for item in DATA_RAW.iterdir():
        if item.name == ".gitkeep":
            print(f"  [KEEP] {item.name}")
            continue
        if item.is_dir():
            print(f"  [DEL ] {item.name}  ({get_dir_size_mb(item):,.1f} MB)...")
            shutil.rmtree(item)
            removed += 1
        else:
            print(f"  [DEL ] {item.name}")
            item.unlink()
            removed += 1

    # 4. Verificar
    print(f"\n[4/4] Despues de limpieza:")
    print(f"  Items restantes: {len(list(DATA_RAW.iterdir()))}")
    for item in DATA_RAW.iterdir():
        print(f"    {item.name}")
    new_total = get_dir_size_mb(DATA_RAW)
    print(f"  Tamano: {new_total:.3f} MB")
    print(f"  Liberado: {total - new_total:,.1f} MB")

    print()
    print("=" * 60)
    print("LISTO. data/raw/ ahora solo tiene .gitkeep")
    print("El codigo usara el cache de kagglehub directamente.")
    print("=" * 60)


if __name__ == "__main__":
    main()
