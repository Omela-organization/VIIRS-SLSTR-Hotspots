"""Визуализация эталонной сетки 240 м (HS-03)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRID_PATH = PROJECT_ROOT / "data" / "external" / "grids" / "ReferenceSpatialGrid.nc"

ds = xr.open_dataset(GRID_PATH)
y = ds.y.values
x = ds.x.values
mask = ds.grid8_mask.values

print(f"CRS: {ds.attrs.get('crs')}")
print(f"cell_size_m: {ds.attrs.get('cell_size_m')}")
print(f"Покрытие: {y.min():.3f}–{y.max():.3f}°N, {x.min():.3f}–{x.max():.3f}°E")
print(f"Размер: {len(y)} × {len(x)} = {len(y)*len(x):,} ячеек")
print(f"Активных ячеек: {int((mask == 1).sum()):,}")

fig, ax = plt.subplots(figsize=(8, 8))

ax.imshow(mask == 1, extent=[x.min(), x.max(), y.min(), y.max()],
          origin="upper", cmap="gray", vmin=0, vmax=1)
ax.set_title(f"Эталонная сетка 240 м: {len(y)}×{len(x)} = {len(y)*len(x):,} ячеек")
ax.set_xlabel("Долгота, °E")
ax.set_ylabel("Широта, °N")
ax.grid(True, alpha=0.3)

plt.tight_layout()
out = PROJECT_ROOT / "docs" / "figures" / "reference_grid_coverage.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150)
print(f"Сохранено: {out}")
plt.show()