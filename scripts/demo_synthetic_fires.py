"""Запуск из корня проекта: python -m scripts.demo_synthetic_fires."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from viirs_slstr_hotspots import constants as C
from viirs_slstr_hotspots.config import load_config
from viirs_slstr_hotspots.pipeline.synthetic_fires import Fire, M01Injector


def main():
    cfg = load_config()
    injector = M01Injector(cfg, "VIIRS_I")
    psf, r = injector.psf, injector.radius
    eta = psf.sample_eta(cfg, one_dimensional=True)
    eta2 = psf.sample_eta(cfg)
    center = (r, r)
    shape = (2 * r + 1, 2 * r + 1)
    fire = Fire.from_area(C.FIRE_EXAMPLE_AREA_M2, C.FIRE_EXAMPLE_T_K)
    area = cfg.output.working_grid_m**2
    bg = C.FIRE_EXAMPLE_BACKGROUND_K
    data = {key: np.full(shape, bg) for key in injector.bands}
    data[injector.area_key] = np.full(shape, area)
    _, patch = injector.patch(data, fire, center)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    fig.suptitle(
        f"VIIRS I  •  {fire.area_m2:g} м² при {fire.temperature_k:g} K  •  "
        f"фон {bg:g} K  •  радиус защиты {r} пикс.",
        fontsize=16,
    )
    ax = axes[0]
    for values, color, label in [(eta2, "#00837a", "2D"), (eta, "#3347a5", "1D")]:
        ax.hist(
            values,
            bins=65,
            density=True,
            color=color,
            alpha=0.78,
            label=f"{label}   среднее {values.mean():.4f}",
        )
    ax.legend(loc="upper left", frameon=False)
    ax.set(
        title=f"{len(eta):,} испытаний   •   зерно {C.PSF_SEED}",
        xlabel="Доля энергии η",
        ylabel="Плотность",
        xlim=(0, 1),
    )
    ax.spines[["top", "right"]].set_visible(False)
    for ax, (key, band) in zip(axes[1:], injector.bands.items(), strict=True):
        delta = patch[key] - bg
        full = band.mix(bg, fire, area) - bg
        print(key, "ΔT (K)", float(full), "с ФРТ", delta[center])
        ax.imshow(delta, cmap="inferno", vmin=0)
        ax.set_title(f"{key.split('_')[0]}   •   ΔT, K\nБез рассеяния +{full:.3f} K")
        for (i, j), value in np.ndenumerate(delta):
            if value >= 0.0005:
                ax.text(
                    j,
                    i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="black" if value > delta.max() / 2 else "white",
                )
        ax.set(
            xticks=range(shape[1]),
            yticks=range(shape[0]),
            xticklabels=range(-r, r + 1),
            yticklabels=range(-r, r + 1),
            xlabel="Смещение, пикс.",
        )
    path = Path("runs/synthetic_fires.png")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
