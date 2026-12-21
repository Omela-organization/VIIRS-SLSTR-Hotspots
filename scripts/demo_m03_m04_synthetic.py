"""Демо-прогон M3 и M4 на синтетике с визуализацией.

Строит синтетическую гранулу 512×768:
  - фон T4 = 72.1 + 0.758·M13 + N(0, 0.45);
  - облако (CLDMSK 750 м → 375 м);
  - водоём (water + water_adjacent);
  - снежное поле (левая треть, бимодальный NDSI + Otsu);
  - 4 пожара:
      F1 (270, 384)  +30 K — сильный, надир
      F2 (150, 600)  +8  K — слабый, вне снега
      F3 (3,   384)  +25 K — у края
      F4 (350, 600) 16×16  — плотный кластер → crowded_window

Сохраняет в runs/demo_m03_m04_synthetic/:
  - m3_scene.npz, m3_masks.npz, m4_result.npz
  - viz/m3_masks.png
  - viz/m4_overview.png
  - viz/m4_ground_truth.png
  - viz/m4_diagnostics.png
  - viz/m4_top_candidates.csv
  - summary.json

Запуск:
    python scripts/demo_m03_m04_synthetic.py
"""
from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from viirs_slstr_hotspots.pipeline import m03_surface
from viirs_slstr_hotspots.pipeline import m04_background as m4

try:
    import xarray as xr
    HAS_XR = True
except ImportError:
    HAS_XR = False


# ============================================================================
# Синтетическая сцена
# ============================================================================
def build_scene(shape=(512, 768), seed=42):
    h, w = shape
    rng = np.random.default_rng(seed)

    # --- Базовое поле температуры ---
    m13_base = (285.0 + rng.normal(0, 3.0, shape)).astype(np.float32)
    t11 = (m13_base - 0.5 + rng.normal(0, 1.0, shape)).astype(np.float32)
    t4 = (72.1 + 0.758 * m13_base
          + rng.normal(0, 0.45, shape)).astype(np.float32)

    # --- Пожары ---
    gt_fires: list[dict[str, Any]] = []

    # F1: сильный надир в центре
    r1, c1 = 270, 384
    t4[r1, c1] += 30.0
    t11[r1, c1] += 0.45
    gt_fires.append({"name": "F1_nadir_strong", "row": r1, "col": c1,
                     "dt4": 30.0, "dt11": 0.45})

    # F2: слабый, в правой части (вне снега)
    r2, c2 = 150, 600
    t4[r2, c2] += 8.0
    t11[r2, c2] += 0.12
    gt_fires.append({"name": "F2_weak", "row": r2, "col": c2,
                     "dt4": 8.0, "dt11": 0.12})

    # F3: у самого края (верх), в правой части
    r3, c3 = 3, 384
    t4[r3, c3] += 25.0
    t11[r3, c3] += 0.4
    gt_fires.append({"name": "F3_edge", "row": r3, "col": c3,
                     "dt4": 25.0, "dt11": 0.4})

    # F4: плотный кластер 16×16 (256 пожаров) → crowded_window
    cr, cc = 350, 600
    for dr in range(-8, 8):
        for dc in range(-8, 8):
            v = 15.0 + 25.0 * rng.random()
            t4[cr + dr, cc + dc] += v
            t11[cr + dr, cc + dc] += v * 0.015
    gt_fires.append({"name": "F4_cluster16x16", "row": cr, "col": cc,
                     "dt4": 20.0, "dt11": 0.3})

    # --- Облако (750 м) ---
    cloud_750 = np.zeros((h // 2, w // 2), dtype=np.uint8)
    cloud_750[20:60, 25:120] = 6     # 40×95 → 80×190 на I
    cloud_750[70:90, 250:310] = 6    # 20×60 → 40×120

    # --- Вода (нижняя середина, не конфликтует с F4 и снегом) ---
    lw = np.ones(shape, dtype=np.uint8)
    lw[400:480, 300:480] = 0
    lw[0:25, 0:40] = 0               # маленький водоём в левом верхнем углу

    # --- Снег: левая треть сцены (39%), два NDSI-класса ---
    snow_zone = np.zeros(shape, dtype=bool)
    snow_zone[:, :300] = True
    i02 = np.where(snow_zone, 0.72, 0.14) + rng.normal(0, 0.03, shape)
    m10 = np.where(snow_zone, 0.12, 0.26) + rng.normal(0, 0.02, shape)
    i02 = np.clip(i02, 0.0, 1.0).astype(np.float32)
    m10 = np.clip(m10, 0.0, 1.0).astype(np.float32)
    snow_mask = snow_zone

    # --- M2 (всё True — уже после M2) ---
    background = np.ones(shape, dtype=bool)
    suitability = np.ones(shape, dtype=bool)
    flags = np.zeros(shape, dtype=np.uint32)

    # --- lat/lon ---
    lat_i = np.linspace(43.0, 47.0, h)[:, None] * np.ones((1, w), np.float32)
    lon_i = np.ones((h, 1), np.float32) * np.linspace(131.0, 139.0, w)[None, :]

    m01 = {
        "lat_i": lat_i.astype(np.float32),
        "lon_i": lon_i.astype(np.float32),
        "I04_bt": t4.astype(np.float32),
        "I05_bt": t11.astype(np.float32),
        "M13_bt_on_I": m13_base.astype(np.float32),
        "I02_refl": i02,
        "M10_refl": m10,
        "land_water_i": lw,
    }
    m02 = {
        "background": background,
        "suitability": suitability,
        "flags": flags,
    }
    return {
        "m01": m01,
        "m02": m02,
        "cloud_750": cloud_750,
        "gt_fires": gt_fires,
        "shape": shape,
        "snow_gt": snow_mask,
        "water_gt": lw == 0,
    }


def save_fake_cldmsk(path: Path, cloud_750: np.ndarray) -> None:
    if not HAS_XR:
        raise RuntimeError("xarray не установлен — CLDMSK не сохранить")
    h, w = cloud_750.shape
    ds = xr.Dataset(
        {"Cloud_Mask": (("y", "x"), cloud_750.astype(np.uint8))},
        coords={"y": np.arange(h), "x": np.arange(w)},
    )
    ds.to_netcdf(path)


# ============================================================================
# Вспомогательные функции визуализации
# ============================================================================
def _robust_limits(arr, symmetric=False, default=(0.0, 1.0)):
    if arr is None or arr.size == 0:
        return default
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return default
    if symmetric:
        amax = float(np.percentile(np.abs(v), 99.0))
        if amax <= 0.0:
            amax = float(np.max(np.abs(v))) or 1.0
        return -amax, amax
    p1, p99 = np.percentile(v, [1.0, 99.0])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        vmin, vmax = float(v.min()), float(v.max())
        return (vmin, vmax) if vmax > vmin else default
    return float(p1), float(p99)


def _panel(ax, arr, title, cmap="viridis", vmin=None, vmax=None,
           fig=None, discrete=False, no_data=False):
    if arr is None or no_data:
        ax.text(0.5, 0.5, f"{title}\nнет", ha="center", va="center",
                fontsize=10, transform=ax.transAxes)
        ax.set_axis_off()
        return
    if vmin is None or vmax is None:
        if discrete or arr.dtype == bool:
            vmin, vmax = 0, 1
        elif cmap in ("coolwarm", "bwr"):
            vmin, vmax = _robust_limits(arr, symmetric=True)
        else:
            vmin, vmax = _robust_limits(arr)
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    if fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


# ============================================================================
# Визуализация M3
# ============================================================================
def plot_m3_masks(masks: dict[str, np.ndarray], counters: dict[str, Any],
                  out_path: Path) -> None:
    shape = masks["cloud"].shape
    fig, axes = plt.subplots(3, 4, figsize=(20, 14), constrained_layout=True)
    fig.suptitle(
        f"M3 (HS-07) — синтетическая гранула {shape[0]}×{shape[1]}\n"
        f"cloud={counters['cloud']}, water={counters['water']}, "
        f"snow={counters['snow']}, background_clear={counters['background_clear']}",
        fontsize=13, fontweight="bold",
    )

    _panel(axes[0, 0], masks["cloud"], "cloud (CLDMSK, 375 м)",
           cmap="gray", discrete=True, fig=fig)
    _panel(axes[0, 1], masks["cloud_edge"], "cloud_edge (ring r=1)",
           cmap="gray", discrete=True, fig=fig)
    _panel(axes[0, 2], masks["water"], "water",
           cmap="Blues", discrete=True, fig=fig)
    _panel(axes[0, 3], masks["water_adjacent"], "water_adjacent",
           cmap="PuBu", discrete=True, fig=fig)

    _panel(axes[1, 0], masks["snow"], "snow (NDSI/Otsu)",
           cmap="Blues", discrete=True, fig=fig)
    _panel(axes[1, 1], masks["forest"], "forest (внешний слой)",
           cmap="Greens", discrete=True, fig=fig)
    _panel(axes[1, 2], masks["z11"], "z11 (прокси: T11 z-score)",
           cmap="coolwarm", fig=fig)
    _panel(axes[1, 3], masks["background_clear"], "background_clear = bg ∧ ¬cloud",
           cmap="gray", discrete=True, fig=fig)

    # RGB-композит
    rgb = np.full((*shape, 3), 0.15, dtype=np.float32)
    rgb[masks["water"]] = [0.15, 0.35, 0.95]
    if "forest" in masks and masks["forest"].any():
        rgb[masks["forest"]] = [0.1, 0.5, 0.1]
    rgb[masks["snow"]] = [0.95, 0.95, 0.95]
    rgb[masks["cloud"]] = 0.65 * rgb[masks["cloud"]] + 0.35 * np.array([0.85, 0.85, 0.95])
    axes[2, 0].imshow(np.clip(rgb, 0, 1), aspect="auto")
    axes[2, 0].set_title("RGB: вода=синий, снег=белый, облако=серо-голубой", fontsize=9)
    axes[2, 0].set_axis_off()

    # Сводка
    ax = axes[2, 1]
    ax.set_axis_off()
    lines = [
        f"cloud: {counters['cloud']}",
        f"cloud_edge: {counters['cloud_edge']}",
        f"cloud_source: {counters['cloud_source']}",
        f"water: {counters['water']}",
        f"water_adjacent: {counters['water_adjacent']}",
        f"snow: {counters['snow']}",
        f"snow_otsu: {counters['snow_meta'].get('otsu')}",
        f"forest: {counters['forest']}",
        f"forest_unknown: {counters['forest_unknown']}",
        f"z11_is_proxy: {counters['z11_is_proxy']}",
        f"background_clear: {counters['background_clear']}",
    ]
    ax.text(0.02, 0.98, "\n".join(lines),
            ha="left", va="top", fontsize=10, family="monospace",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#ccc"))

    # Гистограмма z11
    ax = axes[2, 2]
    z11 = masks["z11"]
    v = z11[np.isfinite(z11)]
    if v.size:
        ax.hist(v, bins=60, color="#7570b3", alpha=0.85)
        ax.set_title("Распределение z11 (прокси)", fontsize=10)
        ax.set_xlabel("z11")
        ax.set_ylabel("пикселей")

    # Контур background_clear поверх cloud
    ax = axes[2, 3]
    ax.imshow(masks["cloud"], cmap="gray", alpha=0.7, aspect="auto")
    ax.contour(masks["background_clear"], levels=[0.5], colors="lime",
               linewidths=0.4)
    ax.set_title("Контур background_clear поверх cloud", fontsize=10)
    ax.set_axis_off()

    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[M3] сохранён {out_path.name}")


# ============================================================================
# Визуализация M4
# ============================================================================
def plot_m4_overview(m4_result: dict[str, Any], gt_fires: list[dict],
                     out_path: Path) -> None:
    t4 = m4_result["T4"]
    shape = t4.shape

    fig, axes = plt.subplots(5, 4, figsize=(22, 22), constrained_layout=True)
    fig.suptitle(
        f"M4 (HS-09, HS-10) — синтетика {shape[0]}×{shape[1]}\n"
        f"candidates={int(m4_result['candidate'].sum())}, "
        f"bg_undefined={int(m4_result['bg_undefined'].sum())}, "
        f"crowded={int(m4_result['crowded_window'].sum())}, "
        f"T11_corr={int(m4_result['t11_corrected_mask'].sum())}",
        fontsize=14, fontweight="bold",
    )

    t4_lim = _robust_limits(t4)

    # Строка 0: физика
    _panel(axes[0, 0], t4, "T4 (I04, K)", cmap="inferno",
           vmin=t4_lim[0], vmax=t4_lim[1], fig=fig)
    t11 = m4_result.get("T11_raw")
    _panel(axes[0, 1], t11, "T11 (I05, K)", cmap="gray_r", fig=fig)
    if t11 is not None:
        _panel(axes[0, 2], t4 - t11, "ΔT = T4 − T11 (K)", cmap="coolwarm",
               vmin=-5, vmax=35, fig=fig)
    else:
        _panel(axes[0, 2], None, "ΔT", no_data=True)
    t11_corr = m4_result.get("t11_corrected")
    t11_corr_mask = m4_result.get("t11_corrected_mask")
    if t11_corr is not None and t11 is not None:
        diff = t11_corr - t11
        _panel(axes[0, 3], diff, "ΔT11 (T11_corr − T11_raw, K)",
               cmap="coolwarm",
               vmin=min(-0.01, float(np.nanmin(diff))),
               vmax=0.0, fig=fig)
    else:
        _panel(axes[0, 3], None, "ΔT11", no_data=True)

    # Строка 1: фон и остатки — КЛЮЧ: background (не background_block)
    _panel(axes[1, 0], m4_result["background"], "background_block (K)",
           cmap="inferno", vmin=t4_lim[0], vmax=t4_lim[1], fig=fig)
    _panel(axes[1, 1], m4_result["background_window"], "background_window (K)",
           cmap="inferno", vmin=t4_lim[0], vmax=t4_lim[1], fig=fig)
    r_lim = _robust_limits(m4_result["r_win"], symmetric=True, default=(-10, 10))
    _panel(axes[1, 2], m4_result["r_block"], "r_block (K)", cmap="coolwarm",
           vmin=r_lim[0], vmax=r_lim[1], fig=fig)
    _panel(axes[1, 3], m4_result["r_win"], "r_win (K)", cmap="coolwarm",
           vmin=r_lim[0], vmax=r_lim[1], fig=fig)

    # Строка 2: шум, рычаг, веса
    _panel(axes[2, 0], m4_result["sigma"], "sigma (блочный s_b, K)",
           cmap="viridis", fig=fig)
    _panel(axes[2, 1], m4_result["s_i"], "s_i = s·√(1+h)", cmap="viridis",
           fig=fig)
    _panel(axes[2, 2], m4_result["h"], "рычаг h", cmap="plasma", fig=fig)
    _panel(axes[2, 3], m4_result["weights"], "веса Тьюки",
           cmap="viridis", vmin=0, vmax=1, fig=fig)

    # Строка 3: z, флаги
    _panel(axes[3, 0], m4_result["z"], "z (блочное)", cmap="magma",
           vmin=-2, vmax=10, fig=fig)
    _panel(axes[3, 1], m4_result["z_window"], "z_window (оконное)",
           cmap="magma", vmin=-2, vmax=10, fig=fig)

    cand = m4_result["candidate"]
    cat = np.zeros(shape, dtype=np.uint8)
    cat[cand] = 1
    cat[m4_result["bg_undefined"] & cand] = 2
    cat[m4_result["crowded_window"] & cand] = 3
    if t11_corr_mask is not None:
        cat[t11_corr_mask & cand] = 4
    cmap_flags = mcolors.ListedColormap(
        ["#2a2a2a", "#ffcc00", "#1f77b4", "#9467bd", "#2ca02c"])
    im = axes[3, 2].imshow(cat, cmap=cmap_flags, vmin=0, vmax=4,
                           interpolation="nearest", aspect="auto")
    axes[3, 2].set_title(
        "M4 флаги (0=фон, 1=канд, 2=bg_undef, 3=crowded, 4=T11корр)", fontsize=9)
    axes[3, 2].set_axis_off()
    cbar = fig.colorbar(im, ax=axes[3, 2], fraction=0.046, pad=0.02,
                        ticks=[0, 1, 2, 3, 4])
    cbar.ax.set_yticklabels(["фон", "канд", "bgU", "crw", "T11"], fontsize=8)

    # Строка 4: гистограммы и сводка
    ax = axes[4, 0]
    z_blk = m4_result["z"]
    v = z_blk[np.isfinite(z_blk)]
    if v.size:
        ax.hist(v, bins=80, range=(-3, 8), color="#7570b3", alpha=0.85)
        ax.set_yscale("log")
        ax.axvline(m4_result["z_sieve"], color="orange", ls="--",
                   label=f"z_sieve={m4_result['z_sieve']:.2f}")
        ax.axvline(m4_result["z_significant"], color="red", ls="-",
                   label=f"z_sig={m4_result['z_significant']:.2f}")
        ax.legend(fontsize=8)
    ax.set_title("z block (лог. шкала)", fontsize=10)

    ax = axes[4, 1]
    z_win = m4_result["z_window"]
    v = z_win[cand & np.isfinite(z_win)]
    if v.size:
        ax.hist(v, bins=60, range=(-2, 50), color="#d95f02", alpha=0.85)
        ax.set_yscale("log")
        ax.axvline(m4_result["z_significant"], color="red", ls="-")
    ax.set_title("z_window (кандидаты)", fontsize=10)

    ax = axes[4, 2]
    cand_mask = np.isfinite(m4_result["z_window"]) & cand
    ys, xs = np.nonzero(cand_mask)
    if ys.size:
        step = max(1, ys.size // 2000)
        ax.scatter(m4_result["r_win"][ys[::step], xs[::step]],
                   m4_result["z_window"][ys[::step], xs[::step]],
                   s=6, alpha=0.6, c="crimson", edgecolors="black",
                   linewidths=0.3)
    ax.set_title("r_win vs z_window (кандидаты)", fontsize=10)
    ax.set_xlabel("r_win, K")
    ax.set_ylabel("z_window")

    ax = axes[4, 3]
    ax.set_axis_off()
    lines = [
        f"T4_shape: {t4.shape}",
        f"candidate: {int(cand.sum())}",
        f"bg_undefined: {int(m4_result['bg_undefined'].sum())}",
        f"crowded_window: {int(m4_result['crowded_window'].sum())}",
        f"t11_corrected: {int(t11_corr_mask.sum()) if t11_corr_mask is not None else 0}",
        f"z_sieve: {m4_result['z_sieve']:.3f}",
        f"z_significant: {m4_result['z_significant']:.3f}",
        f"block_size: {m4_result['block_size']}",
        f"blocks: {len(m4_result['betas'])}",
    ]
    ax.text(0.02, 0.98, "\n".join(lines),
            ha="left", va="top", fontsize=10, family="monospace",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#ccc"))

    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[M4] сохранён {out_path.name}")


def plot_ground_truth(m4_result: dict[str, Any], gt_fires: list[dict],
                      out_path: Path) -> None:
    t4 = m4_result["T4"]
    cand = m4_result["candidate"]
    z_win = m4_result["z_window"]

    fig, axes = plt.subplots(1, 3, figsize=(20, 7), constrained_layout=True)
    fig.suptitle("Синтетика: истинные пожары vs кандидаты M4",
                 fontsize=13, fontweight="bold")

    t4_lim = _robust_limits(t4)

    axes[0].imshow(t4, cmap="inferno", vmin=t4_lim[0], vmax=t4_lim[1])
    for f in gt_fires:
        axes[0].plot(f["col"], f["row"], "o", mec="lime", mfc="none",
                     ms=14, mew=2.5)
        axes[0].text(f["col"] + 12, f["row"] - 12, f["name"],
                     color="lime", fontsize=9, fontweight="bold")
    axes[0].set_title("T4 + истинные пожары (зелёные круги)")
    axes[0].set_axis_off()

    axes[1].imshow(t4, cmap="inferno", vmin=t4_lim[0], vmax=t4_lim[1])
    ys, xs = np.nonzero(cand)
    if ys.size:
        axes[1].scatter(xs, ys, s=8, c="#ffcc00", edgecolors="black",
                        linewidths=0.3, label=f"кандидаты ({len(ys)})")
    for f in gt_fires:
        axes[1].plot(f["col"], f["row"], "o", mec="lime", mfc="none",
                     ms=16, mew=2.5)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].set_title(f"M4 candidates={len(ys)} vs true fires={len(gt_fires)}")
    axes[1].set_axis_off()

    z_lim = _robust_limits(z_win, default=(-2, 10))
    if not np.isfinite(z_win).any():
        axes[2].text(0.5, 0.5, "z_window нет", ha="center", va="center")
    else:
        im = axes[2].imshow(z_win, cmap="magma", vmin=-2,
                            vmax=min(z_lim[1], 30))
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02)
    axes[2].set_title("z_window")
    axes[2].set_axis_off()

    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[M4] сохранён {out_path.name}")


def plot_diagnostics(m4_result: dict[str, Any], out_path: Path) -> None:
    t11_raw = m4_result.get("T11_raw")
    t11_corr = m4_result.get("t11_corrected")
    t11_mask = m4_result.get("t11_corrected_mask")
    sigma = m4_result.get("sigma")
    s_i = m4_result.get("s_i")
    blocks = m4_result.get("betas", [])

    fig, axes = plt.subplots(2, 4, figsize=(22, 10), constrained_layout=True)
    fig.suptitle("M4: T11 коррекция, шум, параметры блоков",
                 fontsize=13, fontweight="bold")

    _panel(axes[0, 0], t11_raw, "T11 raw", cmap="gray_r", fig=fig)
    _panel(axes[0, 1], t11_corr, "T11 corrected", cmap="gray_r", fig=fig)
    if t11_corr is not None and t11_raw is not None:
        diff = t11_corr - t11_raw
        dmin = float(np.nanmin(diff)) if np.isfinite(diff).any() else -1.0
        _panel(axes[0, 2], diff, "ΔT11 (корр − raw)",
               cmap="coolwarm", vmin=min(dmin, -0.01), vmax=0.0, fig=fig)
        if t11_mask is not None and t11_mask.any():
            ys, xs = np.nonzero(t11_mask)
            step = max(1, ys.size // 2000)
            axes[0, 2].scatter(xs[::step], ys[::step], s=3, c="lime", alpha=0.5)
    else:
        _panel(axes[0, 2], None, "ΔT11", no_data=True)

    if sigma is not None and s_i is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(np.isfinite(sigma) & (sigma > 0),
                             s_i / sigma, np.nan)
        _panel(axes[0, 3], ratio, "s_i / sigma = √(1+h)",
               cmap="magma", fig=fig)
    else:
        _panel(axes[0, 3], None, "s_i/σ", no_data=True)

    if blocks:
        shape = m4_result["T4"].shape
        rows, cols = shape
        r0s = sorted(set(int(b[0]) for b in blocks))
        block_size = (min(r0s[i + 1] - r0s[i] for i in range(len(r0s) - 1))
                      if len(r0s) >= 2 else max(8, min(rows, cols) // 16))
        block_size = max(8, int(block_size))
        n_betas = len(blocks[0]) - 3
        br_n = int(math.ceil(rows / block_size))
        bc_n = int(math.ceil(cols / block_size))
        for idx, (key, title) in enumerate([
            ("beta0", "β0 (intercept, K)"),
            ("beta1", "β1 (slope)"),
            ("scale", "scale блока (K)"),
        ]):
            ax = axes[1, idx]
            grid = np.full((br_n, bc_n), np.nan, np.float32)
            for b in blocks:
                br = min(br_n - 1, int(b[0]) // block_size)
                bc = min(bc_n - 1, int(b[1]) // block_size)
                if key == "beta0":
                    grid[br, bc] = float(b[2])
                elif key == "beta1":
                    grid[br, bc] = float(b[3]) if n_betas >= 2 else np.nan
                else:
                    grid[br, bc] = float(b[-1])
            vmin, vmax = _robust_limits(grid)
            im = ax.imshow(grid, cmap="viridis", vmin=vmin, vmax=vmax,
                           extent=[0, cols, rows, 0], aspect="auto",
                           interpolation="nearest")
            ax.set_title(title, fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    else:
        for i in range(3):
            _panel(axes[1, i], None, f"β-карта {i}", no_data=True)

    ax = axes[1, 3]
    ax.set_axis_off()
    b0_mean = (float(np.mean([b[2] for b in blocks]))
               if blocks else float("nan"))
    b1_mean = (float(np.mean([b[3] for b in blocks]))
               if blocks and len(blocks[0]) > 4 else float("nan"))
    scale_mean = (float(np.mean([b[-1] for b in blocks]))
                  if blocks else float("nan"))
    lines = [
        f"blocks: {len(blocks)}",
        f"β0_mean: {b0_mean:.2f}  (ожидание 72.1)",
        f"β1_mean: {b1_mean:.3f}  (ожидание 0.758)",
        f"scale_mean: {scale_mean:.3f}  (ожидание ~0.45)",
        f"T11_corr count: {int(t11_mask.sum()) if t11_mask is not None else 0}",
    ]
    ax.text(0.02, 0.98, "\n".join(lines),
            ha="left", va="top", fontsize=10, family="monospace",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#ccc"))

    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[M4] сохранён {out_path.name}")


def save_candidates_csv(m4_result: dict[str, Any], gt_fires: list[dict],
                        out_csv: Path, top_k=2000) -> None:
    cand = m4_result["candidate"]
    ys, xs = np.nonzero(cand)
    if ys.size == 0:
        print("[M4] нет кандидатов — CSV не сохранён")
        return
    z_win = m4_result["z_window"]
    s_vals = np.where(np.isfinite(z_win[ys, xs]), z_win[ys, xs], -np.inf)
    order = np.argsort(s_vals)[::-1][:top_k]

    gt_set = set()
    for f in gt_fires:
        r0, c0 = f["row"], f["col"]
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                gt_set.add((r0 + dr, c0 + dc))

    def _f(arr, r, c, spec):
        if arr is None:
            return ""
        v = float(arr[r, c])
        return format(v, spec) if math.isfinite(v) else ""

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "row", "col", "gt_fire",
            "T4", "bg_block", "bg_win", "r_block", "r_win",
            "sigma", "s_i", "h", "z_block", "z_win",
            "bg_undefined", "crowded_window", "t11_corrected",
        ])
        for idx in order:
            r, c = int(ys[idx]), int(xs[idx])
            w.writerow([
                r, c, int((r, c) in gt_set),
                _f(m4_result["T4"], r, c, ".2f"),
                _f(m4_result["background"], r, c, ".2f"),  # ← background
                _f(m4_result["background_window"], r, c, ".2f"),
                _f(m4_result["r_block"], r, c, ".3f"),
                _f(m4_result["r_win"], r, c, ".3f"),
                _f(m4_result["sigma"], r, c, ".3f"),
                _f(m4_result["s_i"], r, c, ".3f"),
                _f(m4_result["h"], r, c, ".4f"),
                _f(m4_result["z"], r, c, ".3f"),
                _f(m4_result["z_window"], r, c, ".3f"),
                int(bool(m4_result["bg_undefined"][r, c])),
                int(bool(m4_result["crowded_window"][r, c])),
                int(bool(m4_result["t11_corrected_mask"][r, c]))
                if "t11_corrected_mask" in m4_result else 0,
            ])
    print(f"[M4] сохранён {out_csv.name} ({len(order)} строк)")


# ============================================================================
# main
# ============================================================================
def main():
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "demo_m03_m04_synthetic"
    viz_dir = run_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Синтетическая сцена ===")
    scene = build_scene()
    shape = scene["shape"]
    print(f"    shape: {shape}")
    print(f"    GT fires: {len(scene['gt_fires'])}")
    for f in scene["gt_fires"]:
        print(f"      {f['name']}: (r={f['row']}, c={f['col']}), "
              f"ΔT4={f['dt4']:+.1f} K, ΔT11={f['dt11']:+.2f} K")

    np.savez_compressed(run_dir / "m3_scene.npz", **scene["m01"])

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cldmsk_path = td / "cldmsk.nc"
        save_fake_cldmsk(cldmsk_path, scene["cloud_750"])

        m01_path = td / "m01.npz"
        m02_path = td / "m02.npz"
        np.savez_compressed(m01_path, **scene["m01"])
        np.savez_compressed(m02_path, **scene["m02"])

        print("\n=== 2. M3 (HS-07) ===")
        granule_m2 = {
            "granule_id": "SYNTH.GRANULE.001",
            "platform": "NOAA20",
            "view": "I",
            "m01_path": str(m01_path),
            "output_path": str(m02_path),
            "cldmsk_path": str(cldmsk_path),
        }
        masks, counters = m03_surface._process_granule(
            granule_m2, td, forest_path=None,
            bimodality_ratio=0.5, l1b_root=td,
        )
        print(f"    cloud: {counters['cloud']}")
        print(f"    cloud_edge: {counters['cloud_edge']}")
        print(f"    cloud_source: {counters['cloud_source']}")
        print(f"    water: {counters['water']}")
        print(f"    water_adjacent: {counters['water_adjacent']}")
        print(f"    snow: {counters['snow']}, "
              f"otsu={counters['snow_meta'].get('otsu')}")
        print(f"    forest: {counters['forest']} "
              f"(unknown={counters['forest_unknown']})")
        print(f"    background_clear: {counters['background_clear']}")
        print(f"    z11_is_proxy: {counters['z11_is_proxy']}")

        np.savez_compressed(run_dir / "m3_masks.npz", **masks)
        plot_m3_masks(masks, counters, viz_dir / "m3_masks.png")

        print("\n=== 3. M4 (HS-09, HS-10) ===")
        eligible = masks["background_clear"].astype(bool)
        t4_arr = scene["m01"]["I04_bt"]
        t11_arr = scene["m01"]["I05_bt"]
        m13_arr = scene["m01"]["M13_bt_on_I"]

        result = m4.estimate_background(
            t4=t4_arr,
            predictors=m13_arr,
            eligible=eligible,
            block_size=64,
            max_iter=10, tol=0.01,
            subsample=64,
            n_min=32,
            max_window=31,
            eps0=1.0,
            pixel_share=1.0 / 3.0,
            sieve_multiplier=100.0,
            crowded_fraction=0.25,
            t11=t11_arr,
            t11_pred_idx=-1,
            r_mid=10.5,
        )

        result["T4"] = t4_arr.astype(np.float32)
        result["T11_raw"] = t11_arr.astype(np.float32)
        result["block_size"] = 64

        n_cand = int(result["candidate"].sum())
        n_bgu = int(result["bg_undefined"].sum())
        n_crw = int(result["crowded_window"].sum())
        n_t11 = int(result["t11_corrected_mask"].sum())
        print(f"    candidates: {n_cand}")
        print(f"    bg_undefined: {n_bgu}")
        print(f"    crowded_window: {n_crw}")
        print(f"    t11_corrected: {n_t11}")
        print(f"    z_sieve: {result['z_sieve']:.3f}")
        print(f"    z_significant: {result['z_significant']:.3f}")

        np.savez_compressed(
            run_dir / "m4_result.npz",
            **{k: v for k, v in result.items()
               if isinstance(v, np.ndarray)},
        )

        print("\n=== 4. Визуализация ===")
        plot_m4_overview(result, scene["gt_fires"],
                         viz_dir / "m4_overview.png")
        plot_ground_truth(result, scene["gt_fires"],
                          viz_dir / "m4_ground_truth.png")
        plot_diagnostics(result, viz_dir / "m4_diagnostics.png")
        save_candidates_csv(result, scene["gt_fires"],
                            viz_dir / "m4_top_candidates.csv")

        print("\n=== 5. Проверка обнаружения ===")
        cand = result["candidate"]
        print(f"    {'name':<20} {'row':>5} {'col':>5} {'found':>6} "
              f"{'z_win':>8} {'bgU':>5} {'crw':>5} {'t11':>5}")
        gt_found = 0
        for f in scene["gt_fires"]:
            r, c = f["row"], f["col"]
            found = bool(cand[r, c])
            if found:
                gt_found += 1
            z_w = float(result["z_window"][r, c]) if np.isfinite(
                result["z_window"][r, c]) else float("nan")
            print(f"    {f['name']:<20} {r:>5} {c:>5} "
                  f"{str(found):>6} {z_w:>8.2f} "
                  f"{int(bool(result['bg_undefined'][r, c])):>5} "
                  f"{int(bool(result['crowded_window'][r, c])):>5} "
                  f"{int(bool(result['t11_corrected_mask'][r, c])):>5}")
        print(f"\n    Итого: найдено {gt_found}/{len(scene['gt_fires'])} "
              f"истинных пожаров")

        gt_records = []
        for f in scene["gt_fires"]:
            r, c = f["row"], f["col"]
            gt_records.append({
                "name": f["name"],
                "row": r, "col": c,
                "dt4": f["dt4"],
                "dt11": f["dt11"],
                "found": bool(cand[r, c]),
                "z_window": float(result["z_window"][r, c])
                if np.isfinite(result["z_window"][r, c]) else None,
                "bg_undefined": bool(result["bg_undefined"][r, c]),
                "crowded_window": bool(result["crowded_window"][r, c]),
                "t11_corrected": bool(result["t11_corrected_mask"][r, c]),
            })

        summary = {
            "shape": list(shape),
            "scene": {
                "n_gt_fires": len(scene["gt_fires"]),
                "water_pixels": int(scene["water_gt"].sum()),
                "snow_pixels": int(scene["snow_gt"].sum()),
                "cloud_pixels_750m": int(scene["cloud_750"].astype(bool).sum()),
            },
            "m3": {
                "cloud": counters["cloud"],
                "cloud_edge": counters["cloud_edge"],
                "cloud_source": counters["cloud_source"],
                "water": counters["water"],
                "water_adjacent": counters["water_adjacent"],
                "snow": counters["snow"],
                "forest": counters["forest"],
                "forest_unknown": counters["forest_unknown"],
                "background_clear": counters["background_clear"],
            },
            "m4": {
                "candidates": n_cand,
                "bg_undefined": n_bgu,
                "crowded_window": n_crw,
                "t11_corrected": n_t11,
                "z_sieve": float(result["z_sieve"]),
                "z_significant": float(result["z_significant"]),
                "blocks": len(result["betas"]),
            },
            "gt_detection": {
                "found": gt_found,
                "total": len(scene["gt_fires"]),
                "frac": gt_found / len(scene["gt_fires"]),
                "records": gt_records,
            },
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(f"\n=== Готово. Результаты: {run_dir} ===")
        print(f"    viz/m3_masks.png")
        print(f"    viz/m4_overview.png")
        print(f"    viz/m4_ground_truth.png")
        print(f"    viz/m4_diagnostics.png")
        print(f"    viz/m4_top_candidates.csv")
        print(f"    summary.json")


if __name__ == "__main__":
    main()