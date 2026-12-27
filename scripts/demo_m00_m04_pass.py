"""M0 -> M1 -> M2 -> M2-pass2 -> M3 -> M4 по расширенному AOI VIIRS.

NEW:
- M2 pass 2 (bow-tie + mixed_saturation) регистрируется после M3 (нужен z11);
- расширенное логирование: cloud_source, n_bad_scan_rows;
- composite 5×4 overview с 7 категориями M2 (включая bowtie/mixed).

Запуск:
    python scripts/run_m00_m04_wide.py --bbox 130 42 140 49 --hours 6
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from viirs_slstr_hotspots.pipeline import (
    m00_load, m01_radiometry, m02_masks, m03_surface, m04_background,
)
from viirs_slstr_hotspots.runner import Runner

try:
    from viirs_slstr_hotspots.config import load_config
except Exception:
    load_config = None


DEFAULT_BBOX = (130.0, 42.0, 140.0, 49.0)  # Приморский край
DEFAULT_START = "2024-07-01T00:00:00Z"
DEFAULT_END = "2024-07-01T06:00:00Z"
DEFAULT_PLATFORMS = ["NOAA20", "NOAA21"]

plt.rcParams["axes.unicode_minus"] = False


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.captureWarnings(True)
    logging.getLogger("py.warnings").setLevel(logging.ERROR)
    logging.getLogger("viirs_slstr_hotspots").setLevel(logging.INFO)
    logging.getLogger("earthaccess").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return logging.getLogger("run_m00_m04_wide")


def make_cfg(data_root: Path, forest_mask: Path | None) -> Any:
    if load_config is not None:
        try:
            cfg = load_config()
            if hasattr(cfg, "deployment"):
                updates: dict[str, Any] = {"data_root": str(data_root)}
                if forest_mask is not None and forest_mask.is_file():
                    updates["forest_mask_file"] = str(forest_mask)
                if hasattr(cfg.deployment, "model_copy"):
                    cfg.deployment = cfg.deployment.model_copy(update=updates)
                else:
                    for k, v in updates.items():
                        setattr(cfg.deployment, k, v)
            return cfg
        except Exception as exc:
            logging.getLogger("run_m00_m04_wide").warning(
                "load_config() не сработал (%s), использую fallback-конфиг", exc
            )
    return SimpleNamespace(
        deployment=SimpleNamespace(
            data_root=str(data_root),
            forest_mask_file=str(forest_mask) if (forest_mask and forest_mask.is_file()) else None,
        ),
        output=SimpleNamespace(planck_t_min=150.0, planck_t_max=400.0, planck_t_step=0.1),
        compute=SimpleNamespace(irls_max_iter=10, irls_tol=0.01, regression_subsample=64),
        algorithm=SimpleNamespace(
            eps0=1.0, sieve_multiplier=100.0, crowded_window_frac=0.25,
            test_shares=SimpleNamespace(pixel=1.0 / 3.0),
            max_window_viirs_i=31, max_window_viirs_m=21, ndsi_bimodal_ratio=0.5,
            scan_filter=True, scan_rows=32, scan_threshold_z=2.5, scan_min_abs=0.5,
            surface={},
        ),
        m02=SimpleNamespace(
            folded_i4_k=208.0, saturated_i4_k=367.0,
            mixed_saturation_z11_threshold=0.0, bowtie_scan_rows=32,
        ),
    )


def write_wide_polygon(polygon_path: Path, *, bbox, start_time, end_time,
                       platforms, resolutions, log) -> None:
    lon_min, lat_min, lon_max, lat_max = bbox
    payload = {
        "polygon": {"type": "Polygon", "coordinates": [[
            [lon_min, lat_min], [lon_max, lat_min], [lon_max, lat_max],
            [lon_min, lat_max], [lon_min, lat_min],
        ]]},
        "start_time": start_time, "end_time": end_time,
        "platforms": platforms, "resolutions": resolutions,
    }
    polygon_path.parent.mkdir(parents=True, exist_ok=True)
    polygon_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("AOI: bbox=[%.2f,%.2f,%.2f,%.2f] %s..%s %s",
             lon_min, lat_min, lon_max, lat_max, start_time, end_time, platforms)


def start_download_watcher(l1b_dir: Path, log: logging.Logger, interval_sec: int = 30) -> threading.Event:
    stop_event = threading.Event()

    def _watch() -> None:
        last_state: tuple | None = None
        while not stop_event.wait(interval_sec):
            if not l1b_dir.exists():
                continue
            nc_files = [p for p in l1b_dir.rglob("*.nc") if p.is_file()]
            partials = [p for p in l1b_dir.rglob("partial*") if p.is_file()]
            nc_mb = sum(p.stat().st_size for p in nc_files) / 1e6
            state = (len(nc_files), round(nc_mb), tuple(sorted(p.name for p in partials)))
            if state == last_state:
                continue
            last_state = state
            if partials:
                part_str = ", ".join(f"{p.name}={p.stat().st_size / 1e6:.1f}MB" for p in partials[:3])
                log.info("[M00 монитор] .nc=%d (%.1f МБ) | качается: %s",
                         len(nc_files), nc_mb, part_str)
            else:
                log.info("[M00 монитор] .nc=%d (%.1f МБ)", len(nc_files), nc_mb)

    threading.Thread(target=_watch, daemon=True).start()
    return stop_event


def wrap_step(name: str, func, log: logging.Logger, watcher_dir: Path | None = None):
    def _wrapped(cfg, inputs, outputs, journal, quality):
        log.info(">>> Старт %s", name.upper())
        t0 = time.perf_counter()
        stop_watch = start_download_watcher(watcher_dir, log) if watcher_dir else None
        try:
            res = func(cfg=cfg, inputs=inputs, outputs=outputs, journal=journal, quality=quality)
        finally:
            if stop_watch is not None:
                stop_watch.set()
        dt = time.perf_counter() - t0
        ok = bool(res.get("ok")) if isinstance(res, dict) else False
        payload = res.get("result", {}) if isinstance(res, dict) else {}
        granules = payload.get("granules", [])
        n_err = sum(1 for g in granules if g.get("error_code"))
        log.info("<<< %s завершён за %.1f с (ok=%s, гранул=%d, ошибок=%d)",
                 name.upper(), dt, ok, len(granules), n_err)
        return res

    return _wrapped


def _run_m02_pass2(cfg, inputs, outputs, journal, quality):
    """Второй проход M2 (bow-tie + mixed_saturation) после M3 (нужен z11)."""
    log = logging.getLogger("run_m00_m04_wide")
    log.info(">>> Старт M02-PASS2 (bow-tie + mixed_saturation)")

    m02_path = inputs.get("m02")
    m03_path = inputs.get("m03")
    if m02_path is None or not m02_path.is_file():
        raise ValueError("M02-PASS2: нет m02.json")
    if m03_path is None or not m03_path.is_file():
        raise ValueError("M02-PASS2: нет m03.json")

    m02_meta = json.loads(m02_path.read_text(encoding="utf-8"))
    m03_meta = json.loads(m03_path.read_text(encoding="utf-8"))
    m03_by_gid = {g["granule_id"]: g for g in m03_meta.get("granules", [])
                  if "granule_id" in g}

    run_dir = m02_path.parent
    granules_for_pass2: list[dict[str, Any]] = []
    for g2 in m02_meta.get("granules", []):
        if g2.get("error_code"):
            continue
        gid = g2["granule_id"]
        g3 = m03_by_gid.get(gid)
        if not g3:
            continue
        m03_path_g = g3.get("output_path")
        if not m03_path_g:
            continue
        m03_path_p = Path(m03_path_g)
        if not m03_path_p.is_absolute():
            m03_path_p = run_dir / m03_path_p
        if not m03_path_p.is_file():
            continue
        try:
            with np.load(m03_path_p, allow_pickle=False) as d:
                if "z11" not in d:
                    continue
                z11_arr = np.asarray(d["z11"])
        except Exception:
            continue

        mask_path = g2.get("output_path") or g2.get("mask_path")
        m01_path = g2.get("m01_path")
        if not mask_path or not m01_path:
            continue
        granules_for_pass2.append({
            "mask_path": str(mask_path),
            "m01_path": str(m01_path),
            "z11": z11_arr,
            "platform": g2.get("platform") or "NOAA20",
        })

    if not granules_for_pass2:
        log.warning("M02-PASS2: нечего обрабатывать (0 гранул с z11)")
        for path in outputs.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "status": "ok", "pass": 2, "granules": 0,
                "reason": "no_input",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "result": {"granules": 0, "status": "ok"}}

    res = m02_masks.run_second_pass(cfg, granules_for_pass2, journal, quality)
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "status": "ok", "pass": 2,
            "granules": len(granules_for_pass2),
            "bowtie_zones_cached": res.get("bowtie_zones_cached", 0),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("<<< M02-PASS2 завершён: %d гранул", len(granules_for_pass2))
    return {"ok": True, "result": {"granules": len(granules_for_pass2), "status": "ok"}}


# ============================================================================
# Визуализация
# ============================================================================
def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_npz(path_raw: str | None, run_dir: Path) -> dict[str, np.ndarray]:
    if not path_raw:
        return {}
    p = Path(path_raw)
    if not p.is_absolute():
        p = run_dir / p
    if not p.is_file():
        return {}
    try:
        with np.load(p, allow_pickle=False) as ds:
            return {k: np.asarray(ds[k]) for k in ds.files}
    except Exception:
        return {}


def _downsample_2d(arr: np.ndarray, max_dim: int = 1024) -> tuple[np.ndarray, int]:
    if arr.ndim != 2:
        return arr, 1
    r, c = arr.shape
    step = max(1, int(math.ceil(max(r, c) / float(max_dim))))
    return (arr[::step, ::step] if step > 1 else arr), step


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


def _safe_float(value: Any) -> float | None:
    try:
        v = float(value)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def _m2_composite(m2: dict[str, np.ndarray], shape) -> np.ndarray | None:
    """0=ок, 1=not_suit, 2=fill, 3=folded, 4=sat, 5=bowtie, 6=mixed_sat."""
    vis = np.zeros(shape, dtype=np.uint8)
    have_any = False
    suit = m2.get("suitability")
    if suit is not None and suit.shape == shape:
        vis[~suit] = 1
        have_any = True
    for key, bit in (
        ("fill_mask", 2), ("folded", 3), ("saturated", 4),
        ("bowtie_duplicate", 5), ("mixed_saturation", 6),
    ):
        arr = m2.get(key)
        if arr is not None and arr.shape == shape:
            vis[arr] = bit
            have_any = True
    return vis if have_any else None


def _flags_composite(m4: dict[str, np.ndarray], shape) -> np.ndarray | None:
    cand = m4.get("candidate")
    if cand is None or cand.shape != shape:
        return None
    vis = np.zeros(shape, dtype=np.uint8)
    vis[cand] = 1
    for key, bit in (("bg_undefined", 2), ("crowded_window", 3), ("t11_corrected_mask", 4)):
        arr = m4.get(key)
        if arr is not None and arr.shape == shape:
            vis[arr & cand] = bit
    return vis


def _surface_rgb(m3: dict[str, np.ndarray], shape) -> np.ndarray | None:
    have = False
    rgb = np.full((*shape, 3), 0.15, dtype=np.float32)
    water = m3.get("water")
    if water is not None and water.shape == shape:
        rgb[water] = [0.15, 0.35, 0.95]
        have = True
    forest = m3.get("forest")
    if forest is not None and forest.shape == shape:
        rgb[forest] = [0.1, 0.5, 0.1]
        have = True
    snow = m3.get("snow")
    if snow is not None and snow.shape == shape:
        rgb[snow] = [0.95, 0.95, 0.95]
        have = True
    cloud = m3.get("cloud")
    if cloud is not None and cloud.shape == shape:
        rgb[cloud] = 0.65 * rgb[cloud] + 0.35 * np.array([0.85, 0.85, 0.95], dtype=np.float32)
        have = True
    return np.clip(rgb, 0.0, 1.0) if have else None


def _show_panel(ax, arr, *, title, cmap="viridis", vmin=None, vmax=None,
                interpolation="nearest", cbar=True, fig=None, discrete=False,
                max_dim=1024):
    if arr is None or not isinstance(arr, np.ndarray) or arr.ndim != 2:
        ax.text(0.5, 0.5, f"{title}\nнет данных", ha="center", va="center",
                fontsize=10, transform=ax.transAxes)
        ax.set_axis_off()
        return
    d, step = _downsample_2d(arr, max_dim)
    if vmin is None or vmax is None:
        if discrete or arr.dtype == bool:
            lo, hi = 0.0, 1.0
        elif cmap in ("coolwarm", "bwr", "seismic"):
            lo, hi = _robust_limits(arr, symmetric=True)
        else:
            lo, hi = _robust_limits(arr)
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    im = ax.imshow(d, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation=interpolation, aspect="auto")
    suffix = f" (шаг {step})" if step > 1 else ""
    ax.set_title(title + suffix, fontsize=10)
    ax.set_axis_off()
    if cbar and fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def _plot_granule_overview(
    gid: str, view: str,
    m1, m2, m3, m4, g4, out_path: Path, log: logging.Logger,
) -> None:
    t4 = m4.get("T4")
    if t4 is None:
        t4 = m1.get("I04_bt") if view != "M" else m1.get("I04_bt_on_M")
    if t4 is None or t4.ndim != 2:
        log.warning("[%s] нет T4 для overview", gid)
        return
    shape = t4.shape

    t11 = m1.get("I05_bt") if view != "M" else m1.get("M15_bt")
    delta_t = (t4.astype(np.float32) - t11.astype(np.float32)) if (
        t11 is not None and isinstance(t11, np.ndarray) and t11.shape == shape
    ) else None
    glint = m1.get("glint_i") if view != "M" else m1.get("glint_m")

    cloud = m3.get("cloud") if m3.get("cloud") is not None and m3.get("cloud").shape == shape else None
    z11 = m3.get("z11") if m3.get("z11") is not None and m3.get("z11").shape == shape else None
    surface_rgb = _surface_rgb(m3, shape)
    m2_comp = _m2_composite(m2, shape)
    flags_comp = _flags_composite(m4, shape)

    bg_block = m4.get("background_block")
    bg_win = m4.get("background_window")
    r_block = m4.get("r_block")
    r_win = m4.get("r_win")
    sigma = m4.get("sigma")
    s_i = m4.get("s_i")
    h_map = m4.get("h")
    weights = m4.get("weights")
    z_block = m4.get("z")
    z_win = m4.get("z_window")
    bad_scan = m4.get("bad_scan_rows")

    fig, axes = plt.subplots(5, 4, figsize=(22, 22), constrained_layout=True)
    fig.suptitle(
        f"Гранула {gid}  |  вид {view}  |  {shape[0]}×{shape[1]}",
        fontsize=15, fontweight="bold",
    )

    t4_lim = _robust_limits(t4)

    # Строка 0: физика
    _show_panel(axes[0, 0], t4, title="T4 (I04/M13, K)", cmap="inferno",
                vmin=t4_lim[0], vmax=t4_lim[1], fig=fig)
    _show_panel(axes[0, 1], t11, title="T11 (I05/M15, K)", cmap="gray_r", fig=fig)
    _show_panel(axes[0, 2], delta_t, title="ΔT = T4 − T11 (K)", cmap="coolwarm",
                vmin=-5, vmax=35, fig=fig)
    _show_panel(axes[0, 3], glint, title="glint (deg)", cmap="viridis",
                vmin=0, vmax=160, fig=fig)

    # Строка 1: M2/M3
    if m2_comp is not None:
        cmap_m2 = mcolors.ListedColormap(
            ["#2a2a2a", "#999999", "#1f77b4", "#9467bd", "#d62728",
             "#ff7f0e", "#2ca02c"])
        d, _ = _downsample_2d(m2_comp)
        im = axes[1, 0].imshow(d, cmap=cmap_m2, vmin=0, vmax=6,
                               interpolation="nearest", aspect="auto")
        axes[1, 0].set_title(
            "M2: 0=ok,1=not_suit,2=fill,3=folded,4=sat,5=bowtie,6=mixed",
            fontsize=9)
        axes[1, 0].set_axis_off()
        fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.02,
                     ticks=[0, 1, 2, 3, 4, 5, 6])
    else:
        _show_panel(axes[1, 0], None, title="M2: маски")

    _show_panel(axes[1, 1], cloud, title="M3: cloud (CLDMSK)", cmap="gray",
                vmin=0, vmax=1, discrete=True, fig=fig)
    if surface_rgb is not None:
        d, _ = _downsample_2d(surface_rgb)
        axes[1, 2].imshow(d, aspect="auto")
        axes[1, 2].set_title("M3: вода/лес/снег/облако (RGB)", fontsize=10)
        axes[1, 2].set_axis_off()
    else:
        _show_panel(axes[1, 2], None, title="M3: RGB-композит")
    _show_panel(axes[1, 3], z11, title="M3: z11 (T11 аномалия)", cmap="coolwarm",
                vmin=_robust_limits(z11, symmetric=True)[0] if z11 is not None else None,
                vmax=_robust_limits(z11, symmetric=True)[1] if z11 is not None else None,
                fig=fig)

    # Строка 2: фон
    _show_panel(axes[2, 0], bg_block, title="background_block (K)", cmap="inferno",
                vmin=t4_lim[0], vmax=t4_lim[1], fig=fig)
    _show_panel(axes[2, 1], bg_win, title="background_window (K)", cmap="inferno",
                vmin=t4_lim[0], vmax=t4_lim[1], fig=fig)
    r_lim = _robust_limits(r_win if r_win is not None else r_block,
                           symmetric=True, default=(-10, 10))
    _show_panel(axes[2, 2], r_block, title="r_block (K)", cmap="coolwarm",
                vmin=r_lim[0], vmax=r_lim[1], fig=fig)
    _show_panel(axes[2, 3], r_win, title="r_win (K)", cmap="coolwarm",
                vmin=r_lim[0], vmax=r_lim[1], fig=fig)

    # Строка 3: шум/рычаг/веса
    _show_panel(axes[3, 0], sigma, title="sigma (блочный s_b, K)", cmap="viridis", fig=fig)
    _show_panel(axes[3, 1], s_i, title="s_i = s·√(1+h)", cmap="viridis", fig=fig)
    _show_panel(axes[3, 2], h_map, title="рычаг h", cmap="plasma", fig=fig)
    _show_panel(axes[3, 3], weights, title="веса Тьюки", cmap="viridis",
                vmin=0, vmax=1, fig=fig)

    # Строка 4: z, флаги, сводка
    z_lim = (-2.0, 10.0)
    _show_panel(axes[4, 0], z_block, title="z (блочное)", cmap="magma",
                vmin=z_lim[0], vmax=z_lim[1], fig=fig)
    _show_panel(axes[4, 1], z_win, title="z_window (оконное)", cmap="magma",
                vmin=z_lim[0], vmax=z_lim[1], fig=fig)

    if flags_comp is not None:
        cmap_fl = mcolors.ListedColormap(
            ["#2a2a2a", "#ffcc00", "#1f77b4", "#9467bd", "#2ca02c"])
        d, _ = _downsample_2d(flags_comp)
        im = axes[4, 2].imshow(d, cmap=cmap_fl, vmin=0, vmax=4,
                               interpolation="nearest", aspect="auto")
        axes[4, 2].set_title(
            "M4 флаги: 0=фон,1=канд,2=bgU,3=crw,4=T11корр", fontsize=9)
        axes[4, 2].set_axis_off()
        cbar = fig.colorbar(im, ax=axes[4, 2], fraction=0.046, pad=0.02,
                            ticks=[0, 1, 2, 3, 4])
        cbar.ax.set_yticklabels(["фон", "канд", "bgU", "crw", "T11"], fontsize=7)
    else:
        _show_panel(axes[4, 2], None, title="M4: флаги")

    ax_txt = axes[4, 3]
    ax_txt.set_axis_off()
    n_cand = int(g4.get("n_candidates", 0) or 0)
    bg_u = g4.get("bg_undefined_fraction", 0.0) or 0.0
    cr_w = g4.get("crowded_window_fraction", 0.0) or 0.0
    n_t11 = int(g4.get("n_t11_corrected", 0) or 0)
    z_s = _safe_float(g4.get("z_sieve"))
    z_sig = _safe_float(g4.get("z_significant"))
    mad_r = g4.get("mad_residual_to_t4")
    n_bad_scan = int(g4.get("n_bad_scan_rows", 0) or 0)
    bad_scan_frac = g4.get("bad_scan_fraction", 0.0) or 0.0
    blocks = g4.get("blocks", [])

    lines = [
        f"Granule: {gid[:50]}",
        f"View: {view}",
        f"Shape: {shape[0]} × {shape[1]}",
        "─" * 28,
        f"n_candidates: {n_cand}",
        f"bg_undefined: {bg_u:.4f}",
        f"crowded_window: {cr_w:.4f}",
        f"n_t11_corrected: {n_t11}",
        f"bad_scan_rows: {n_bad_scan} ({bad_scan_frac:.1%})",
        "─" * 28,
        f"z_sieve:       {_fmt(z_s, '.3f')}",
        f"z_significant: {_fmt(z_sig, '.3f')}",
        f"mad_res/T4:    {_fmt(mad_r, '.4f')}",
        f"blocks: {len(blocks)}",
        "─" * 28,
        "M2: fill / fold / sat / not_suit",
        f"   {int(m2.get('fill_mask').sum()) if m2.get('fill_mask') is not None else '—'}"
        f" / {int(m2.get('folded').sum()) if m2.get('folded') is not None else '—'}"
        f" / {int(m2.get('saturated').sum()) if m2.get('saturated') is not None else '—'}"
        f" / {int((~m2.get('suitability')).sum()) if m2.get('suitability') is not None else '—'}",
        "M3: cloud / water / snow / forest",
        f"   {int(cloud.sum()) if cloud is not None else '—'}"
        f" / {int(m3.get('water').sum()) if m3.get('water') is not None else '—'}"
        f" / {int(m3.get('snow').sum()) if m3.get('snow') is not None else '—'}"
        f" / {int(m3.get('forest').sum()) if m3.get('forest') is not None else '—'}",
    ]
    ax_txt.text(0.02, 0.98, "\n".join(lines),
                ha="left", va="top", fontsize=8, family="monospace",
                transform=ax_txt.transAxes,
                bbox=dict(boxstyle="round", facecolor="#f8f8f8", edgecolor="#cccccc"))

    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    log.info("[%s] %s", gid, out_path.name)


def _fmt(v, spec=".2f"):
    if v is None:
        return "—"
    try:
        return format(float(v), spec)
    except Exception:
        return "—"


def _plot_summary(summary: list[dict[str, Any]], out_path: Path, log: logging.Logger) -> None:
    if not summary:
        return
    ids = [r["granule_id"].split(".")[0] + "..." + r["granule_id"][-8:] for r in summary]
    x = np.arange(len(summary))

    fig, axes = plt.subplots(2, 3, figsize=(20, 10), constrained_layout=True)
    fig.suptitle(
        f"M0–M4 сводка по {len(summary)} гранулам  |  всего кандидатов: "
        f"{sum(int(r['n_candidates']) for r in summary)}",
        fontsize=13, fontweight="bold",
    )

    specs = [
        ("n_candidates", "Кандидаты M4", "#d95f02"),
        ("bg_undefined_fraction", "Доля bg_undefined", "#1f77b4"),
        ("crowded_window_fraction", "Доля crowded_window", "#9467bd"),
        ("n_t11_corrected", "T11 коррекций", "#2ca02c"),
        ("bad_scan_fraction", "Доля плохих сканов", "#d62728"),
    ]
    for ax, (key, title, color) in zip(axes.ravel(), specs):
        vals = [float(r.get(key, 0.0) or 0.0) for r in summary]
        ax.bar(x, vals, color=color)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x, ids, rotation=45, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    # Последняя панель пустая
    axes.ravel()[-1].set_axis_off()

    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    log.info("Сохранена %s", out_path.name)


def _plot_contact_sheet(viz_dir, m04_by_gid, m01_by_gid, summary, run_dir, log):
    if not summary:
        return
    n = len(summary)
    cols = min(4, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.5 * rows),
                             constrained_layout=True, squeeze=False)
    fig.suptitle(f"Контакт-лист: {n} гранул (T4 + кандидаты M4)",
                 fontsize=13, fontweight="bold")

    for i, rec in enumerate(summary):
        gid = rec["granule_id"]
        view = str(rec.get("view", "I"))
        ax = axes[i // cols, i % cols]
        g4 = m04_by_gid.get(gid, {})
        g1 = m01_by_gid.get(gid, {})
        m4 = _load_npz(g4.get("output_path"), run_dir)
        m1 = _load_npz(g1.get("output_path"), run_dir)
        t4 = m4.get("T4")
        if t4 is None:
            t4 = m1.get("I04_bt") if view != "M" else m1.get("I04_bt_on_M")
        if t4 is None or t4.ndim != 2:
            ax.text(0.5, 0.5, "T4 нет", ha="center", va="center")
            ax.set_axis_off()
            continue
        d, step = _downsample_2d(t4, max_dim=512)
        lo, hi = _robust_limits(t4)
        ax.imshow(d, cmap="inferno", vmin=lo, vmax=hi, aspect="auto")

        cand = m4.get("candidate")
        if cand is not None and cand.shape == t4.shape:
            ys, xs = np.nonzero(cand)
            if ys.size > 0:
                ys_d = ys // step
                xs_d = xs // step
                ax.scatter(xs_d, ys_d, s=10, c="lime", edgecolors="black",
                           linewidths=0.3, alpha=0.85)
        ax.set_title(
            f"{gid[:30]}...\nview={view}  cand={rec['n_candidates']}  "
            f"bad_scan={rec.get('bad_scan_fraction', 0):.2f}",
            fontsize=8,
        )
        ax.set_axis_off()
        del m4, m1
        gc.collect()

    for i in range(n, rows * cols):
        axes[i // cols, i % cols].set_axis_off()

    out = viz_dir / "contact_sheet.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info("Сохранён %s", out.name)


def _save_candidates_csv(gid, view, m4, m1, out_csv, top_k=1000):
    cand = m4.get("candidate")
    if cand is None or cand.ndim != 2 or not cand.any():
        return
    ys, xs = np.nonzero(cand)
    score = m4.get("z_window") if "z_window" in m4 else m4.get("z")
    if score is not None:
        s_vals = np.where(np.isfinite(score[ys, xs]), score[ys, xs], -np.inf)
        order = np.argsort(s_vals)[::-1][:top_k]
    else:
        order = np.arange(min(ys.size, top_k))

    lat = m1.get("lat_m" if view == "M" else "lat_i")
    lon = m1.get("lon_m" if view == "M" else "lon_i")

    def _f(arr, r, c, spec):
        if arr is None or arr.ndim < 2 or r >= arr.shape[0] or c >= arr.shape[1]:
            return ""
        v = float(arr[r, c])
        return format(v, spec) if math.isfinite(v) else ""

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "row", "col", "lat", "lon", "view",
            "T4", "background_block", "background_window",
            "r_block", "r_win", "sigma", "s_i", "z", "z_window",
            "h", "weights", "bg_undefined", "crowded_window", "t11_corrected",
        ])
        for idx in order:
            r, c = int(ys[idx]), int(xs[idx])
            writer.writerow([
                r, c,
                _f(lat, r, c, ".5f"), _f(lon, r, c, ".5f"), view,
                _f(m4.get("T4"), r, c, ".2f"),
                _f(m4.get("background_block"), r, c, ".2f"),
                _f(m4.get("background_window"), r, c, ".2f"),
                _f(m4.get("r_block"), r, c, ".3f"),
                _f(m4.get("r_win"), r, c, ".3f"),
                _f(m4.get("sigma"), r, c, ".3f"),
                _f(m4.get("s_i"), r, c, ".3f"),
                _f(m4.get("z"), r, c, ".3f"),
                _f(m4.get("z_window"), r, c, ".3f"),
                _f(m4.get("h"), r, c, ".4f"),
                _f(m4.get("weights"), r, c, ".4f"),
                int(bool(m4.get("bg_undefined")[r, c])) if m4.get("bg_undefined") is not None else 0,
                int(bool(m4.get("crowded_window")[r, c])) if m4.get("crowded_window") is not None else 0,
                int(bool(m4.get("t11_corrected_mask")[r, c])) if m4.get("t11_corrected_mask") is not None else 0,
            ])


def save_visualizations(run_dir: Path, log: logging.Logger, top_k_csv: int = 1000) -> dict[str, Any]:
    viz_dir = run_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    m01_meta = _read_json(run_dir / "m01.json")
    m02_meta = _read_json(run_dir / "m02.json")
    m03_meta = _read_json(run_dir / "m03.json")
    m04_meta = _read_json(run_dir / "m04.json")

    m01_by_gid = {g["granule_id"]: g for g in m01_meta.get("granules", []) if "granule_id" in g}
    m02_by_gid = {g["granule_id"]: g for g in m02_meta.get("granules", []) if "granule_id" in g}
    m03_by_gid = {g["granule_id"]: g for g in m03_meta.get("granules", []) if "granule_id" in g}
    m04_by_gid = {g["granule_id"]: g for g in m04_meta.get("granules", []) if "granule_id" in g}

    log.info("Визуализация: гранул m01=%d m02=%d m03=%d m04=%d",
             len(m01_by_gid), len(m02_by_gid), len(m03_by_gid), len(m04_by_gid))

    summary: list[dict[str, Any]] = []
    for gid, g4 in m04_by_gid.items():
        if g4.get("error_code"):
            log.warning("[%s] пропуск (error %s)", gid, g4["error_code"])
            continue

        g1 = m01_by_gid.get(gid, {})
        g2 = m02_by_gid.get(gid, {})
        g3 = m03_by_gid.get(gid, {})
        view = str(g4.get("view", g1.get("view", "I"))).upper()

        m1 = _load_npz(g1.get("output_path"), run_dir)
        m2 = _load_npz(g2.get("output_path") or g2.get("mask_path"), run_dir)
        m3 = _load_npz(g3.get("output_path"), run_dir)
        m4 = _load_npz(g4.get("output_path"), run_dir)

        try:
            _plot_granule_overview(
                gid, view, m1, m2, m3, m4, g4,
                viz_dir / f"{gid}_overview.png", log,
            )
        except Exception as exc:
            log.warning("[%s] overview failed: %s", gid, exc)

        try:
            _save_candidates_csv(
                gid, view, m4, m1,
                viz_dir / f"{gid}_top_candidates.csv",
                top_k=top_k_csv,
            )
        except Exception as exc:
            log.warning("[%s] csv failed: %s", gid, exc)

        summary.append({
            "granule_id": gid,
            "view": view,
            "n_candidates": int(g4.get("n_candidates", 0) or 0),
            "bg_undefined_fraction": float(g4.get("bg_undefined_fraction", 0.0) or 0.0),
            "crowded_window_fraction": float(g4.get("crowded_window_fraction", 0.0) or 0.0),
            "n_t11_corrected": int(g4.get("n_t11_corrected", 0) or 0),
            "bad_scan_fraction": float(g4.get("bad_scan_fraction", 0.0) or 0.0),
            "n_bad_scan_rows": int(g4.get("n_bad_scan_rows", 0) or 0),
            "mad_residual_to_t4": _safe_float(g4.get("mad_residual_to_t4")),
            "z_sieve": _safe_float(g4.get("z_sieve")),
            "z_significant": _safe_float(g4.get("z_significant")),
        })

        del m1, m2, m3, m4
        gc.collect()

    if summary:
        try:
            _plot_summary(summary, viz_dir / "pipeline_summary.png", log)
        except Exception as exc:
            log.warning("summary failed: %s", exc)
        try:
            _plot_contact_sheet(viz_dir, m04_by_gid, m01_by_gid, summary, run_dir, log)
        except Exception as exc:
            log.warning("contact_sheet failed: %s", exc)

    out_summary = {"granules": summary,
                   "total_candidates": sum(r["n_candidates"] for r in summary)}
    (run_dir / "summary.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    log.info("Сохранён summary.json (%d гранул, всего кандидатов=%d)",
             len(summary), out_summary["total_candidates"])
    return out_summary


def print_journal_summary(db_path: Path, log: logging.Logger) -> None:
    if not db_path.is_file():
        return
    with sqlite3.connect(db_path) as conn:
        tables = [
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        for table in tables:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            log.info("Журнал [%s]: записей=%d", table, count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Расширенный прогон M0 -> M4 VIIRS")
    parser.add_argument("--bbox", nargs=4, type=float, default=list(DEFAULT_BBOX))
    parser.add_argument("--start-time", default=DEFAULT_START)
    parser.add_argument("--end-time", default=DEFAULT_END)
    parser.add_argument("--platforms", nargs="+", default=DEFAULT_PLATFORMS)
    parser.add_argument("--resolutions", nargs="+", default=["IMG", "MOD"])
    parser.add_argument("--run-name", default="wide_m00_m04")
    parser.add_argument("--top-k-csv", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging()

    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / args.run_name
    l1b_dir = project_root / "data" / "l1b_cache"
    forest_mask = project_root / "data" / "external" / "masks" / "forest_mask_30m.tif"

    write_wide_polygon(
        run_dir / "polygon.json",
        bbox=(float(args.bbox[0]), float(args.bbox[1]),
              float(args.bbox[2]), float(args.bbox[3])),
        start_time=args.start_time, end_time=args.end_time,
        platforms=args.platforms, resolutions=args.resolutions, log=log,
    )

    cfg = make_cfg(l1b_dir, forest_mask)
    runner = Runner(cfg=cfg, run_dir=run_dir)
    runner.register("m00", wrap_step("m00", m00_load.run, log, watcher_dir=l1b_dir),
                    inputs=["polygon"], outputs=["m00"])
    runner.register("m01", wrap_step("m01", m01_radiometry.run, log),
                    inputs=["m00"], outputs=["m01"])
    runner.register("m02", wrap_step("m02", m02_masks.run, log),
                    inputs=["m01"], outputs=["m02"])
    runner.register("m03", wrap_step("m03", m03_surface.run, log),
                    inputs=["m02"], outputs=["m03"])
    runner.register(
        "m02_pass2",
        wrap_step("m02_pass2", _run_m02_pass2, log),
        inputs=["m02", "m03"], outputs=["m02_pass2"],
    )
    runner.register("m04", wrap_step("m04", m04_background.run, log),
                    inputs=["m03"], outputs=["m04"])

    t0 = time.perf_counter()
    runner.run(force=args.force)
    log.info("=== Прогон M0-M4 (+pass2) завершён за %.1f с ===", time.perf_counter() - t0)

    print_journal_summary(run_dir / "pixel_journal.sqlite", log)
    save_visualizations(run_dir, log, top_k_csv=args.top_k_csv)
    log.info("=== Готово. PNG в %s; overview + summary + contact_sheet ===",
             run_dir / "viz")


if __name__ == "__main__":
    main()