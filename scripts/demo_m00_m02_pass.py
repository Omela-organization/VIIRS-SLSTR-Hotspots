"""Прогон M0 -> M1 -> M2 по одному пролёту VIIRS с подробной отладкой и визуализацией."""
from __future__ import annotations

import csv
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from viirs_slstr_hotspots.pipeline import m00_load, m01_radiometry, m02_masks
from viirs_slstr_hotspots.runner import Runner


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("viirs_slstr_hotspots").setLevel(logging.DEBUG)
    logging.getLogger("earthaccess").setLevel(logging.INFO)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return logging.getLogger("demo_m00_m02")


def make_default_cfg(data_root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        deployment=SimpleNamespace(data_root=str(data_root)),
        output=SimpleNamespace(
            planck_t_min=150.0,
            planck_t_max=400.0,
            planck_t_step=0.1,
        ),
        m02=SimpleNamespace(),
    )


def write_single_pass_polygon(polygon_path: Path, log: logging.Logger) -> None:
    payload = {
        "polygon": {
            "type": "Polygon",
            "coordinates": [[
                [131.0, 43.0],
                [137.0, 43.0],
                [137.0, 48.0],
                [131.0, 48.0],
                [131.0, 43.0],
            ]],
        },
        # Соответствует дате VNP14IMG.A2024183.015* (2024-07-01 ~01:54 UTC)
        "start_time": "2024-07-01T01:30:00Z",
        "end_time": "2024-07-01T02:30:00Z",
        "platforms": ["NOAA20"],
        "resolutions": ["IMG", "MOD"],
    }
    polygon_path.parent.mkdir(parents=True, exist_ok=True)
    polygon_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("Сохранён запрос AOI: %s (%s .. %s)",
             polygon_path, payload["start_time"], payload["end_time"])


def start_download_watcher(
    l1b_dir: Path,
    log: logging.Logger,
    interval_sec: int = 15,
) -> threading.Event:
    """Фоновый поток: каждые 15 сек печатает число готовых .nc и размер partial*."""
    stop_event = threading.Event()

    def _watch() -> None:
        while not stop_event.wait(interval_sec):
            if not l1b_dir.exists():
                continue
            nc_files = list(l1b_dir.rglob("*.nc"))
            partials = list(l1b_dir.rglob("partial*"))
            nc_mb = sum(p.stat().st_size for p in nc_files if p.is_file()) / 1e6
            if partials:
                part_info = ", ".join(
                    f"{p.name}={p.stat().st_size / 1e6:.1f} МБ"
                    for p in partials if p.is_file()
                )
                log.info("[M00 монитор] готовых .nc: %d (%.1f МБ) | качается: %s",
                         len(nc_files), nc_mb, part_info)
            else:
                log.info("[M00 монитор] готовых .nc: %d (%.1f МБ) | активных partial нет",
                         len(nc_files), nc_mb)

    threading.Thread(target=_watch, daemon=True).start()
    return stop_event


def wrap_step(name: str, func, log: logging.Logger, watcher_dir: Path | None = None):
    """Обёртка над шагом Runner для замера времени и вывода краткого отчёта."""
    def _wrapped(cfg, inputs, outputs, journal, quality):
        log.info(">>> Старт шага %s", name.upper())
        t0 = time.perf_counter()
        stop_watch = start_download_watcher(watcher_dir, log) if watcher_dir else None
        try:
            res = func(cfg=cfg, inputs=inputs, outputs=outputs, journal=journal, quality=quality)
        finally:
            if stop_watch is not None:
                stop_watch.set()

        dt = time.perf_counter() - t0
        ok = res.get("ok") if isinstance(res, dict) else False
        log.info("<<< Шаг %s завершён за %.1f с (ok=%s)", name.upper(), dt, ok)

        payload = res.get("result", {}) if isinstance(res, dict) else {}
        if not ok:
            log.error("    %s ошибка: %s (%s)",
                      name.upper(), payload.get("error_code"), payload.get("message"))

        granules = payload.get("granules", [])
        if granules:
            log.info("    %s: гранул в ответе=%d", name.upper(), len(granules))
            for g in granules:
                gid = g.get("granule_id", "?")
                err = g.get("error_code")
                if err:
                    log.warning("    - %s: ERROR %s (%s)", gid, err, g.get("message", ""))
                else:
                    log.info("    - %s: OK", gid)
        return res

    return _wrapped


def save_visualizations(run_dir: Path, log: logging.Logger, top_k_csv: int = 500) -> None:
    log.info(">>> Генерация PNG и CSV в %s", run_dir / "viz")
    m01_meta = json.loads((run_dir / "m01.json").read_text(encoding="utf-8"))
    m02_meta = json.loads((run_dir / "m02.json").read_text(encoding="utf-8"))

    m02_by_gid = {g["granule_id"]: g for g in m02_meta.get("granules", [])}
    viz_dir = run_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    for g1 in m01_meta.get("granules", []):
        gid = g1["granule_id"]
        g2 = m02_by_gid.get(gid)
        if not g2:
            log.warning("Для гранулы %s нет записи в m02.json, пропуск", gid)
            continue

        with np.load(g1["output_path"]) as d1, np.load(g2["output_path"]) as d2:
            i04 = d1["I04_bt"]
            i05 = d1["I05_bt"]
            lat = d1["lat_i"]
            lon = d1["lon_i"]
            area = d1["pixel_area_i"]
            glint = d1["glint_i"]

            suit = d2["suitability"]
            bg = d2["background"]
            folded = d2["folded"]
            saturated = d2["saturated"]
            fill_mask = d2["fill_mask"]

        delta_t = i04 - i05

        fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
        fig.suptitle(f"Гранула {gid} ({g1['platform']})", fontsize=13)

        im0 = axes[0, 0].imshow(i04, cmap="inferno", vmin=260, vmax=350)
        axes[0, 0].set_title("I04 BT (3.74 мкм, K)")
        fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

        im1 = axes[0, 1].imshow(i05, cmap="gray_r", vmin=240, vmax=310)
        axes[0, 1].set_title("I05 BT (11 мкм, K)")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

        im2 = axes[0, 2].imshow(delta_t, cmap="coolwarm", vmin=-5, vmax=35)
        axes[0, 2].set_title("ΔT = I04 - I05 (K)")
        fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

        mask_vis = np.zeros(i04.shape, dtype=np.uint8)
        mask_vis[fill_mask] = 1
        mask_vis[folded] = 2
        mask_vis[saturated] = 3
        im3 = axes[1, 0].imshow(mask_vis, cmap="tab10", vmin=0, vmax=4)
        axes[1, 0].set_title("M2 маски (0:фон, 1:fill, 2:folded, 3:sat)")
        fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

        im4 = axes[1, 1].imshow(glint, cmap="viridis", vmin=0, vmax=160)
        axes[1, 1].set_title("Угол блика glint_i (deg)")
        fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

        valid_dt = delta_t[bg & np.isfinite(delta_t)]
        if valid_dt.size > 0:
            axes[1, 2].hist(valid_dt, bins=80, range=(-10, 40), color="#d95f02", alpha=0.85)
        axes[1, 2].set_title("Распределение ΔT по фону")
        axes[1, 2].set_xlabel("I04 - I05 (K)")
        axes[1, 2].set_ylabel("Пиксели")

        for ax in axes.ravel()[:5]:
            ax.set_axis_off()

        png_path = viz_dir / f"{gid}_overview.png"
        fig.savefig(png_path, dpi=150)
        plt.close(fig)

        valid = suit & np.isfinite(delta_t) & np.isfinite(lat) & np.isfinite(lon)
        ys, xs = np.nonzero(valid)
        if ys.size > 0:
            order = np.argsort(delta_t[ys, xs])[::-1][:top_k_csv]
            csv_path = viz_dir / f"{gid}_top_delta_t.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "row", "col", "lat", "lon", "I04_bt", "I05_bt",
                    "delta_t", "pixel_area_m2", "glint_deg", "is_saturated", "is_folded",
                ])
                for idx in order:
                    r, c = int(ys[idx]), int(xs[idx])
                    writer.writerow([
                        r, c,
                        f"{lat[r, c]:.5f}", f"{lon[r, c]:.5f}",
                        f"{i04[r, c]:.2f}", f"{i05[r, c]:.2f}",
                        f"{delta_t[r, c]:.2f}", f"{area[r, c]:.1f}",
                        f"{glint[r, c]:.2f}",
                        int(saturated[r, c]), int(folded[r, c]),
                    ])
            log.info("[%s] Сохранены: %s и %s", gid, png_path.name, csv_path.name)
        else:
            log.info("[%s] Сохранён %s (валидных пикселей для CSV нет)", gid, png_path.name)


def print_journal_summary(db_path: Path, log: logging.Logger) -> None:
    if not db_path.is_file():
        return
    with sqlite3.connect(db_path) as conn:
        tables = [
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        if not tables:
            return
        table = tables[0]
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
    log.info("=== Журнал (%s) ===", table)
    for row in rows:
        log.info("  %s", row)

def main() -> None:
    log = setup_logging()
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "demo_m00_m02"
    l1b_dir = project_root / "data" / "l1b_cache"

    write_single_pass_polygon(run_dir / "polygon.json", log)
    cfg = make_default_cfg(l1b_dir)

    runner = Runner(cfg=cfg, run_dir=run_dir)
    runner.register("m00", wrap_step("m00", m00_load.run, log, watcher_dir=l1b_dir),
                    inputs=["polygon"], outputs=["m00"])
    runner.register("m01", wrap_step("m01", m01_radiometry.run, log),
                    inputs=["m00"], outputs=["m01"])
    runner.register("m02", wrap_step("m02", m02_masks.run, log),
                    inputs=["m01"], outputs=["m02"])

    t_total = time.perf_counter()
    runner.run(force=False)
    log.info("=== Весь прогон M0-M2 завершён за %.1f с ===", time.perf_counter() - t_total)

    print_journal_summary(run_dir / "pixel_journal.sqlite", log)
    save_visualizations(run_dir, log)


if __name__ == "__main__":
    main()