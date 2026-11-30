"""Наглядный выход по гранулам VNP14IMG: спутниковая подложка, PNG и JSON."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import contextily as cx
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIRE_DIR = PROJECT_ROOT / "data" / "test_sets" / "mini" / "fire"
PREVIEW_DIR = PROJECT_ROOT / "runs" / "mini_fire_preview"
REPORT_PATH = PROJECT_ROOT / "runs" / "mini_fire_report.json"
HTML_PATH = PROJECT_ROOT / "runs" / "mini_fire_report.html"

# Приморский край — область интересов проекта
AOI = (130.0, 42.0, 140.0, 50.0)
CONFIDENCE_NAMES = {7: "low", 8: "nominal", 9: "high"}
CONFIDENCE_LEGEND = {7: "низкая (7)", 8: "обычная (8)", 9: "высокая (9)"}
CONFIDENCE_COLORS = {7: "#ffde00", 8: "#ff8c00", 9: "#e31a1c"}

TRANSFORMER = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
plt.rcParams.update({"font.family": "Segoe UI", "axes.unicode_minus": False})


def read_granule(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as dataset:
        return {
            "confidence": np.asarray(dataset["FP_confidence"][:], dtype=np.int16),
            "power": np.asarray(dataset["FP_power"][:], dtype=np.float32),
            "latitude": np.asarray(dataset["FP_latitude"][:], dtype=np.float32),
            "longitude": np.asarray(dataset["FP_longitude"][:], dtype=np.float32),
        }


def in_aoi(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    west, south, east, north = AOI
    return (longitudes >= west) & (longitudes <= east) & (latitudes >= south) & (latitudes <= north)


def to_mercator(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return TRANSFORMER.transform(lon, lat)


def aoi_bounds_m() -> tuple[float, float, float, float]:
    west, south, east, north = AOI
    x0, y0 = to_mercator(np.array([west]), np.array([south]))
    x1, y1 = to_mercator(np.array([east]), np.array([north]))
    return float(x0[0]), float(y0[0]), float(x1[0]), float(y1[0])


def add_basemap(axis) -> None:
    try:
        cx.add_basemap(
            axis,
            source=cx.providers.Esri.WorldImagery,
            zoom="auto",
            attribution=True,
        )
    except Exception as exc:
        axis.text(
            0.5,
            0.5,
            f"Спутниковая подложка недоступна: {exc}",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#b22222",
            bbox={"facecolor": "white", "alpha": 0.85},
        )


def draw_panel(
    axis,
    data: dict[str, np.ndarray],
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    x, y = to_mercator(data["longitude"], data["latitude"])
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    add_basemap(axis)

    aoi = aoi_bounds_m()
    axis.add_patch(
        Rectangle(
            (aoi[0], aoi[1]),
            aoi[2] - aoi[0],
            aoi[3] - aoi[1],
            fill=False,
            edgecolor="#ff2a2a",
            linestyle="--",
            linewidth=2.2,
            zorder=5,
            label="Приморье (AOI)",
        )
    )

    for code, label in CONFIDENCE_LEGEND.items():
        selection = data["confidence"] == code
        if not selection.any():
            continue
        sizes = np.clip(10 + np.sqrt(np.clip(data["power"][selection], 0, None)) * 3, 10, 160)
        axis.scatter(
            x[selection],
            y[selection],
            s=sizes,
            c=CONFIDENCE_COLORS[code],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
            zorder=6,
            label=label,
        )

    axis.set_title(title, fontsize=11)
    axis.set_axis_off()
    axis.legend(
        loc="upper left",
        fontsize=8,
        framealpha=0.9,
        title="цвет: уверенность\nразмер: мощность (FRP)",
        title_fontsize=8,
    )


def save_preview(path: Path, data: dict[str, np.ndarray]) -> None:
    x, y = to_mercator(data["longitude"], data["latitude"])
    aoi = aoi_bounds_m()
    pad = 250_000
    full_xlim = (min(float(x.min()), aoi[0]) - pad, max(float(x.max()), aoi[2]) + pad)
    full_ylim = (min(float(y.min()), aoi[1]) - pad, max(float(y.max()), aoi[3]) + pad)
    aoi_xlim = (aoi[0] - 120_000, aoi[2] + 120_000)
    aoi_ylim = (aoi[1] - 120_000, aoi[3] + 120_000)

    figure, axes = plt.subplots(1, 2, figsize=(16, 6.5), constrained_layout=True)
    draw_panel(axes[0], data, "Весь пролёт", full_xlim, full_ylim)
    draw_panel(axes[1], data, "Приморский край (увеличено)", aoi_xlim, aoi_ylim)
    figure.suptitle(path.stem, fontsize=12)
    figure.savefig(PREVIEW_DIR / f"{path.stem}.png", dpi=130)
    plt.close(figure)


def save_html_report(report: dict[str, object]) -> None:
    """Собирает карты, пояснения и таблицы в один открываемый файл."""
    aoi = report["aoi"]
    intro = (
        "<h1>Горячие точки VIIRS — мини-набор</h1>"
        "<p><b>Что на картах:</b> спутниковый снимок Esri World Imagery. "
        "Точки — обнаруженные горячие точки из гранулы VNP14IMG.</p>"
        "<ul>"
        "<li><b>Красный пунктир</b> — область интересов: Приморский край "
        f"({aoi['west']}..{aoi['east']}°E, {aoi['south']}..{aoi['north']}°N).</li>"
        "<li><b>Цвет точки</b> — уверенность алгоритма: жёлтая низкая, оранжевая обычная, "
        "красная высокая.</li>"
        "<li><b>Размер точки</b> — fire radiative power (FRP), МВт: чем больше точка, "
        "тем мощнее огонь.</li>"
        "<li>Слева весь пролёт, справа увеличенный Приморский край. "
        "Рамка нарисована на обеих картах.</li>"
        "</ul>"
        "<p><b>Что такое .nc:</b> это HDF5-гранула NASA Earthdata. "
        "Из неё берутся поля <code>FP_latitude</code>, <code>FP_longitude</code> "
        "(координаты), <code>FP_confidence</code> (уверенность) и <code>FP_power</code> (FRP). "
        "Полные записи лежат в <a href='mini_fire_report.json'>mini_fire_report.json</a>.</p>"
        f"<p><b>Итого:</b> {report['total_hotspots']} точек, "
        f"из них {report['total_hotspots_in_aoi']} в Приморье.</p>"
    )

    sections: list[str] = []
    for entry in report["granules"]:
        image = PROJECT_ROOT / str(entry["preview"])
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        rows = [
            ("Горячих точек всего", entry["hotspots"]),
            ("В Приморском крае", entry["hotspots_in_aoi"]),
            ("Средняя FRP, МВт", entry["mean_frp_mw"]),
            ("Максимальная FRP, МВт", entry["max_frp_mw"]),
            ("Широта", f"{entry['lat_range'][0]}..{entry['lat_range'][1]}"),
            ("Долгота", f"{entry['lon_range'][0]}..{entry['lon_range'][1]}"),
            ("По уверенности", entry["confidence"]),
        ]
        table = "<table>" + "".join(
            f"<tr><th>{html.escape(name)}</th><td>{html.escape(str(value))}</td></tr>"
            for name, value in rows
        ) + "</table>"

        detail = {key: value for key, value in entry.items() if key != "detections"}
        detail["detections_first_20"] = entry["detections"][:20]
        detail_json = html.escape(json.dumps(detail, ensure_ascii=False, indent=2))
        sections.append(
            "<section>"
            f"<h2>{html.escape(str(entry['granule']))}</h2>"
            f'<img src="data:image/png;base64,{encoded}" alt="карта горячих точек" '
            'style="max-width:100%;border:1px solid #ccc;">'
            f"{table}"
            "<details><summary>Показать JSON (сводка и первые 20 detections)</summary>"
            f"<pre>{detail_json}</pre></details>"
            "</section>"
        )

    page = (
        "<!doctype html><html lang='ru'><head><meta charset='utf-8'>"
        "<title>Горячие точки VIIRS — мини-набор</title>"
        "<style>body{font-family:'Segoe UI',sans-serif;margin:2rem;color:#222;line-height:1.5}"
        "table{border-collapse:collapse;margin:1rem 0;min-width:420px}"
        "th,td{border:1px solid #ddd;padding:6px 10px;text-align:left}"
        "th{background:#f2f2f2;width:240px}"
        "pre{background:#f5f5f5;padding:1rem;overflow:auto}"
        "section{margin-bottom:3rem}"
        "details{margin-top:1rem}</style></head><body>"
        + intro
        + "".join(sections)
        + "</body></html>"
    )
    HTML_PATH.write_text(page, encoding="utf-8")


def main() -> None:
    paths = sorted(FIRE_DIR.glob("*.nc"))
    if not paths:
        print(f"No VNP14IMG granules found in {FIRE_DIR}")
        return

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "aoi": {"west": AOI[0], "south": AOI[1], "east": AOI[2], "north": AOI[3]},
        "granules": [],
    }
    total_hotspots = 0
    total_aoi = 0

    print(f"{'granule':<52} {'hotspots':>8} {'in AOI':>7} {'preview':>10}")
    for path in paths:
        data = read_granule(path)
        aoi_mask = in_aoi(data["latitude"], data["longitude"])
        confidence = data["confidence"]
        unique, counts = np.unique(confidence, return_counts=True)
        confidence_counts = {
            CONFIDENCE_NAMES.get(int(code), f"code_{code}"): int(count)
            for code, count in zip(unique, counts, strict=True)
        }

        save_preview(path, data)
        hotspots = [
            {
                "lat": round(float(lat), 4),
                "lon": round(float(lon), 4),
                "confidence": CONFIDENCE_NAMES.get(int(code), f"code_{code}"),
                "frp_mw": round(float(power), 1),
                "in_aoi": bool(inside),
            }
            for lat, lon, code, power, inside in zip(
                data["latitude"],
                data["longitude"],
                confidence,
                data["power"],
                aoi_mask,
                strict=True,
            )
        ]

        entry = {
            "granule": path.stem,
            "source_file": str(path.relative_to(PROJECT_ROOT)),
            "preview": str((PREVIEW_DIR / f"{path.stem}.png").relative_to(PROJECT_ROOT)),
            "hotspots": int(confidence.size),
            "hotspots_in_aoi": int(aoi_mask.sum()),
            "confidence": confidence_counts,
            "mean_frp_mw": round(float(np.mean(data["power"])), 1),
            "max_frp_mw": round(float(np.max(data["power"])), 1),
            "lat_range": [
                round(float(data["latitude"].min()), 3),
                round(float(data["latitude"].max()), 3),
            ],
            "lon_range": [
                round(float(data["longitude"].min()), 3),
                round(float(data["longitude"].max()), 3),
            ],
            "detections": hotspots,
        }
        report["granules"].append(entry)
        total_hotspots += entry["hotspots"]
        total_aoi += entry["hotspots_in_aoi"]
        print(f"{path.stem:<52} {entry['hotspots']:>8} {entry['hotspots_in_aoi']:>7} {'PNG':>10}")

    report["total_hotspots"] = total_hotspots
    report["total_hotspots_in_aoi"] = total_aoi
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    save_html_report(report)

    print(f"\nTotal: {total_hotspots} hotspots, {total_aoi} in Primorsky AOI")
    print(f"Previews: {PREVIEW_DIR.relative_to(PROJECT_ROOT)}")
    print(f"JSON:     {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"HTML:     {HTML_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
