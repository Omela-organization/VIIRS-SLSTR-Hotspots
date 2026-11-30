"""Сводка горячих точек по скачанным гранулам VNP14IMG мини-набора."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIRE_DIR = PROJECT_ROOT / "data" / "test_sets" / "mini" / "fire"
OUTPUT_PATH = PROJECT_ROOT / "runs" / "mini_fire_summary.json"

CONFIDENCE_LABELS = {7: "low", 8: "nominal", 9: "high"}


def summarize_granule(path: Path) -> dict[str, object]:
    with h5py.File(path, "r") as dataset:
        confidence = np.asarray(dataset["FP_confidence"][:])
        power = np.asarray(dataset["FP_power"][:])
        latitudes = np.asarray(dataset["FP_latitude"][:])
        longitudes = np.asarray(dataset["FP_longitude"][:])

    unique, counts = np.unique(confidence, return_counts=True)
    confidence_counts = {
        CONFIDENCE_LABELS.get(int(level), f"code_{level}"): int(count)
        for level, count in zip(unique, counts, strict=True)
    }
    return {
        "granule": path.stem,
        "hotspots": int(confidence.size),
        "mean_frp_mw": round(float(np.mean(power)), 1) if power.size else None,
        "max_frp_mw": round(float(np.max(power)), 1) if power.size else None,
        "lat_range": [round(float(np.min(latitudes)), 3), round(float(np.max(latitudes)), 3)]
        if latitudes.size
        else None,
        "lon_range": [round(float(np.min(longitudes)), 3), round(float(np.max(longitudes)), 3)]
        if longitudes.size
        else None,
        "confidence": confidence_counts,
    }


def main() -> None:
    paths = sorted(FIRE_DIR.glob("*.nc"))
    if not paths:
        print(f"No VNP14IMG granules found in {FIRE_DIR}")
        return

    summaries = [summarize_granule(path) for path in paths]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"{'granule':<52} {'hotspots':>8} {'mean FRP, MW':>13} {'lat range':>18}")
    for item in summaries:
        lat = item["lat_range"]
        lat_text = f"{lat[0]:.2f}..{lat[1]:.2f}" if lat else "-"
        print(
            f"{item['granule']:<52} {item['hotspots']:>8} "
            f"{item['mean_frp_mw']:>13.1f} {lat_text:>18}"
        )

    total = sum(int(item["hotspots"]) for item in summaries)
    print(f"\nTotal granules: {len(summaries)}, hotspots: {total}")
    print(f"Report: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
