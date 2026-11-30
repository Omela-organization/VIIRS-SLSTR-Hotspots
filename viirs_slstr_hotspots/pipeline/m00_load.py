
"""Каркас шага M00 загрузки и подготовки VIIRS L1B."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon

from ..acquisition.config import load_m00_config
from ..acquisition.search import search_granules


def run(cfg: Any, inputs: dict[str, Path], outputs: dict[str, Path], journal: Any, quality: Any):
    """Ищет гранулы и записывает структурированный промежуточный JSON."""
    del journal
    m00_config = load_m00_config()
    polygon_data = inputs.get("polygon")
    if polygon_data is None or not polygon_data.is_file():
        result = {"status": "error", "error_code": "INVALID_POLYGON"}
        for path in outputs.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        quality.set("m00", result)
        return {"ok": False, "result": result}

    try:
        request = json.loads(polygon_data.read_text(encoding="utf-8"))
        coordinates = request["polygon"]["coordinates"][0]
        polygon = Polygon([(float(lon), float(lat)) for lon, lat in coordinates])
        start_time = datetime.fromisoformat(request["start_time"].replace("Z", "+00:00"))
        end_time = datetime.fromisoformat(request["end_time"].replace("Z", "+00:00"))
        platforms = request.get("platforms", ["NOAA20"])
        resolutions = request.get("resolutions", ["IMG"])
        records = search_granules(
            polygon,
            start_time,
            end_time,
            platforms,
            resolutions,
        )
    except Exception as exc:
        result = {
            "status": "error",
            "error_code": "SEARCH_FAILED",
            "message": str(exc),
        }
        for path in outputs.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        quality.set("m00", result)
        return {"ok": False, "result": result}

    del cfg
    del m00_config
    granule_result: dict[str, Any] = {
        "status": "success" if records else "error",
        "error_code": "NO_GRANULES_FOUND" if not records else None,
        "granules": [
            record.model_dump(mode="json", exclude={"earthaccess_result"})
            for record in records
        ],
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(granule_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    quality.set("m00", granule_result)
    return {"ok": bool(records), "result": granule_result}
