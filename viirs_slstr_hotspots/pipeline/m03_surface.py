"""M3: облака, снег, вода, лес (заглушка).

Заглушка не строит маски поверхности. Она пишет z11 = NaN для каждой гранулы
(многолетней нормы T11 ещё нет, раздел 5.4.1) и запускает второй проход M2:
mixed_saturation при NaN не срабатывает, маска дублей bow-tie строится.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from viirs_slstr_hotspots.pipeline import m02_masks


def run(cfg, inputs, outputs, journal, quality):
    m02_path = inputs.get("m02")
    if m02_path is None or not m02_path.is_file():
        raise ValueError("M3 не получил результат M2")

    m02_meta = json.loads(m02_path.read_text(encoding="utf-8"))
    granules_meta = m02_meta.get("granules", [])
    if not granules_meta:
        raise ValueError("M2 не передал ни одной гранулы")

    out_path = next(iter(outputs.values()))
    z_dir = out_path.parent / "m03"
    z_dir.mkdir(parents=True, exist_ok=True)

    second_pass_input: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for granule in granules_meta:
        gid = granule["granule_id"]
        m01_path = Path(granule["m01_path"])
        with np.load(m01_path, allow_pickle=False) as data:
            shape = data["I04_bt"].shape

        z11 = np.full(shape, np.nan, dtype=np.float32)
        z_path = z_dir / f"m03_{gid}.npz"
        np.savez_compressed(z_path, z11=z11)

        second_pass_input.append({
            "mask_path": granule["output_path"],
            "m01_path": m01_path,
            "z11": z11,
            "platform": granule.get("platform", "UNKNOWN"),
        })
        records.append({"granule_id": gid, "output_path": str(z_path)})

    second = m02_masks.run_second_pass(cfg, second_pass_input, journal, quality)

    meta = {
        "status": "stub",
        "z11": "not_computed",
        "granules": records,
        "m02_second_pass": second,
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    quality.set("m03", {"ok": True, "status": "stub", "granules": len(records)})
    return {"ok": True, "result": meta}
