#!/usr/bin/env python3
"""Демо M00 -> M01 на РЕАЛЬНЫХ данных VIIRS L1B — один пролёт.

Это полноценный забег с сохранением ВСЕХ артефактов, не тест.

Что настоящее:
    m00_load.run()           — pairing, build_manifest, satpy, NPZ, m00.json
    read_pair_to_npz()       — satpy открывает реальные HDF5 VIIRS L1B
    m01.run()                — LUT, коллокация, П-1, m01.json

Что мокается (только сетевые границы):
    search_granules          — подсовываем GranuleRecord на 4 локальных файла
    download_granules        — подсовываем DownloadRecord, указывающий на них

Артефакты в --out (по умолчанию runs/demo_real/):
    polygon.json             — вход M00
    m00.json                 — метаданные пар
    quality_m00.json
    m00_npz/*.npz            — НАСТОЯЩИЙ выход read_pair_to_npz
    m01.json                 — метаданные M01
    quality_m01.json         — отчёт, в секции "m01" лежит p1_*
    m01_lut/NOAA-20_*.npz    — LUT, построенные из СХК
    m01_granules/*.npz       — BT, коллокация, площади, glint

Порядок первого запуска:
    python scripts/download_l1b_fixture.py         # 4 файла (~2 ГБ)
    python scripts/demo_m00_m01.py                 # забег + артефакты

Повторные запуски: артефакты пересоздаются, файлы L1B не перекачиваются.

Запуск на своих файлах:
    python scripts/demo_m00_m01.py \
        --files IMG_L1B IMG_GEO MOD_L1B MOD_GEO \
        --aoi 130.2 42.3 131.8 43.2 --out runs/demo_real
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

try:
    import satpy  # noqa: F401
except ImportError:
    print("ОШИБКА: satpy не установлен: pip install satpy", file=sys.stderr)
    raise SystemExit(2) from None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from viirs_slstr_hotspots.acquisition.models import DownloadRecord, GranuleRecord
from viirs_slstr_hotspots.config import load_config
from viirs_slstr_hotspots.pipeline import m00_load
from viirs_slstr_hotspots.pipeline import m01_radiometry as m01
from viirs_slstr_hotspots.quality_report import QualityReport

DEFAULT_AOI = (130.2, 42.3, 131.8, 43.2)
DEFAULT_FIXTURE = Path("data/test_sets/l1b_single")
DEFAULT_OUT = Path("runs/demo_real")
PRODUCTS = {
    "img_l1b": "VJ102IMG",
    "img_geo": "VJ103IMG",
    "mod_l1b": "VJ102MOD",
    "mod_geo": "VJ103MOD",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--files", nargs=4,
                   metavar=("IMG_L1B", "IMG_GEO", "MOD_L1B", "MOD_GEO"),
                   help="4 явных файла; переопределяет --fixture-dir")
    p.add_argument("--fixture-dir", default=str(DEFAULT_FIXTURE),
                   help=f"каталог с 4 файлами (по умолчанию {DEFAULT_FIXTURE})")
    p.add_argument("--aoi", nargs=4, type=float, default=list(DEFAULT_AOI),
                   metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                   help="обрезка read_pair_to_npz (по умолчанию — пример из ТЗ)")
    p.add_argument("--out", default=str(DEFAULT_OUT),
                   help=f"каталог артефактов (по умолчанию {DEFAULT_OUT})")
    p.add_argument("--no-clean", action="store_true",
                   help="не удалять --out перед запуском")
    return p.parse_args()


# ---------- поиск 4 файлов L1B ----------

def _find_file(directory: Path, prefix: str) -> Path | None:
    for pattern in (f"{prefix}*.h5", f"{prefix}*.nc"):
        files = sorted(directory.glob(pattern))
        if files:
            return files[0]
    return None


def locate_files(args: argparse.Namespace) -> dict[str, Path]:
    if args.files:
        paths = [Path(p).resolve() for p in args.files]
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"файл не найден: {p}")
        return dict(zip(PRODUCTS.keys(), paths, strict=True))

    fixture_dir = Path(args.fixture_dir).resolve()
    if not fixture_dir.is_dir():
        raise FileNotFoundError(
            f"нет каталога {fixture_dir}.\n"
            f"Запустите: python scripts/download_l1b_fixture.py"
        )

    found: dict[str, Path] = {}
    missing: list[str] = []
    for key, prefix in PRODUCTS.items():
        path = _find_file(fixture_dir, prefix)
        if path is None:
            missing.append(prefix)
        else:
            found[key] = path

    if missing:
        raise FileNotFoundError(
            f"в {fixture_dir} нет продуктов: {missing}.\n"
            f"Запустите: python scripts/download_l1b_fixture.py"
        )
    return found


# ---------- вспомогательное ----------

def _write_polygon(path: Path, aoi, start: str, end: str) -> None:
    w, s, e, n = aoi
    path.write_text(json.dumps({
        "polygon": {"type": "Polygon",
                    "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        "start_time": start,
        "end_time":   end,
        "platforms":  ["NOAA20"],
        "resolutions": ["IMG", "MOD"],
    }, indent=2), encoding="utf-8")


def _record(cmr_id: str, filename: str, resolution: str,
            product_type: str, short_name: str) -> GranuleRecord:
    now = datetime(2024, 6, 16, tzinfo=UTC)
    return GranuleRecord(
        cmr_granule_id=cmr_id, platform="NOAA20",
        resolution=resolution, product_type=product_type,
        product_short_name=short_name,
        acquisition_time=now, start_time=now, end_time=now,
        orbit_number="123", granule_id=cmr_id, filename=filename,
    )


def build_records(files: dict[str, Path]) -> tuple[list[GranuleRecord],
                                                    list[DownloadRecord]]:
    specs = [
        ("img_l1b", "IMG", "L1B", "VJ102IMG"),
        ("img_geo", "IMG", "GEO", "VJ103IMG"),
        ("mod_l1b", "MOD", "L1B", "VJ102MOD"),
        ("mod_geo", "MOD", "GEO", "VJ103MOD"),
    ]
    records: list[GranuleRecord] = []
    downloads: list[DownloadRecord] = []
    for key, resolution, product_type, short_name in specs:
        path = files[key]
        rec = _record(f"{key}-{path.stem}", path.name,
                      resolution, product_type, short_name)
        records.append(rec)
        downloads.append(DownloadRecord(
            granule=rec, local_path=path,
            file_size=path.stat().st_size, checksum="0" * 64,
        ))
    return records, downloads


# ---------- сам забег ----------

def main() -> int:
    args = parse_args()
    w, s, e, n = args.aoi
    if w >= e or s >= n:
        print(f"Неверный AOI: W={w}, E={e}, S={s}, N={n}", file=sys.stderr)
        return 2

    try:
        files = locate_files(args)
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    out_dir = Path(args.out).resolve()
    if out_dir.exists() and not args.no_clean:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[out]   {out_dir}")
    for key, path in files.items():
        print(f"[file]  {key:8s} {path.name} "
              f"({path.stat().st_size / 1e6:.1f} MB)")

    polygon_json = out_dir / "polygon.json"
    _write_polygon(polygon_json, args.aoi,
                   "2024-06-16T00:00:00Z", "2024-06-17T00:00:00Z")
    print(f"[poly]  {polygon_json}")

    records, downloads = build_records(files)

    # ---- M00: настоящий, только search/download моканы под локальные файлы ----
    cfg = load_config()
    cfg.deployment.data_root = out_dir

    print("\n[m00] старт (search/download → локальные файлы; satpy — настоящий)")
    t0 = time.monotonic()
    q_m00 = QualityReport(out_dir / "quality_m00.json")
    try:
        with patch.object(m00_load, "search_granules",   return_value=records), \
             patch.object(m00_load, "download_granules", return_value=downloads):
            result_m00 = m00_load.run(
                cfg,
                {"polygon": polygon_json},
                {"m00": out_dir / "m00.json"},
                journal=None, quality=q_m00,
            )
    except Exception as exc:
        print(f"[m00] ИСКЛЮЧЕНИЕ: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        q_m00.flush()
    print(f"[m00] ok={result_m00['ok']} time={time.monotonic() - t0:.1f}s")

    if not result_m00["ok"]:
        print(json.dumps(result_m00["result"], indent=2, ensure_ascii=False))
        return 1

    m00_meta = json.loads((out_dir / "m00.json").read_text(encoding="utf-8"))
    usable = [g for g in m00_meta["granules"] if g.get("data_path")]
    print(f"[m00] гранул: {len(m00_meta['granules'])}, пригодных пар: {len(usable)}")
    for g in m00_meta["granules"]:
        status = "ok" if g.get("data_path") else f"нет ({g.get('pair_status')})"
        print(f"      {g['granule_id']}: {status}")
        if g.get("data_path"):
            print(f"        -> {g['data_path']}")

    if not usable:
        print("[error] ни одной пригодной пары", file=sys.stderr)
        return 1

    # ---- M01: настоящий ----
    print("\n[m01] старт (настоящий satpy на настоящем L1B)")
    t0 = time.monotonic()
    q_m01 = QualityReport(out_dir / "quality_m01.json")
    try:
        result_m01 = m01.run(
            cfg,
            {"m00": out_dir / "m00.json"},
            {"m01": out_dir / "m01.json"},
            journal=None, quality=q_m01,
        )
    except Exception as exc:
        print(f"[m01] ИСКЛЮЧЕНИЕ: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        q_m01.flush()
    print(f"[m01] ok={result_m01['ok']} time={time.monotonic() - t0:.1f}s")

    # ---- П-1 из секции "m01" ----
    report_text = (out_dir / "quality_m01.json").read_text(encoding="utf-8")
    print("\n[quality_report M01]")
    print(report_text)
    m01_q = json.loads(report_text).get("m01", {})
    max_err = m01_q.get("p1_max_error_k")
    n_beyond = m01_q.get("p1_n_beyond_0_05k")
    if max_err is None or n_beyond is None:
        print("\n[error] в отчёте нет p1_* (секция 'm01')", file=sys.stderr)
        return 1

    print(f"\nP-1 max error (K): {max_err:.3e}")
    print(f"P-1 beyond 0.05 K: {n_beyond}")

    # ---- Сводка артефактов ----
    print(f"\n[done] артефакты в {out_dir}")
    for sub in ("m00_npz", "m01_lut", "m01_granules"):
        d = out_dir / sub
        if d.is_dir():
            total_mb = sum(f.stat().st_size for f in d.glob("*.npz")) / 1e6
            n = len(list(d.glob("*.npz")))
            print(f"       {sub}/: {n} файлов ({total_mb:.1f} MB)")
    for name in ("m00.json", "m01.json",
                 "quality_m00.json", "quality_m01.json", "polygon.json"):
        f = out_dir / name
        if f.is_file():
            print(f"       {name} ({f.stat().st_size} B)")

    return 0 if n_beyond == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
