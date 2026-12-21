"""Скачать CLDMSK для всех уже имеющихся L1B гранул в data/l1b_cache."""
from __future__ import annotations

import argparse
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

import earthaccess

CLDMSK_SHORT_NAMES = {
    "NOAA20": ["VJ102CLDM", "CLDMSK_L2_VIIRS_NOAA20"],
    "NOAA21": ["VJ202CLDM", "CLDMSK_L2_VIIRS_NOAA21"],
    "SNPP": ["VNP02CLDM", "CLDMSK_L2_VIIRS_SNPP"],
}


def setup_logging():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logging.getLogger("earthaccess").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return logging.getLogger("download_cldmsk")


def parse_granule(granule_id: str) -> tuple[str | None, datetime | None]:
    """VJ102IMG.A2024183.0212.021.xxx -> (NOAA20, 2024-07-01 02:12)."""
    m = re.search(r"\.A(\d{4})(\d{3})\.(\d{4})\.", granule_id)
    if not m:
        return None, None
    year, doy, hhmm = int(m.group(1)), int(m.group(2)), int(m.group(3))
    base = datetime(year, 1, 1) + timedelta(days=doy - 1)
    t = base.replace(hour=hhmm // 100, minute=hhmm % 100)

    prefix = granule_id.split(".")[0]
    if prefix.startswith("VJ1"):
        platform = "NOAA20"
    elif prefix.startswith("VJ2"):
        platform = "NOAA21"
    elif prefix.startswith("VNP"):
        platform = "SNPP"
    else:
        platform = None
    return platform, t


def find_existing_l1b(l1b_dir: Path) -> list[str]:
    """Найти уже скачанные IMG гранулы (используем их как «якорь» для CLDMSK)."""
    granules = set()
    for p in l1b_dir.rglob("V*02IMG*.nc"):
        granules.add(p.stem)
    return sorted(granules)


def search_cldmsk(platform: str, t: datetime, bbox: tuple[float, ...]):
    """Попробовать short_names по очереди."""
    t0 = (t - timedelta(minutes=5)).isoformat()
    t1 = (t + timedelta(minutes=25)).isoformat()
    for short_name in CLDMSK_SHORT_NAMES.get(platform, []):
        try:
            res = earthaccess.search_data(
                short_name=short_name,
                bounding_box=bbox,
                temporal=(t0, t1),
            )
            if res:
                return short_name, res
        except Exception:
            continue
    return None, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1b-dir", default="data/l1b_cache")
    ap.add_argument("--bbox", nargs=4, type=float,
                    default=[130.0, 42.0, 140.0, 49.0])
    args = ap.parse_args()

    log = setup_logging()
    l1b_dir = Path(args.l1b_dir)
    bbox = tuple(args.bbox)

    earthaccess.login()

    granules = find_existing_l1b(l1b_dir)
    log.info("Найдено IMG гранул: %d", len(granules))

    pairs = set()
    for gid in granules:
        platform, t = parse_granule(gid)
        if platform and t:
            pairs.add((platform, t))
    log.info("Уникальных (platform, time): %d", len(pairs))

    out_dir = l1b_dir / "CLDMSK"
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for platform, t in sorted(pairs):
        try:
            short_name, results = search_cldmsk(platform, t, bbox)
            if not results:
                log.warning("%s %s: CLDMSK не найдено", platform, t.isoformat())
                continue
            log.info("%s %s -> %s: %d файл(ов)",
                     platform, t.isoformat(), short_name, len(results))
            downloaded = earthaccess.download(results, str(out_dir))
            total += len(downloaded or [])
        except Exception as exc:
            log.exception("%s %s: %s", platform, t.isoformat(), exc)

    log.info("Итого скачано CLDMSK: %d файл(ов) в %s", total, out_dir)
    log.info("Файлы:")
    for p in sorted(out_dir.glob("*.nc")):
        log.info("  %s (%.1f MB)", p.name, p.stat().st_size / 1e6)


if __name__ == "__main__":
    main()