"""Пример поиска гранул VIIRS через Earthdata."""

import random
from datetime import UTC, datetime
from pathlib import Path

import earthaccess
from satpy import Scene
from shapely.geometry import Polygon

from viirs_slstr_hotspots.acquisition.search import search_granules
from viirs_slstr_hotspots.readers.preview import export_preview

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    polygon = Polygon(
        [
            (37.0, 55.0),
            (38.0, 55.0),
            (38.0, 56.0),
            (37.0, 56.0),
            (37.0, 55.0),
        ]
    )

    print("Авторизация в NASA Earthdata (переменные окружения или _netrc)...")
    earthaccess.login()

    records = search_granules(
        polygon,
        datetime(2024, 7, 15, tzinfo=UTC),
        datetime(2024, 7, 16, tzinfo=UTC),
        ["NOAA20"],
        ["IMG"],
    )

    radiometry_records = [record for record in records if record.product_type == "L1B"]
    geolocation_records = [record for record in records if record.product_type == "GEO"]
    if not radiometry_records or not geolocation_records:
        raise RuntimeError("Поиск не вернул одновременно L1B и GEO гранулы.")

    radiometry = random.choice(radiometry_records)
    radiometry_time = radiometry.start_time or radiometry.acquisition_time
    timed_geolocation = [
        (
            abs(
                ((record.start_time or record.acquisition_time) - radiometry_time)
                .total_seconds()
            ),
            record,
        )
        for record in geolocation_records
        if radiometry_time is not None
        and (record.start_time or record.acquisition_time) is not None
    ]
    if timed_geolocation:
        minimum_delta = min(delta for delta, _ in timed_geolocation)
        closest = [record for delta, record in timed_geolocation if delta == minimum_delta]
        geolocation = random.choice(closest)
    else:
        geolocation = random.choice(geolocation_records)
        print("Времена гранул отсутствуют; GEO выбрана случайно.")

    print(f"Радиометрия: {radiometry.cmr_granule_id}")
    print(f"Геолокация: {geolocation.cmr_granule_id}")

    download_dir = PROJECT_ROOT / "data" / "demo_viirs" / "downloads"
    download_dir.mkdir(parents=True, exist_ok=True)
    radiometry_files = earthaccess.download(
        [radiometry.earthaccess_result],
        str(download_dir),
        show_progress=True,
    )
    geolocation_files = earthaccess.download(
        [geolocation.earthaccess_result],
        str(download_dir),
        show_progress=True,
    )
    if not radiometry_files or not geolocation_files:
        raise RuntimeError("Earthaccess не вернул пути скачанных файлов.")

    radiometry_path = Path(radiometry_files[0])
    geolocation_path = Path(geolocation_files[0])
    for path in (radiometry_path, geolocation_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Файл не скачан или пуст: {path}")
        print(f"Скачан файл: {path}")

    scene = Scene(
        filenames=[str(radiometry_path), str(geolocation_path)],
        reader="viirs_l1b",
    )
    scene = scene.crop(ll_bbox=polygon.bounds)
    channels = ["I01", "I02", "I03"]
    available = set(scene.available_dataset_names())
    missing = [channel for channel in channels if channel not in available]
    if missing:
        raise RuntimeError(f"Satpy не нашёл каналы: {', '.join(missing)}")
    scene.load(channels)

    preview_path = PROJECT_ROOT / "runs" / "demo_viirs" / "noaa20_img_preview.png"
    metadata_path = preview_path.with_suffix(".json")
    result = export_preview(
        {channel: scene[channel] for channel in channels},
        channel_order=channels,
        output_path=preview_path,
        metadata_path=metadata_path,
        metadata={
            "platform": radiometry.platform,
            "resolution": radiometry.resolution,
            "radiometry_granule": radiometry.cmr_granule_id,
            "geolocation_granule": geolocation.cmr_granule_id,
        },
    )
    print(f"Превью сохранено: {result['preview_path']}")
    print(f"Метаданные сохранены: {result['preview_metadata_path']}")


if __name__ == "__main__":
    main()
