"""Лесная маска Hansen GFC 30 м, тайл 50N_130E (Приморье). HS-03, Д-6."""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MASK_DIR = PROJECT_ROOT / "data" / "external" / "masks"
MASK_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = MASK_DIR / "forest_mask_30m.tif"

COG_URL = (
    "https://storage.googleapis.com/earthenginepartners-hansen/"
    "GFC-2025-v1.13/Hansen_GFC-2025-v1.13_treecover2000_50N_130E.tif"
)

LOCAL_TIF = MASK_DIR / "treecover2000_50N_130E.tif"

AOI = (130.0, 42.0, 140.0, 50.0)
TREECOVER_THRESHOLD = 30

# Размер чанка для построчной обработки (память около 10 МБ)
CHUNK = 1000


def download_file(url, path):
    """Скачивает файл, если его нет локально."""
    if path.exists():
        print(f"Локальный файл найден: {path.name} "
              f"({path.stat().st_size / 1e6:.1f} МБ)")
        return

    import urllib.request

    print(f"Локального файла нет, скачиваю: {url}")

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = 100 * downloaded / total_size
            print(f"\r  {pct:.0f}% ({downloaded / 1e6:.1f} / {total_size / 1e6:.1f} МБ)",
                  end="")

    urllib.request.urlretrieve(url, path, reporthook=progress)
    print(f"\nСохранено: {path.name} ({path.stat().st_size / 1e6:.1f} МБ)")

def main():
    download_file(COG_URL, LOCAL_TIF)

    print(f"\nЧитаю тайл: {LOCAL_TIF.name}")
    with rasterio.open(LOCAL_TIF) as src:
        print(f"  CRS: {src.crs}")
        print(f"  Bounds тайла: {src.bounds}")
        print(f"  Полный размер: {src.width} x {src.height}")

        window = from_bounds(*AOI, src.transform)
        print(f"  Окно: col_off={int(window.col_off)}, row_off={int(window.row_off)}, "
              f"width={int(window.width)}, height={int(window.height)}")

        out_transform = src.window_transform(window)
        out_crs = src.crs

        h = int(window.height)
        w = int(window.width)

        # Создаём выходной массив сразу (uint8, ~1.28 ГБ для 32000×40000)
        # Если памяти мало — можно писать по чанкам в файл
        forest = np.empty((h, w), dtype=np.uint8)

        # Обрабатываем по чанкам строк
        for row_start in range(0, h, CHUNK):
            row_end = min(row_start + CHUNK, h)
            chunk_window = Window(window.col_off, window.row_off + row_start,
                                  w, row_end - row_start)

            treecover = src.read(1, window=chunk_window)

            valid = treecover != 255
            chunk = np.where(valid & (treecover >= TREECOVER_THRESHOLD),
                             np.uint8(1), np.uint8(0))
            chunk[~valid] = 255

            forest[row_start:row_end, :] = chunk

    # Записываем результат
    with rasterio.open(
        OUTPUT_PATH, "w",
        driver="GTiff",
        height=forest.shape[0],
        width=forest.shape[1],
        count=1,
        dtype="uint8",
        crs=out_crs,
        transform=out_transform,
        compress="lzw",
        nodata=255,
    ) as dst:
        dst.write(forest, 1)

    total = forest.size
    forest_px = int(np.sum(forest == 1))
    nodata_px = int(np.sum(forest == 255))
    print(f"\nЗаписано: {OUTPUT_PATH}")
    print(f"  Размер: {forest.shape[1]} x {forest.shape[0]} пикселей @ 30 м")
    print(f"  Лес: {forest_px / total * 100:.1f}%")
    print(f"  Не лес: {(total - forest_px - nodata_px) / total * 100:.1f}%")
    print(f"  Нет данных: {nodata_px / total * 100:.1f}%")


if __name__ == "__main__":
    main()
