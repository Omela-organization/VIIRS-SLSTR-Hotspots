"""§5.8.1. Источники на общей сетке. Входные каталоги уже привязаны к ячейкам."""

import numpy as np
from scipy.stats import binom

from viirs_slstr_hotspots import constants as C


def significant_tail(count, trials, probability, n_cells):
    """Включаем наблюдаемое count в правый хвост биномиального распределения."""
    if n_cells < 1 or np.any(np.asarray(count) > trials) or np.any(np.asarray(count) < 0):
        raise ValueError("Некорректное число ячеек или обнаружений")
    if not np.all((np.asarray(probability) >= 0) & (np.asarray(probability) <= 1)):
        raise ValueError("Некорректная вероятность")
    return n_cells * binom.sf(np.asarray(count) - 1, trials, probability) <= 1


def archive_classes(
    *,
    years_seen,
    years,
    surface,
    monthly,
    forest,
    wetland,
    snow,
    volcano,
    frp_mad_ratio,
    forest_median_ratio,
):
    """Региональные сводки по всем ячейкам, включая ни разу не сработавшие.

    monthly[i,m] — число обнаружений за все годы в месяце m+1.
    frp_mad_ratio — MAD/медиана FRP каждой ячейки из архива.
    """
    seen = np.asarray(years_seen)
    n = seen.size
    hist = np.asarray(monthly)
    land = np.asarray(surface)
    if (
        years <= 0
        or not n
        or seen.shape != (n,)
        or land.shape != (n,)
        or hist.shape != (n, C.M7_MONTHS)
    ):
        raise ValueError("Проверьте размер архива и помесячную статистику")
    if (
        not np.issubdtype(hist.dtype, np.integer)
        or not np.issubdtype(seen.dtype, np.integer)
        or np.any(hist < 0)
        or np.any(seen < 0)
        or np.any(seen > years)
        or np.any(hist.sum(axis=1) < seen)
        or np.any((seen == 0) != (hist.sum(axis=1) == 0))
    ):
        raise ValueError("Несогласованные счётчики архива")
    repeat = np.zeros(n, bool)
    for kind in np.unique(land):
        group = land == kind
        baseline = group & (seen <= 1)
        if baseline.any():
            q = seen[baseline].mean() / years
            repeat[group] = (seen[group] > 1) & significant_tail(seen[group], years, q, n)
    totals = hist.sum(axis=0)
    order = np.argsort(-totals.astype(float), kind="stable")
    size = np.searchsorted(np.cumsum(totals[order]), C.M7_SEASON_FRACTION * totals.sum()) + 1
    outside = hist[:, order[size:]].sum(axis=1)
    perennial = repeat & significant_tail(outside, hist.sum(axis=1), C.M7_OUTSIDE_SEASON, n)
    classes = np.full(n, "unknown", dtype=C.M7_CLASS_DTYPE)
    classes[repeat] = "recurrent_seasonal"
    classes[perennial] = "persistent_natural_candidate"
    stable = np.asarray(frp_mad_ratio) < forest_median_ratio
    industrial = (~np.asarray(forest, bool) & ~np.asarray(wetland, bool)) | np.asarray(snow, bool)
    classes[perennial & industrial & stable] = "persistent_industrial"
    classes[perennial & np.asarray(volcano, bool)] = "volcano_candidate"
    return classes


def source_layer(ma, product_type, archive=None):
    """Объединение Ma, поля Type и собственного критерия без потери происхождения."""
    ma = np.asarray(ma, bool)
    codes = np.asarray(product_type)
    if ma.shape != codes.shape:
        raise ValueError("Сетки каталогов должны совпадать")
    classes = np.full(ma.shape, "unknown", dtype=C.M7_CLASS_DTYPE)
    if archive is not None:
        if (
            np.shape(archive) != ma.shape
            or not np.isin(archive, (*C.M7_SOURCE_CLASSES, "unknown")).all()
        ):
            raise ValueError("Некорректный архивный слой")
        classes[...] = archive
    own = classes != "unknown"
    land = codes == C.M7_TYPE_LAND
    volcano = codes == C.M7_TYPE_VOLCANO
    classes[land & ~own] = "persistent_natural_candidate"
    classes[ma] = "persistent_industrial"
    classes[volcano] = "volcano_candidate"
    return dict(source_class=classes, from_ma=ma, from_type=land | volcano, from_archive=own)
