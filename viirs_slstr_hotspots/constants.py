"""Группа 1. Физические константы"""

# Источник значений: ТЗ VIIRS-SLSTR-Hotspots v7, приложение Б, группа 1.

# Первая радиационная постоянная
C1 = 1.191042972e8

# Вторая радиационная постоянная
C2 = 1.4387769e4

# Постоянная Стефана-Больцмана
SIGMA = 5.670374419e-8

# Эллипсоид WGS 84: большая полуось
WGS84_A = 6_378_137.0

# Эллипсоид WGS 84: обратное сжатие
WGS84_INV_F = 298.257223563


"""Группа 2. Статистические константы"""

# Источник значений: ТЗ VIIRS-SLSTR-Hotspots v7, приложение Б, группа 2.

# MAD -> СКО для нормального шума
MAD_TO_STD = 1.4826

# Межквартильный размах -> СКО для нормального шума; масштаб по гистограмме
IQR_TO_STD = 1.349

# Константа Тьюки: 95% эффективности при нормальном шуме
TUKEY_C = 4.685

# Относительная стандартная ошибка MAD
MAD_REL_SE_COEF = 1.17

# Стандартная ошибка медианы
MEDIAN_SE_COEF = 1.25

# Квантиль 97,5% нормального распределения
Z_975 = 1.96

# Диапазон температур пламени для a
FLAME_T_MIN = 650.0
FLAME_T_MAX = 1350.0



"""Группа 2. Параметры приборов"""

# Источник значений: ТЗ VIIRS-SLSTR-Hotspots v7, приложение Б, группа 2.

# Насыщение канала I4
I4_SATURATION_K = 367.0

# Нижняя граница "заворота" I4
I4_FOLDED_K = 208.0

# Насыщение канала S7
S7_SATURATION_K = 311.0

# Граница линейности S7
S7_LINEARITY_K = 306.0

# Радиометрический шум яркости I4
I4_NOISE = 0.05

# Радиометрический шум яркости M13
M13_NOISE = 0.007

# Границы зон объединения VIIRS
VIIRS_AGGREGATION_BOUNDARY_1 = 31.6
VIIRS_AGGREGATION_BOUNDARY_2 = 44.7

# Число I-строк в одном скане VIIRS
VIIRS_I_ROWS_PER_SCAN = 32

# Доля столбцов строки скана, перекрытых следующим сканом, при которой строка – дубль bow-tie
BOWTIE_OVERLAP_FRACTION = 0.5

# Радиус поиска двойника пикселя в соседнем скане, градусы (около одного пикселя 375 м); PROPOSED
BOWTIE_MATCH_RADIUS_DEG = 0.0035


# Синтетические очаги и модель ФРТ (#149)
FRP_MIN_MW = 0.05
FRP_MAX_MW = 50.0
WATTS_PER_MW = 1_000_000
PSF_SEED = 149
# PROPOSED: номинальная полная ширина на полувысоте в метрах (строка, столбец).
# Это приближение одним элементом разрешения, не калибровка прибора.
PSF_FWHM_M = {
    "VIIRS_I": (375.0, 375.0),
    "VIIRS_M": (750.0, 750.0),
    "SLSTR_NADIR": (1000.0, 1000.0),
    "SLSTR_OBLIQUE": (1000.0, 1000.0),
}
VIIRS_THERMAL_BANDS = {"I04": "I4", "I05": "I5", "M13": "M13", "M15": "M15"}
M01_FIRE_FIELDS = {
    "VIIRS_I": ("pixel_area_i", ("I04", "I05")),
    "VIIRS_M": ("pixel_area_m", ("M13", "M15")),
}
FIRE_EXAMPLE_AREA_M2 = 50.0
FIRE_EXAMPLE_T_K = 800.0
FIRE_EXAMPLE_BACKGROUND_K = 290.0
VIIRS_I_PER_M_AXIS = 2


# HS-12, §5.8 и §5.8.1. Биты совместимы с docs/contracts/QUALITY_FLAGS.md.
M7_NOISE_MARGIN = 3.0
M7_SEASON_FRACTION = 0.9
M7_OUTSIDE_SEASON = 0.1
M7_MONTHS = 12
M7_TYPE_VOLCANO = 1
M7_TYPE_LAND = 2
M7_CLOUD_EDGE = 1 << 5
M7_GLINT = 1 << 6
M7_BRIGHT_SURFACE = 1 << 7
M7_PERSISTENT = 1 << 8
M7_SEASONAL = 1 << 9
M7_WATER_ADJACENT = 1 << 13
M7_F1_OVERSHOOT = 1 << 14
M7_CLUSTER_ONLY = 1 << 16
M7_SLSTR_VIEWS = ("SLSTR_nadir", "SLSTR_oblique")
M7_SOURCE_CLASSES = (
    "persistent_industrial", "persistent_natural_candidate", "volcano_candidate",
    "recurrent_seasonal",
)
M7_CLASS_DTYPE = "U32"
M7_DECISION_DTYPE = "U18"

# Учебные входные данные HS-12. В рабочем режиме E0 и d берутся из метаданных.
M7_DEMO_FRP_MW = 1.0
M7_DEMO_E0 = 10.0
M7_DEMO_SZA_DEG = 30.0
M7_DEMO_D_AU = 1.0
M7_DEMO_RHO = 0.05
M7_DEMO_SHAPE = (48, 64)

# Из больших архивов M01–M04 читаются только необходимые M7 поля.
M7_INPUT_FIELDS = {
    "m01_path": ("I04_bt", "M13_bt", "M10_refl", "M11_refl", "pixel_area_i",
                 "pixel_area_m", "glint_i", "sza_i", "e0", "d_au", "S7_bt", "F1_bt",
                 "S5_refl", "S6_refl", "S7_um", "S7_rsr", "F1_um", "F1_rsr"),
    "mask_path": ("flags", "background", "secondary_saturated", "f1_overshoot"),
    "surface_path": ("background_clear", "cloud_edge", "water_adjacent"),
    "m04_path": ("background_window", "secondary_background_bt", "secondary_mad",
                 "block_size", "s_rho"),
}
