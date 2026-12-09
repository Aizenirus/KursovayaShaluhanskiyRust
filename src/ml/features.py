"""Признаки телефонов: нормализация, веса признаков и PCA.

Веса нужны, чтобы при кластеризации признаки «не перетягивали друг друга»:
без них цена, RAM и AnTuTu (сильно коррелируют) задают почти всё расстояние,
и кластеры получаются просто «дешёвые / дорогие».
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif

from src.preprocess import StandardScalerCustom

PHONE_FEATURES = ["price_rub", "ram_gb", "rom_gb", "battery_mah", "screen_in", "refresh_hz",
                  "weight_g", "camera_score", "antutu_k", "charge_w", "has_5g", "nfc", "esim",
                  "is_ios", "year", "ir_port", "active_h", "standby_d"]

FEATURE_NAMES_RU = {
    "price_rub": "цена", "ram_gb": "ОЗУ", "rom_gb": "память", "battery_mah": "батарея",
    "screen_in": "экран", "refresh_hz": "частота экрана", "weight_g": "вес",
    "camera_score": "камера", "antutu_k": "производительность", "charge_w": "быстрая зарядка",
    "has_5g": "5G", "nfc": "NFC", "esim": "eSIM", "is_ios": "iOS", "year": "новизна", "ir_port": "ИК-порт",
    "active_h": "автономность (активно)", "standby_d": "автономность (ожидание)",
}

# Экспертные веса: что реально отличает телефоны по «характеру».
EXPERT_WEIGHTS = {
    "price_rub": 1.0, "ram_gb": 0.6, "rom_gb": 0.5, "battery_mah": 0.5, "screen_in": 0.9,
    "refresh_hz": 0.6, "weight_g": 0.9, "camera_score": 0.9, "antutu_k": 1.0, "charge_w": 0.6,
    "has_5g": 0.3, "nfc": 0.3, "esim": 0.3, "is_ios": 0.7, "year": 0.4, "ir_port": 0.3,
    "active_h": 0.9, "standby_d": 0.6,
}

# Частота экрана: до 120 Гц каждый герц идёт с коэффициентом 1, выше — только 0.2.
# Разница 120 → 144/165/185 Гц на практике почти незаметна, это в основном маркетинг.
HZ_KNEE, HZ_ABOVE_KNEE = 120, 0.2


def effective_refresh(hz):
    """Эффективная частота: min(hz, 120) + 0.2 · (hz − 120) для частот выше 120 Гц."""
    hz = np.asarray(hz, dtype=float)
    return np.minimum(hz, HZ_KNEE) + HZ_ABOVE_KNEE * np.maximum(hz - HZ_KNEE, 0)


# Признаки, к которым применяется логарифм (сильно скошенные распределения).
LOG_FEATURES = ["price_rub", "ram_gb", "rom_gb", "battery_mah", "antutu_k", "charge_w", "weight_g"]

# Камера. Мегапиксели — плохая мера: у 70% моделей ровно 50 МП, поэтому после стандартизации «200 МП» отрывались
# от остальных на 3 стандартных отклонения и выигрывали подбор у любой модели с хорошей камерой. Вместо мегапикселей —
# итоговая оценка камер из каталога (camera_summary.overall_score, 0–100). У модели без данных о камерах —
# типичная оценка для её цены и года: линейная регрессия оценка ~ ln(цена) + год по моделям с данными
# (R² ≈ 0,73, ошибка на отложенных ≈ 8 баллов). Такая модель не выигрывает и не проигрывает за счёт камеры.
# Если оценок нет вовсе (база без каталога) — мегапиксели с «коленом» на 50 МП, как у частоты экрана.
CAMERA_MIN_KNOWN = 15
CAMERA_MP_KNEE = 50


def release_year(df: pd.DataFrame) -> np.ndarray:
    """Новизна — дробный год выхода: «2025-12» → 2025,96, «2026-01» → 2026,04. По целому году модель декабря
    отставала от январской на целый год. Месяц неизвестен (или расходится с годом больше чем на год) — середина года."""
    year = df["year"].to_numpy(dtype=float)
    out = year + 0.5
    if "release" not in df.columns:
        return out
    rel = df["release"].astype(str).str.extract(r"^(\d{4})-(\d{2})")
    ry, rm = pd.to_numeric(rel[0], errors="coerce").to_numpy(), pd.to_numeric(rel[1], errors="coerce").to_numpy()
    ok = np.isfinite(ry) & np.isfinite(rm) & (rm >= 1) & (rm <= 12) & (np.abs(ry - year) <= 1)
    out[ok] = ry[ok] + (rm[ok] - 0.5) / 12
    return out


def camera_reference(df: pd.DataFrame) -> np.ndarray | None:
    """Коэффициенты подстановки оценки камеры [b0, b_ln_цены, b_год] по моделям с известной оценкой."""
    if "camera_score" not in df.columns:
        return None
    s = pd.to_numeric(df["camera_score"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(s)
    if ok.sum() < CAMERA_MIN_KNOWN:
        return None
    return np.linalg.lstsq(_camera_design(df[ok]), s[ok], rcond=None)[0]


def _camera_design(df: pd.DataFrame) -> np.ndarray:
    return np.c_[np.ones(len(df)), np.log(df["price_rub"].to_numpy(dtype=float)),
                 df["year"].to_numpy(dtype=float) - 2024]


def camera_quality(df: pd.DataFrame, ref: np.ndarray | None = None) -> np.ndarray:
    """Значение признака «камера» для каждой модели (см. комментарий к CAMERA_MIN_KNOWN)."""
    ref = camera_reference(df) if ref is None else ref
    if ref is None:
        mp = df["camera_mp"].to_numpy(dtype=float)
        return np.log1p(np.minimum(mp, CAMERA_MP_KNEE) + 0.1 * np.maximum(mp - CAMERA_MP_KNEE, 0))
    own = (pd.to_numeric(df["camera_score"], errors="coerce").to_numpy(dtype=float)
           if "camera_score" in df.columns else np.full(len(df), np.nan))
    return np.where(np.isfinite(own), own, np.clip(_camera_design(df) @ ref, 0, 100))
# Перцентили для «подрезки» выбросов перед стандартизацией (один «кирпич» на 15 000 мА·ч
# иначе сжимает шкалу батареи у всех остальных моделей).
CLIP_Q = (5, 95)
RUGGED_WEIGHT_G = 300


def is_rugged(df: pd.DataFrame) -> np.ndarray:
    """Защищённый «броневик»: тяжёлый корпус (≥ 300 г). Правило надёжнее, чем надежда на KMeans."""
    return (df["weight_g"].to_numpy(dtype=float) >= RUGGED_WEIGHT_G)


def phone_matrix(df: pd.DataFrame, camera_ref: np.ndarray | None = None) -> np.ndarray:
    data = df.copy()
    data["is_ios"] = (data["os"] == "iOS").astype(float)
    data["refresh_hz"] = effective_refresh(data["refresh_hz"])
    data["camera_score"] = camera_quality(df, camera_ref)
    data["year"] = release_year(df)
    for c in LOG_FEATURES:
        data[c] = np.log1p(data[c].astype(float))
    return data[PHONE_FEATURES].to_numpy(dtype=np.float64)


class PhoneFeatureSpace:
    """StandardScaler (свой, из курса) + веса признаков + PCA для визуализации."""

    def __init__(self, use_weights: bool = True):
        self.use_weights = use_weights
        self.scaler = StandardScalerCustom()
        self.weights_ = np.ones(len(PHONE_FEATURES))
        self.mi_ = None
        self.pca2_ = None
        self.clip_lo_ = self.clip_hi_ = None
        self.camera_ref_ = None  # коэффициенты подстановки оценки камеры (camera_reference)

    def _clip(self, m: np.ndarray) -> np.ndarray:
        return np.clip(m, self.clip_lo_, self.clip_hi_)

    def fit(self, df: pd.DataFrame, labels: np.ndarray | None = None):
        self.camera_ref_ = camera_reference(df)
        m = phone_matrix(df, self.camera_ref_)
        # подрезаем только «непрерывные» признаки; у флагов 0/1 перцентили схлопнулись бы
        lo, hi = np.percentile(m, CLIP_Q, axis=0)
        binary = np.array([len(np.unique(col)) <= 2 for col in m.T])
        self.clip_lo_ = np.where(binary, -np.inf, lo)
        self.clip_hi_ = np.where(binary, np.inf, hi)
        z = self.scaler.fit_transform(self._clip(m))
        if self.use_weights:
            expert = np.array([EXPERT_WEIGHTS[f] for f in PHONE_FEATURES])
            if labels is not None:
                mi = mutual_info_classif(z, labels, random_state=0)
                self.mi_ = mi
                # Информативность признака относительно меток гасится:
                # признаки, которые сильно объясняют метку класса (цена/мощность),
                # уже учтены в метке — в кластеризации им достаточно меньшего веса.
                damp = 1.0 / (1.0 + 2.0 * mi / (mi.max() + 1e-9))
                w = expert * damp
            else:
                w = expert
            with np.errstate(invalid="ignore", divide="ignore"):  # постоянный признак (например, нет iOS) даёт NaN
                corr = np.nan_to_num(np.abs(np.corrcoef(z, rowvar=False)))
            np.fill_diagonal(corr, 0)
            # штраф за избыточность: сильно коррелирующие признаки делят вес между собой
            excess = np.where(corr >= 0.6, corr - 0.6, 0.0).sum(axis=1)
            w = w / (1.0 + 2.0 * excess)
            self.weights_ = w / w.mean()
        self.pca2_ = PCA(n_components=2, random_state=0).fit(self.transform(df))
        return self

    def standardize(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler._transform(self._clip(phone_matrix(df, self.camera_ref_)))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.standardize(df) * np.sqrt(self.weights_)

    def to_2d(self, x: np.ndarray) -> np.ndarray:
        return self.pca2_.transform(x)

    def weights_table(self) -> pd.DataFrame:
        return pd.DataFrame({
            "признак": [FEATURE_NAMES_RU[f] for f in PHONE_FEATURES],
            "вес": self.weights_.round(3),
            "MI с меткой": (self.mi_.round(3) if self.mi_ is not None else np.nan),
        }).sort_values("вес", ascending=False)
