"""Sanity-тесты подбора: ловят «поломку смысла» при правке весов и формул.

Запуск:  python -m pytest -q
"""
import numpy as np
import pytest

from src import db
from src.ml.ahp import ahp_weights
from src.ml.classifier import RUGGED_NAME, PhonePipeline
from src.ml.evaluation import ndcg_at_k
from src.ml.features import camera_quality, effective_refresh, is_rugged
from src.ml.labeling import IMPORTANCE_DEFAULTS, PRESETS
from src.ml.recommender import DIVERSITY_MAX_LOSS, MAX_SAME_BRAND_TOP5, recommend, score_phones
from src.preprocess import MinMaxScalerCustom


@pytest.fixture(scope="module")
def pipe():
    db.init_db()
    return PhonePipeline.load() or PhonePipeline(n_surveys=3000).fit(db.get_phones())


def answers(preset="", **kw):
    a = dict(budget_rub=35000, **IMPORTANCE_DEFAULTS, gaming=0, photo=0, work=0, os_pref=0, need_nfc=1,
             esim_pref=0, ir_pref=0, screen_pref=0, min_hz=0, min_rom=128)
    a.update(PRESETS.get(preset, {}))
    a.update(kw)
    return a


# ---------- математика ----------
def test_minmax_constant_column_has_no_nan():
    x = np.array([[1.0, 5.0], [1.0, 7.0], [1.0, 9.0]])
    out = MinMaxScalerCustom().fit_transform(x)
    assert not np.isnan(out).any()


def test_effective_refresh_knee():
    assert effective_refresh(120) == 120
    assert effective_refresh(144) == pytest.approx(124.8)
    assert effective_refresh(60) == 60


def test_ahp_consistent_and_inconsistent():
    w, cr = ahp_weights(["a", "b", "c"], {("a", "b"): 3, ("a", "c"): 9, ("b", "c"): 3})
    assert sum(w.values()) == pytest.approx(1, abs=1e-3) and w["a"] > w["b"] > w["c"] and cr < 0.1
    _, cr_bad = ahp_weights(["a", "b", "c"], {("a", "b"): 9, ("b", "c"): 9, ("a", "c"): 1 / 9})
    assert cr_bad > 0.1


def test_ndcg_perfect_and_empty():
    rel = {"A": 3, "B": 2, "C": 1}
    assert ndcg_at_k(["A", "B", "C"], rel, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["X", "Y", "Z"], rel, 3) == 0.0


# ---------- кластеризация ----------
def test_rugged_phones_are_own_group(pipe):
    rug = is_rugged(pipe.phones_)
    if rug.any():
        groups = set(pipe.clusters_[rug])
        assert len(groups) == 1 and pipe.cluster_names_[groups.pop()] == RUGGED_NAME


def test_no_giant_cluster(pipe):
    sizes = np.bincount(pipe.clusters_)
    assert sizes.max() / sizes.sum() < 0.35  # раньше было 62% в одной группе


def test_soft_bonus_in_range(pipe):
    s = score_phones(pipe, answers())
    assert (s["bonus"] >= 0).all() and (s["bonus"] <= 0.4 + 1e-9).all()


# ---------- смысл выдачи ----------
def test_taxi_top5_long_battery(pipe):
    t = recommend(pipe, answers("Такси и курьер", budget_rub=30000), top_n=5)["table"]
    median = pipe.phones_.loc[pipe.phones_["price_rub"] <= 33000, "active_h"].median()
    assert (t["Активно, ч"] >= median).all()


def test_photo_top5_good_camera(pipe):
    t = recommend(pipe, answers("Фото и видео", budget_rub=40000), top_n=5)["table"]
    assert (t["Камера, МП"] >= 50).all()


def test_camera_feature_is_score_not_megapixels(pipe):
    """«Камера» — оценка камер из каталога: дописанные «200 МП» не меняют признак ни одной модели
    (раньше 200-мегапиксельные модели без данных о камерах занимали верх выдачи в 30–50 тыс.)."""
    ref = pipe.space_.camera_ref_
    assert ref is not None, "в базе нет оценок камер — признак откатился на мегапиксели"
    df = pipe.phones_.copy()
    before = camera_quality(df, ref)
    df["camera_mp"] = 200
    assert np.allclose(camera_quality(df, ref), before)
    # у модели без данных — типичная оценка для её цены и года: в пределах шкалы и не ниже у более дорогой
    unknown = df["camera_score"].isna().to_numpy()
    assert ((before[unknown] >= 0) & (before[unknown] <= 100)).all()
    for year in np.unique(df.loc[unknown, "year"]):
        same = unknown & (df["year"] == year).to_numpy()
        by_price = before[same][np.argsort(df.loc[same, "price_rub"].to_numpy(), kind="stable")]
        assert (np.diff(by_price) >= -1e-9).all()


@pytest.mark.parametrize("preset", list(PRESETS))
def test_top10_within_budget(pipe, preset):
    t = recommend(pipe, answers(preset, budget_rub=40000))["table"]
    assert (t["Цена, ₽"] <= 40000 * 1.2).all()


@pytest.mark.parametrize("preset", list(PRESETS))
def test_diversity(pipe, preset):
    a = answers(preset, budget_rub=40000)
    t = recommend(pipe, a)["table"]
    brands = t["Телефон"].head(5).str.split().str[0]
    assert brands.value_counts().max() <= MAX_SAME_BRAND_TOP5
    if t["Кластер"].nunique() < 3:
        # меньше трёх групп — только если лучшая модель новой группы уступала 8-му месту больше DIVERSITY_MAX_LOSS
        s = score_phones(pipe, a)
        groups = set(t["Кластер"])
        other = [i for i in np.argsort(-s["score"], kind="stable")
                 if s["feasible"][i] and pipe.cluster_names_[int(pipe.clusters_[i])] not in groups]
        assert not other or s["score"][other[0]] < t["Оценка"].iloc[7] - DIVERSITY_MAX_LOSS + 0.01


def test_hint_when_requirements_too_strict(pipe):
    r = recommend(pipe, answers(budget_rub=12000, esim_pref=2, ir_pref=2))
    assert r["hint"] is not None and r["hint"]["text"]


# ---------- жёсткие требования, вилка цены, сегменты ----------
def test_ios_requirement_is_a_filter(pipe):
    """Система «iOS» — в топ-10 только Apple (раньше штраф проигрывал «цифрам» Android)."""
    t = recommend(pipe, answers(budget_rub=120000, os_pref=2), top_n=10)["table"]
    assert all(n.startswith("Apple") for n in t["Телефон"]), list(t["Телефон"])


def test_unmet_requirement_is_labelled(pipe):
    """Если подходящих меньше, чем строк, добор неподходящими подписан «не подходит: …»."""
    t = recommend(pipe, answers(budget_rub=120000, os_pref=2), top_n=30)["table"]
    android = t[~t["Телефон"].str.startswith("Apple")]
    assert len(android) and android["Почему"].str.contains("не подходит: система").all()


def test_price_floor(pipe):
    """Вилка 60–100 тыс.: все подходящие модели в топ-10 не дешевле 54 тыс. (−10%)."""
    t = recommend(pipe, answers(budget_min=60000, budget_rub=100000), top_n=10)["table"]
    assert t["Цена, ₽"].min() >= 54000


@pytest.mark.parametrize("lo,hi,n", [(0, 100000, 3), (25000, 40000, 2), (31000, 59000, 0), (30000, 60000, 0)])
def test_segments_split_and_borders(pipe, lo, hi, n):
    from src.ml.recommender import recommend_by_segments
    segs = recommend_by_segments(pipe, answers(budget_min=lo, budget_rub=hi))
    assert len(segs) == n
    for s in segs:  # строгие границы: сегменты не пересекаются
        prices = s["res"]["table"]["Цена, ₽"]
        assert prices.between(s["lo"], s["hi"]).all(), (s["title"], prices.tolist())
