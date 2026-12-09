"""SQLite-база: телефоны, их фотографии, анкеты опроса, отзывы пользователя и история цен."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import check_data_quality
from src.paths import DATA_DIR
from src.preprocess import drop_invalid, handle_missing

DB_PATH = DATA_DIR / "phones.db"
SEED_PATH = DATA_DIR / "phones_seed.csv"
HISTORY_SEED_PATH = DATA_DIR / "price_history_seed.csv"
PHOTOS_SEED_PATH = DATA_DIR / "phone_photos_seed.csv"

NUMERIC_COLS = ["year", "price_rub", "ram_gb", "rom_gb", "battery_mah", "screen_in",
                "refresh_hz", "weight_g", "camera_mp", "antutu_k", "charge_w",
                "has_5g", "nfc", "esim", "ir_port"]
CATEGORY_VALUES = {"os": ["Android", "iOS", "HarmonyOS"]}
# Итоговая оценка камер из каталога (0–100). Не в NUMERIC_COLS: пропуск не заменяется средним по базе —
# «нет данных» остаётся пустым, а признак модели подставляет типичную оценку по цене и году (src/ml/features.py).
CAMERA_SCORE = "camera_score"
# месяц выхода «ГГГГ-ММ» из каталога (пусто — неизвестен); признак «новизна» — дробный год (features.release_year)
RELEASE = "release"

SCHEMA = """
CREATE TABLE IF NOT EXISTS phones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand TEXT, model TEXT UNIQUE, os TEXT, year INTEGER,
    price_rub REAL, ram_gb REAL, rom_gb REAL, battery_mah REAL, screen_in REAL,
    refresh_hz REAL, weight_g REAL, camera_mp REAL, antutu_k REAL, charge_w REAL,
    has_5g INTEGER, nfc INTEGER, esim INTEGER, ir_port INTEGER DEFAULT 0,
    active_h REAL, standby_d REAL, archived INTEGER DEFAULT 0, camera_score REAL, release TEXT,
    price_source TEXT DEFAULT 'seed', price_updated TEXT
);
CREATE TABLE IF NOT EXISTS survey_answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created TEXT, answers TEXT, predicted_class INTEGER
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    survey_id INTEGER, phone_id INTEGER, liked INTEGER, created TEXT
);
CREATE TABLE IF NOT EXISTS price_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phone_id INTEGER, price_rub REAL, source TEXT, created TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
-- ссылки на фотографии телефона: url — сам снимок; author/license — атрибуция (для свободных лицензий обязательна);
-- source_page — страница файла; origin: seed — из data/phone_photos_seed.csv, user — добавлено вручную
CREATE TABLE IF NOT EXISTS phone_photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phone_id INTEGER NOT NULL, url TEXT NOT NULL, author TEXT, license TEXT, source_page TEXT,
    position INTEGER DEFAULT 0, origin TEXT DEFAULT 'user',
    UNIQUE(phone_id, url)
);
CREATE INDEX IF NOT EXISTS idx_photos_phone ON phone_photos(phone_id, position);
-- индексы под частые запросы: фильтры каталога, история цен телефона, отзывы по анкете
CREATE INDEX IF NOT EXISTS idx_phones_price ON phones(price_rub);
CREATE INDEX IF NOT EXISTS idx_phones_brand ON phones(brand);
CREATE INDEX IF NOT EXISTS idx_history_phone_date ON price_history(phone_id, created);
CREATE INDEX IF NOT EXISTS idx_feedback_survey ON feedback(survey_id);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect():
    """Соединение с транзакцией: commit при успехе, rollback при ошибке, затем закрытие."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def estimate_autonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Оценочная модель автономности (не замер!).

    active_h  — часов активного использования (экран включён): ёмкость / средний ток,
                ток растёт с диагональю, частотой экрана и мощностью чипа;
    standby_d — дней в режиме ожидания: ёмкость / фоновый ток (5G и мощный чип тратят больше).
    Новые поколения чипов экономичнее — поправка до −12% за 3 года.

    Вклад чипа — 0.012 мА на тысячу баллов AnTuTu (было 0.04). При обычном использовании (браузер, видео,
    соцсети) чип работает далеко от пиковой мощности, а флагманские чипы на 3 нм на такой нагрузке не прожорливее
    средних. С 0.04 чип давал до 20% тока: OPPO Reno16 (6700 мА·ч, AnTuTu 1 млн) «работал» 16,6 ч,
    а OnePlus 15R (7400 мА·ч, 3 млн) — 13,8 ч, то есть приоритет «долго без розетки» тянул к слабым чипам.
    """
    df = df.copy()
    eff = 1.0 - 0.04 * (df["year"] - 2023).clip(0, 3)
    foldable = (df["screen_in"] > 7.5).astype(float)
    active_ma = (380 + 55 * (df["screen_in"] - 6.0) + 0.35 * (df["refresh_hz"] - 60)
                 + 0.012 * df["antutu_k"] + 120 * foldable) * eff
    idle_ma = (9 + 3 * df["has_5g"] + 0.002 * df["antutu_k"]) * eff
    df["active_h"] = (df["battery_mah"] / active_ma).round(1)
    df["standby_d"] = (df["battery_mah"] / idle_ma / 24).round(1)
    return df


def clean_phone_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Проверка и очистка таблицы телефонов функциями из курса."""
    if "ir_port" not in df.columns:
        df = df.assign(ir_port=0)
    # оценка камер: нечисло или вне 0–100 — «нет данных» (пусто), а не ошибка строки
    cam = pd.to_numeric(df[CAMERA_SCORE], errors="coerce") if CAMERA_SCORE in df.columns else np.nan
    df = df.assign(**{CAMERA_SCORE: pd.Series(cam, index=df.index).where(lambda s: s.between(0, 100))})
    rel = df[RELEASE].astype(str).str.extract(r"^(\d{4}-\d{2})")[0] if RELEASE in df.columns else None
    df = df.assign(**{RELEASE: rel})
    report = check_data_quality(df, NUMERIC_COLS, CATEGORY_VALUES)
    df = drop_invalid(df, numeric_cols=NUMERIC_COLS, category_values=CATEGORY_VALUES)
    df = handle_missing(df, "dropnan", columns=["brand", "model", "price_rub"])
    # цена ≤ 0 — опечатка или заглушка: log(цены) в модели справедливой цены дал бы NaN и ошибку при запуске
    bad_price = df["price_rub"] <= 0
    report["bad_price"] = df.loc[bad_price, "model"].astype(str).tolist()[:10]
    df = df[~bad_price]
    df = handle_missing(df, "mean", columns=[c for c in NUMERIC_COLS if c in df.columns])
    return estimate_autonomy(df), report


def upsert_phones(df: pd.DataFrame, source: str = "seed") -> int:
    df, _ = clean_phone_frame(df)
    cols = ["brand", "model", "os"] + NUMERIC_COLS + ["active_h", "standby_d", CAMERA_SCORE, RELEASE]
    rows = [tuple(None if c in (CAMERA_SCORE, RELEASE) and pd.isna(r[c]) else r[c] for c in cols)
            + (r.get("price_source", source) or source, _now()) for _, r in df.iterrows()]
    placeholders = ",".join("?" * (len(cols) + 2))
    update = ",".join(f"{c}=excluded.{c}" for c in cols[1:] + ["price_source", "price_updated"])
    with connect() as conn:
        conn.executemany(
            f"INSERT INTO phones ({','.join(cols)},price_source,price_updated) VALUES ({placeholders}) "
            f"ON CONFLICT(model) DO UPDATE SET {update}", rows)
    return len(rows)


def _seed_hash() -> str:
    h = hashlib.md5(SEED_PATH.read_bytes())
    for extra in (HISTORY_SEED_PATH, PHOTOS_SEED_PATH):
        if extra.exists():
            h.update(extra.read_bytes())
    return h.hexdigest()


def _load_history_seed(conn) -> int:
    """История цен (Telegram + августовская оценка, tools/merge_sources.py) → таблица price_history."""
    if not HISTORY_SEED_PATH.exists():
        return 0
    hist = pd.read_csv(HISTORY_SEED_PATH)
    ids = dict(conn.execute("SELECT model, id FROM phones").fetchall())
    rows = [(ids[m], float(p), s, d) for m, d, s, p in hist[["model", "date", "source", "price_rub"]].itertuples(
        index=False) if m in ids]
    conn.execute("DELETE FROM price_history WHERE source LIKE 'telegram:%' OR source LIKE 'оценка%'")
    conn.executemany("INSERT INTO price_history (phone_id, price_rub, source, created) VALUES (?,?,?,?)", rows)
    return len(rows)


def _load_photo_seed(conn) -> int:
    """Ссылки на фото из data/phone_photos_seed.csv → таблица phone_photos (свои ссылки пользователя не трогаем)."""
    if not PHOTOS_SEED_PATH.exists():
        return 0
    seed = pd.read_csv(PHOTOS_SEED_PATH, dtype=str).fillna("")
    ids = dict(conn.execute("SELECT model, id FROM phones").fetchall())
    rows = [(ids[r.model], r.url, r.author, r.license, r.source_page, int(r.position or 0))
            for r in seed.itertuples(index=False) if r.model in ids and r.url]
    conn.execute("DELETE FROM phone_photos WHERE origin='seed'")
    conn.executemany("INSERT OR IGNORE INTO phone_photos (phone_id, url, author, license, source_page, position, origin) "
                     "VALUES (?,?,?,?,?,?,'seed')", rows)
    return len(rows)


def get_photos(phone_id: int | None = None) -> pd.DataFrame:
    """Фото телефонов по порядку показа; phone_id=None — все."""
    where, args = ("WHERE phone_id=?", (phone_id,)) if phone_id is not None else ("", ())
    with connect() as conn:
        return pd.read_sql_query(f"SELECT * FROM phone_photos {where} ORDER BY phone_id, position, id", conn, params=args)


def add_photo(phone_id: int, url: str, author: str = "", license: str = "", source_page: str = "") -> None:
    """Добавить свою ссылку на фото телефона (в конец списка его фото)."""
    if not url.startswith(("http://", "https://", "/")):
        raise ValueError("Ссылка на фото должна начинаться с http://, https:// или / (файл в папке photos).")
    with connect() as conn:
        pos = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM phone_photos WHERE phone_id=?",
                           (phone_id,)).fetchone()[0]
        conn.execute("INSERT OR IGNORE INTO phone_photos (phone_id, url, author, license, source_page, position, origin) "
                     "VALUES (?,?,?,?,?,?,'user')", (phone_id, url, author, license, source_page, pos))


def init_db() -> None:
    """Создать схему; при изменении встроенного датасета синхронизировать с ним базу."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.executescript(SCHEMA)
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(phones)")}
        for col, sql_type in (("ir_port", "INTEGER DEFAULT 0"), ("active_h", "REAL"), ("standby_d", "REAL"),
                              ("archived", "INTEGER DEFAULT 0"), (CAMERA_SCORE, "REAL"),
                              (RELEASE, "TEXT")):
            if col not in columns:  # база от старой версии приложения
                conn.execute(f"ALTER TABLE phones ADD COLUMN {col} {sql_type}")
                conn.execute("DELETE FROM meta WHERE key='seed_hash'")  # пересчитать из датасета
        row = conn.execute("SELECT value FROM meta WHERE key='seed_hash'").fetchone()
    if row and row["value"] == _seed_hash():
        return
    seed = pd.read_csv(SEED_PATH)
    with connect() as conn:
        # модели, которых больше нет в датасете, удаляем (кроме импортированных пользователем)
        marks = ",".join("?" * len(seed))
        conn.execute(f"DELETE FROM phones WHERE model NOT IN ({marks}) AND price_source NOT LIKE 'csv:%'",
                     list(seed["model"]))
    upsert_phones(seed, "seed")
    with connect() as conn:
        _load_history_seed(conn)
        _load_photo_seed(conn)
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('seed_hash', ?)", (_seed_hash(),))
        conn.execute("ANALYZE")  # обновить статистику для планировщика запросов


REQUIRED_COLS = ["brand", "model", "os", "price_rub"]


def read_phone_csv(path: str) -> pd.DataFrame:
    """CSV из Excel бывает в cp1251 и с разделителем «;» — пробуем UTF-8, затем cp1251; разделитель угадываем."""
    last = None
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    raise ValueError(f"Не удалось прочитать файл: неизвестная кодировка ({last}). Сохраните CSV в UTF-8.")


def import_csv(path: str) -> tuple[int, dict]:
    df = read_phone_csv(path).drop(columns=["price_source"], errors="ignore")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"В файле нет обязательных колонок: {', '.join(missing)}. "
                         f"Нужны как минимум: {', '.join(REQUIRED_COLS)} (остальные характеристики — по возможности).")
    medians = pd.read_csv(SEED_PATH, usecols=NUMERIC_COLS).median()
    for col in NUMERIC_COLS:  # колонки нет совсем — типичное значение из встроенной базы
        if col not in df.columns:
            df[col] = medians[col]
    cleaned, report = clean_phone_frame(df)
    if cleaned.empty:
        raise ValueError("После проверки не осталось ни одной корректной строки (цена > 0, бренд и модель заданы).")
    return upsert_phones(df, f"csv:{Path(path).name}"), report


def get_phones(include_archived: bool = False) -> pd.DataFrame:
    """Телефоны для подбора. Архивные (сняты с продажи) по умолчанию не показываются."""
    # цена ≤ 0 могла попасть в базу из старого импорта CSV — такие строки в подбор и модели не отдаём
    where = "WHERE price_rub > 0" + ("" if include_archived else " AND COALESCE(archived, 0) = 0")
    with connect() as conn:
        return pd.read_sql_query(f"SELECT * FROM phones {where} ORDER BY price_rub", conn)


def set_archived(phone_id: int, archived: bool) -> None:
    with connect() as conn:
        conn.execute("UPDATE phones SET archived=? WHERE id=?", (int(archived), phone_id))


def get_price_history(phone_id: int | None = None) -> pd.DataFrame:
    """История цен: дата, цена, источник (Telegram-каналы и обновления через API)."""
    sql = "SELECT phone_id, substr(created, 1, 10) AS date, price_rub, source FROM price_history"
    args = ()
    if phone_id is not None:
        sql += " WHERE phone_id = ?"
        args = (phone_id,)
    with connect() as conn:
        return pd.read_sql_query(sql + " ORDER BY created", conn, params=args)


def update_price(phone_id: int, price: float, source: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE phones SET price_rub=?, price_source=?, price_updated=? WHERE id=?",
                     (price, source, _now(), phone_id))
        conn.execute("INSERT INTO price_history (phone_id, price_rub, source, created) VALUES (?,?,?,?)",
                     (phone_id, price, source, _now()))


def save_survey(answers: dict, predicted_class: int) -> int:
    with connect() as conn:
        cur = conn.execute("INSERT INTO survey_answers (created, answers, predicted_class) VALUES (?,?,?)",
                           (_now(), json.dumps(answers, ensure_ascii=False), predicted_class))
        return cur.lastrowid


def save_feedback(survey_id: int, phone_id: int, liked: bool) -> None:
    with connect() as conn:
        conn.execute("INSERT INTO feedback (survey_id, phone_id, liked, created) VALUES (?,?,?,?)",
                     (survey_id, phone_id, int(liked), _now()))


def get_liked_feedback(liked: bool = True) -> list[tuple[dict, int]]:
    """Пары (анкета, id телефона) с отзывом «подходит» (или «не подходит» при liked=False).

    Анкеты старых версий (без новых полей) пропускаются.
    """
    from src.ml.labeling import SURVEY_FIELDS
    with connect() as conn:
        rows = conn.execute(
            "SELECT s.answers, f.phone_id FROM feedback f JOIN survey_answers s ON s.id = f.survey_id "
            "WHERE f.liked = ?", (int(liked),)).fetchall()
    pairs = [(json.loads(r["answers"]), r["phone_id"]) for r in rows]
    return [(a, pid) for a, pid in pairs if all(k in a for k in SURVEY_FIELDS)]


def stats() -> dict:
    with connect() as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("phones", "survey_answers", "feedback", "price_history")}
