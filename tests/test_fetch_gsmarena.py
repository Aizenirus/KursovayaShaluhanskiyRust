"""tools/fetch_gsmarena.py без сети: названия для поиска, проверка «тот ли телефон», разбор ответа GSMArena.
Ответ — официальный пример из контракта OpenAny (iPhone 16 Pro Max, id 13123)."""
import json
from pathlib import Path

import pytest

from tools import fetch_gsmarena as fg

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "gsmarena_iphone16promax.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("brand,full,expected", [
    ("poco", "POCO X7 Pro", "Xiaomi Poco X7 Pro"),
    ("redmagic", "REDMAGIC 10 Pro", "ZTE nubia Red Magic 10 Pro"),
    ("nubia", "nubia Z70 Ultra", "ZTE nubia Z70 Ultra"),
    ("iqoo", "iQOO 13", "vivo iQOO 13"),
    ("vivo", "vivo iQOO 15T", "vivo iQOO 15T"),
    ("lenovo", "Lenovo Legion Y70 (2026)", "Lenovo Legion Y70 2026"),
    ("samsung", "Samsung Galaxy S25 Ultra", "Samsung Galaxy S25 Ultra"),
])
def test_gsm_query(brand, full, expected):
    assert fg.gsm_query({"brand": brand, "full_name": full}) == expected


def phone(full, brand="samsung", has_5g=True):
    return {"brand": brand, "full_name": full, "specs": {"has_5g": has_5g}}


def test_match_status():
    assert fg.match_status(phone("Apple iPhone 16 Pro Max", "apple"), "Apple iPhone 16 Pro Max")[0] == "ok"
    assert fg.match_status(phone("Samsung Galaxy A26"), "Samsung Galaxy A26 5G")[0] == "ok"
    assert fg.match_status(phone("Samsung Galaxy A16", has_5g=False), "Samsung Galaxy A16 5G")[0] == "check"
    assert fg.match_status(phone("realme 12+ 5G", "realme"), "Realme 12+")[0] == "ok"
    assert fg.match_status(phone("realme 12", "realme", has_5g=False), "Realme 12 5G")[0] == "check"
    assert fg.match_status(phone("realme 12+", "realme"), "Realme 12")[0] == "mismatch"
    assert fg.match_status(phone("Samsung Galaxy S25"), "Samsung Galaxy S25 Ultra")[0] == "check"
    assert fg.match_status(phone("Samsung Galaxy S25 Ultra"), "Samsung Galaxy S24 Ultra")[0] == "mismatch"
    assert fg.match_status(phone("Samsung Galaxy S25"), "")[0] == "mismatch"
    assert fg.match_status(phone("POCO X7", "poco"), "Xiaomi Poco X7")[0] == "ok"


def test_parse_sample():
    r = fg.parse_phone(SAMPLE)
    assert r["gsm_id"] == 13123
    assert r["screen_in"] == 6.9 and r["refresh_hz"] == 120 and r["peak_nits"] == 2000
    assert r["display_type"] == "LTPO Super Retina XDR OLED"
    assert r["battery_mah"] == 4685 and r["wireless_w"] == 25
    assert r["weight_g"] == 227 and r["thickness_mm"] == 8.3
    assert r["ip_rating"] == "IP68"
    assert r["has_5g"] is True and r["nfc"] is True and r["esim"] is True
    assert r["ir_port"] is False and r["sd_card"] is False
    assert r["release_date"] == "2024-09"
    assert r["ram_options_gb"] == [8] and r["storage_options_gb"] == [256, 512, 1024]
    assert r["main_camera_count"] == 3 and len(r["main_cameras"]) >= 3
    main = r["main_cameras"][0]
    assert main["mp"] == 48 and main["aperture"] == 1.8 and main["focal_mm"] == 24 and main["ois"]
    tele = next(c for c in r["main_cameras"] if c["role"] == "periscope telephoto")
    assert tele["optical_zoom_x"] == 5
    assert r["video_max"] == "4K"
    assert r["antutu"] == 1838828 and r["antutu_ver"] == "v10"
    assert r["geekbench"] == 8606 and r["geekbench_ver"] == "v6"
    assert r["measured_nits"] == 1796 and r["loudspeaker_lufs"] == -24.4
    assert r["battery_test"] == "Active use score 17:18h"
    assert r["jack35"] is False


def test_overrides_and_resume(tmp_path, monkeypatch):
    ov = tmp_path / "ids.txt"
    ov.write_text("# comment\nfoo-phone\t13123\nbar-phone https://www.gsmarena.com/apple_iphone_16-13317.php\n",
                  encoding="utf-8")
    monkeypatch.setattr(fg, "OVERRIDES", ov)
    monkeypatch.setattr(fg, "OUT_DIR", tmp_path / "out")
    overrides = fg.load_overrides()
    assert overrides == {"foo-phone": {"id": "13123"}, "bar-phone": {"id": "13317"}}
    p = {"slug": "foo-phone", "brand": "x", "full_name": "Foo"}
    assert fg.request_params(p, overrides) == {"id": "13123", "raw": "0", "output": "json"}
    assert fg.needs_fetch(p, overrides, False)
    # уже скачан по поиску → вписали id → перескачать; скачан по этому id → не трогать (не платить дважды)
    (tmp_path / "out").mkdir()
    rec = {"_request": {"params": {"q": "Foo", "raw": "0", "output": "json"}, "http_status": 200}}
    (tmp_path / "out" / "foo-phone.json").write_text(json.dumps(rec), encoding="utf-8")
    assert fg.needs_fetch(p, overrides, False)
    rec["_request"]["params"] = fg.request_params(p, overrides)
    (tmp_path / "out" / "foo-phone.json").write_text(json.dumps(rec), encoding="utf-8")
    assert not fg.needs_fetch(p, overrides, False)
    assert not fg.needs_fetch(p, {}, False)


def test_parse_end_to_end(tmp_path, monkeypatch):
    """Сохранённый ответ → три таблицы; каталог не меняется."""
    out = tmp_path / "gsmarena"
    out.mkdir()
    rec = {"_request": {"slug": "apple-iphone-16-pro-max", "http_status": 200, "request_id": "r1",
                        "params": {"q": "Apple iPhone 16 Pro Max", "raw": "0", "output": "json"}},
           "response": SAMPLE}
    (out / "apple-iphone-16-pro-max.json").write_text(json.dumps(rec), encoding="utf-8")
    for name in ("OUT_DIR", "SPECS_CSV", "REVIEW_CSV", "DIFF_CSV"):
        monkeypatch.setattr(fg, name, out if name == "OUT_DIR" else tmp_path / f"{name}.csv")
    monkeypatch.setattr(fg, "ROOT", tmp_path)
    fg.main(["parse", "--only", "apple-iphone-16-pro-max"])
    import csv
    rows = list(csv.DictReader((tmp_path / "SPECS_CSV.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 1 and rows[0]["match"] == "ok" and rows[0]["gsm_id"] == "13123"
    assert (tmp_path / "DIFF_CSV.csv").exists()


def test_ml_selection_is_429():
    class A:
        only = None
        all = False
        limit = None
    assert len(fg.select(fg.load_catalog(), A)) == 429
