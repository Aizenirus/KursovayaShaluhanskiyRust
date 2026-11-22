"""Характеристики смартфонов каталога с GSMArena через OpenAny (GSMArena phone specs API, продавец apish).

Контракт: https://openany.si/apis/96be2cc0-db1e-4897-9315-86cf70ef99a8
  GET https://api.openany.si/v1/agent-apis/apish/gsmarena/v1/phone?q=...&raw=0&output=json
  Authorization: Bearer <OPENANY_API_KEY>
  Цена: $0.002 за кредит (`credits_used` в ответе), не больше 1 кредита ($0.002) на запрос.
  Неудачный поиск и ответ из 24-часового кэша тоже стоят кредит.

Команды (по порядку):
  python tools/fetch_gsmarena.py plan            — что будет скачано и сколько стоит (без сети, бесплатно)
  python tools/fetch_gsmarena.py check           — ключ и баланс OpenAny (бесплатно)
  python tools/fetch_gsmarena.py fetch           — скачать (ПЛАТНО; спросит подтверждение)
  python tools/fetch_gsmarena.py parse           — разобрать скачанное в таблицы (без сети)

По умолчанию берутся модели с `in_ml: true` (429 шт.); `--all` — весь каталог, `--only slug1,slug2` — выбранные,
`--limit N` — первые N (для пробы).

Ключ: переменная окружения OPENANY_API_KEY или строка OPENANY_API_KEY=... в файле .env в корне проекта.
Ключ никуда не печатается и не сохраняется.

Пишет:
  data/sources/gsmarena/<slug>.json      — ответ API как есть + сведения о запросе (повторно не скачивается)
  data/sources/gsmarena/_log.csv         — журнал запросов: request_id, статус, кредиты
  data/sources/gsmarena_specs.csv        — разобранные характеристики в полях каталога (parse)
  data/sources/gsmarena_review.csv       — модели, где GSMArena нашёл не тот телефон или ничего (parse)
  data/sources/gsmarena_diff.csv         — расхождения с каталогом по каждому полю (parse)

Если поиск по названию нашёл не ту модель — впишите правильный id или ссылку GSMArena в
tools/catalog_data/gsmarena_ids.txt (строка `slug<TAB>13123` или `slug<TAB>https://www.gsmarena.com/...php`)
и запустите `fetch` ещё раз: перескачаются только эти модели.

Только стандартная библиотека.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "data" / "catalog" / "phones"
OUT_DIR = ROOT / "data" / "sources" / "gsmarena"
LOG = OUT_DIR / "_log.csv"
SPECS_CSV = ROOT / "data" / "sources" / "gsmarena_specs.csv"
REVIEW_CSV = ROOT / "data" / "sources" / "gsmarena_review.csv"
DIFF_CSV = ROOT / "data" / "sources" / "gsmarena_diff.csv"
OVERRIDES = ROOT / "tools" / "catalog_data" / "gsmarena_ids.txt"
ENV_FILE = ROOT / ".env"

API_ID = "96be2cc0-db1e-4897-9315-86cf70ef99a8"
GATEWAY = "https://api.openany.si"
API_PATH = "/v1/agent-apis/apish/gsmarena/v1/phone"
ACCOUNT_URL = "https://openany.si/api/v1/agent-api-account"
PRICE_PER_CREDIT_USD = 0.002          # из контракта: 2000 micro-USD за кредит
MAX_CREDITS_PER_CALL = 1              # из контракта: max_quantity 1
TIMEOUT_S = 130                       # у продавца бюджет 120 с на запрос
PAUSE_S = 0.4                         # пауза между запросами
UA = "PhonePickerCatalog/0.3 (course project; gsmarena via openany)"

# Как бренд каталога называется на GSMArena (поиск идёт по полному имени).
GSM_PREFIX = {
    "poco": ("POCO ", "Xiaomi Poco "),
    "redmagic": ("REDMAGIC ", "ZTE nubia Red Magic "),
    "nubia": ("nubia ", "ZTE nubia "),
    "iqoo": ("iQOO ", "vivo iQOO "),
}


# ───────────────────────────── каталог и запросы ─────────────────────────────

def load_catalog() -> list[dict]:
    phones = []
    for f in sorted(CATALOG.glob("*/*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        p["_file"] = f
        phones.append(p)
    return phones


def select(phones: list[dict], args) -> list[dict]:
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        chosen = [p for p in phones if p["slug"] in want]
        missing = want - {p["slug"] for p in chosen}
        if missing:
            sys.exit(f"Нет в каталоге: {', '.join(sorted(missing))}")
    elif args.all:
        chosen = phones
    else:
        chosen = [p for p in phones if p.get("in_ml")]
    if args.limit:
        chosen = chosen[: args.limit]
    return chosen


def gsm_query(p: dict) -> str:
    """Название телефона так, как его пишет GSMArena (Xiaomi Poco X7, ZTE nubia Red Magic 10 Pro, vivo iQOO 13)."""
    name = p["full_name"].strip()
    rule = GSM_PREFIX.get(p["brand"])
    if rule and name.lower().startswith(rule[0].lower()):
        name = rule[1] + name[len(rule[0]):]
    name = re.sub(r"\((\d{4})\)", r"\1", name)          # Lenovo Legion Y70 (2026) → Lenovo Legion Y70 2026
    return name


def load_overrides() -> dict[str, dict]:
    """slug → {'id': ...} или {'url': ...} из tools/catalog_data/gsmarena_ids.txt."""
    out: dict[str, dict] = {}
    if not OVERRIDES.exists():
        return out
    for n, line in enumerate(OVERRIDES.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            sys.exit(f"{OVERRIDES.name}:{n}: нужно `slug<TAB>id или ссылка`, а не {line!r}")
        slug, ref = parts[0], parts[1].strip()
        if ref.isdigit():
            out[slug] = {"id": ref}
        elif ref.startswith("https://www.gsmarena.com/") or ref.startswith("https://m.gsmarena.com/"):
            m = re.search(r"-(\d+)\.php", ref)
            out[slug] = {"id": m.group(1)} if m else {"url": ref}
        else:
            sys.exit(f"{OVERRIDES.name}:{n}: {ref!r} — не число и не ссылка gsmarena.com")
    return out


def request_params(p: dict, overrides: dict) -> dict:
    lookup = overrides.get(p["slug"]) or {"q": gsm_query(p)}
    return {**lookup, "raw": "0", "output": "json"}


def saved(slug: str) -> dict | None:
    f = OUT_DIR / f"{slug}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def needs_fetch(p: dict, overrides: dict, retry_errors: bool) -> bool:
    s = saved(p["slug"])
    if s is None:
        return True
    params = s["_request"]["params"]
    ov = overrides.get(p["slug"])
    if ov and any(params.get(k) != v for k, v in ov.items()):
        return True                                     # вписан другой id/ссылка — перескачать
    return retry_errors and s["_request"]["http_status"] != 200


# ───────────────────────────── сеть ─────────────────────────────

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):              # ключ не уходит по перенаправлениям
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def api_key() -> str:
    key = os.environ.get("OPENANY_API_KEY", "").strip()
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "OPENANY_API_KEY":
                key = v.strip().strip('"').strip("'")
    if not key:
        sys.exit("Нет ключа: впишите OPENANY_API_KEY=... в файл .env в корне проекта "
                 "(или задайте переменную окружения OPENANY_API_KEY).")
    return key


def http_get(url: str, key: str) -> tuple[int, dict, dict | None, str]:
    """(HTTP-статус, нужные заголовки, JSON-тело или None, текст тела)."""
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "Accept": "application/json",
                                               "User-Agent": UA})
    try:
        with _opener.open(req, timeout=TIMEOUT_S) as r:
            status, headers, raw = r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        status, headers, raw = e.code, dict(e.headers or {}), e.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    keep = {k: v for k, v in headers.items()
            if re.search(r"request|openany|credit|cost|retry-after|ratelimit", k, re.I)}
    return status, keep, body, text


def request_id(headers: dict, body) -> str:
    for k, v in headers.items():
        if "request" in k.lower() and "id" in k.lower():
            return v
    if isinstance(body, dict):
        for k in ("requestId", "request_id"):
            if body.get(k):
                return str(body[k])
        meta = body.get("_meta") or body.get("meta")
        if isinstance(meta, dict):
            return str(meta.get("requestId") or meta.get("request_id") or "")
    return ""


def cmd_check(args) -> None:
    key = api_key()
    status, _, body, text = http_get(ACCOUNT_URL, key)
    if status != 200 or not isinstance(body, dict):
        sys.exit(f"Ключ не принят (HTTP {status}): {text[:300]}")
    data = body.get("data", body)
    avail = data.get("availableMicroUsd")
    key_left = (data.get("apiKey") or {}).get("remainingMicroUsd")
    print("Ключ работает.")
    if avail is not None:
        print(f"Доступно на балансе: {int(avail)} micro-USD (= ${int(avail) / 1e6:.6f})")
    if key_left is not None:
        print(f"Лимит этого ключа: осталось {int(key_left)} micro-USD (= ${int(key_left) / 1e6:.6f})")
    phones = select(load_catalog(), args)
    need = sum(needs_fetch(p, load_overrides(), False) for p in phones)
    cost = need * PRICE_PER_CREDIT_USD * MAX_CREDITS_PER_CALL
    print(f"Для выгрузки осталось запросов: {need} → нужно не больше ${cost:.3f}")
    if avail is not None and int(avail) < cost * 1e6:
        print("Баланса не хватает на всю выгрузку — пополните его на openany.si (страница Credits).")


# ───────────────────────────── plan / fetch ─────────────────────────────

def cmd_plan(args) -> None:
    phones = select(load_catalog(), args)
    overrides = load_overrides()
    todo = [p for p in phones if needs_fetch(p, overrides, args.retry_errors)]
    print(f"Выбрано моделей: {len(phones)}; уже скачано: {len(phones) - len(todo)}; к скачиванию: {len(todo)}")
    print(f"Стоимость: до ${len(todo) * PRICE_PER_CREDIT_USD:.3f} "
          f"({len(todo)} × ${PRICE_PER_CREDIT_USD} за запрос, не больше 1 кредита на запрос)")
    for p in todo[: args.show]:
        q = request_params(p, overrides)
        what = f"id={q['id']}" if "id" in q else f"url={q['url']}" if "url" in q else f"q=\"{q['q']}\""
        print(f"  {p['slug']:<40} {what}")
    if len(todo) > args.show:
        print(f"  … и ещё {len(todo) - args.show} (покажет --show {len(todo)})")


def log_row(row: dict) -> None:
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["time", "slug", "query", "http_status", "request_id", "credits_used",
                                          "found_name", "note"])
        if new:
            w.writeheader()
        w.writerow(row)


def cmd_fetch(args) -> None:
    phones = select(load_catalog(), args)
    overrides = load_overrides()
    todo = [p for p in phones if needs_fetch(p, overrides, args.retry_errors)]
    if not todo:
        print("Всё уже скачано. Дальше: python tools/fetch_gsmarena.py parse")
        return
    max_usd = args.max_usd if args.max_usd is not None else len(todo) * PRICE_PER_CREDIT_USD
    print(f"К скачиванию: {len(todo)} моделей. Стоимость до ${len(todo) * PRICE_PER_CREDIT_USD:.3f}; "
          f"скрипт остановится, если потрачено ${max_usd:.3f}.")
    key = api_key()
    if not args.yes:
        if input("Запустить платную выгрузку? Введите yes: ").strip().lower() not in ("yes", "y", "да"):
            print("Отменено, запросов не было.")
            return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spent_credits, done, errors = 0, 0, 0
    for i, p in enumerate(todo, 1):
        if (spent_credits + MAX_CREDITS_PER_CALL) * PRICE_PER_CREDIT_USD > max_usd + 1e-9:
            print(f"Остановлено: достигнут лимит ${max_usd:.3f}.")
            break
        params = request_params(p, overrides)
        url = GATEWAY + API_PATH + "?" + urllib.parse.urlencode(params)
        for attempt in range(4):
            status, headers, body, text = http_get(url, key)
            if status != 429:
                break
            wait = float(headers.get("Retry-After") or headers.get("retry-after") or 5 * (attempt + 1))
            print(f"  слишком часто (429), жду {wait:.0f} с…")
            time.sleep(wait)
        rid = request_id(headers, body)
        if status in (401, 402, 403):
            print(f"Стоп: HTTP {status} — ключ не принят или не хватает баланса. {text[:300]}")
            print(f"request_id: {rid}" if rid else "")
            break
        credits = (body or {}).get("credits_used") if isinstance(body, dict) else None
        # неудачный поиск тоже может стоить кредит — если ответ не сказал сколько, считаем по максимуму
        spent_credits += credits if isinstance(credits, (int, float)) else MAX_CREDITS_PER_CALL
        found = (body or {}).get("name", "") if isinstance(body, dict) else ""
        record = {
            "_request": {"slug": p["slug"], "params": params, "http_status": status, "request_id": rid,
                         "credits_used": credits, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "api_id": API_ID, "headers": headers},
            "response": body if body is not None else text[:5000],
        }
        (OUT_DIR / f"{p['slug']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        note = "" if status == 200 else (text[:200].replace("\n", " "))
        log_row({"time": record["_request"]["fetched_at"], "slug": p["slug"],
                 "query": params.get("q") or params.get("id") or params.get("url"), "http_status": status,
                 "request_id": rid, "credits_used": credits, "found_name": found, "note": note})
        if status == 200:
            done += 1
        else:
            errors += 1
        mark = "ok " if status == 200 else f"{status}"
        print(f"[{i}/{len(todo)}] {mark} {p['slug']:<38} → {found or note[:60]}")
        time.sleep(PAUSE_S)
    print(f"\nГотово: ответов {done}, ошибок {errors}, кредитов ~{spent_credits} "
          f"(≈ ${spent_credits * PRICE_PER_CREDIT_USD:.3f}). Точные списания: openany calls list --api-id {API_ID}")
    print("Дальше: python tools/fetch_gsmarena.py parse")


# ───────────────────────────── разбор ответа ─────────────────────────────

def _sec(specs: dict, name: str) -> dict:
    for k, v in (specs or {}).items():
        if k.lower() == name.lower() and isinstance(v, dict):
            return v
    return {}


def _get(sec: dict, *names: str) -> str:
    for n in names:
        for k, v in sec.items():
            if k.lower() == n.lower():
                return str(v or "")
    return ""


def _yes(text: str) -> bool | None:
    t = text.strip().lower()
    if not t:
        return None
    return not (t.startswith("no") or t == "-")


def _watts(line: str) -> float | None:
    vals = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*W\b", line)]
    return max(vals) if vals else None


_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}


def _ym(text: str) -> str | None:
    m = re.search(r"(\d{4}),\s*([A-Za-z]+)", text or "")
    if m and m.group(2).lower() in _MONTHS:
        return f"{m.group(1)}-{_MONTHS[m.group(2).lower()]:02d}"
    m = re.search(r"(\d{4})", text or "")
    return m.group(1) if m else None


def parse_cameras(modules: str) -> list[dict]:
    cams = []
    for part in re.split(r"\n\s*\r?\n|\r?\n\r?\n", modules or ""):
        part = part.strip()
        if not part:
            continue
        mp = re.search(r"(\d+(?:\.\d+)?)\s*MP", part)
        ap = re.search(r"f/(\d+(?:\.\d+)?)", part)
        fl = re.search(r"(\d+)\s*mm\b", part)
        zoom = re.search(r"(\d+(?:\.\d+)?)x optical zoom", part)
        role = re.search(r"\((wide|ultrawide|telephoto|periscope telephoto|macro|depth|dedicated video camera)", part)
        sensor = re.search(r'(1/\d+(?:\.\d+)?|1\.0|1)"', part)
        cams.append({
            "mp": float(mp.group(1)) if mp else None,
            "aperture": float(ap.group(1)) if ap else None,
            "focal_mm": int(fl.group(1)) if fl else None,
            "role": role.group(1) if role else None,
            "optical_zoom_x": float(zoom.group(1)) if zoom else None,
            "sensor_size": sensor.group(1) if sensor else None,
            "ois": bool(re.search(r"\bOIS\b", part)),
            "text": part.replace("\r", "").replace("\n", " "),
        })
    return cams


def parse_phone(r: dict) -> dict:
    """Ответ GSMArena → поля в терминах каталога (data/catalog/phones/*.json)."""
    specs = r.get("specs") or {}
    disp, bat, body = _sec(specs, "Display"), _sec(specs, "Battery"), _sec(specs, "Body")
    comms, sound, mem = _sec(specs, "Comms"), _sec(specs, "Sound"), _sec(specs, "Memory")
    net, launch, plat = _sec(specs, "Network"), _sec(specs, "Launch"), _sec(specs, "Platform")
    tests = _sec(specs, "Our Tests") or _sec(specs, "Tests")
    main_cam, selfie = _sec(specs, "Main Camera"), _sec(specs, "Selfie camera")

    dtype = _get(disp, "Type")
    hz = [int(x) for x in re.findall(r"(\d+)\s*Hz", dtype)]
    nits = [int(x) for x in re.findall(r"(\d+)\s*nits", dtype)]
    charging = _get(bat, "Charging").replace("\r", "")
    lines = [ln.strip() for ln in charging.split("\n") if ln.strip()]
    wired = next((ln for ln in lines if "wireless" not in ln.lower() and "reverse" not in ln.lower()), "")
    wireless = next((ln for ln in lines if "wireless" in ln.lower() and "reverse" not in ln.lower()), "")
    body_text = " ".join(str(v) for v in body.values())
    ip = sorted(set(re.findall(r"\bIP\d{2}K?\b", body_text)))
    cam_key = next((k for k in main_cam if k.lower() not in ("features", "video")), "")
    selfie_key = next((k for k in selfie if k.lower() not in ("features", "video")), "")
    video = _get(main_cam, "Video")
    video_max = next((v for v in ("8K", "4K", "1080p", "720p") if v in video), None)
    perf = _get(tests, "Performance").replace("\r", "")
    antutu = re.search(r"AnTuTu:\s*(\d+)\s*\((v\d+)\)", perf)
    gb = re.search(r"GeekBench:\s*(\d+)\s*\((v[\d.]+)\)", perf, re.I)
    dims = r.get("dimensions_mm") or {}
    jack = _get(sound, "3.5mm jack")
    card = _get(mem, "Card slot")

    return {
        "gsm_id": r.get("id"), "gsm_name": r.get("name"), "gsm_url": r.get("url"), "image": r.get("image"),
        "announced": r.get("announced") or _get(launch, "Announced"),
        "release_date": _ym(re.sub(r"^.*Released\s*", "", _get(launch, "Status"))) if "Released" in _get(launch, "Status")
        else _ym(_get(launch, "Announced")),
        "gsm_status": _get(launch, "Status"),
        "os": _get(plat, "OS"),
        "chipset_text": r.get("chipset") or _get(plat, "Chipset"),
        "cpu": _get(plat, "CPU"), "gpu": _get(plat, "GPU"),
        "screen_in": r.get("display_inches"),
        "refresh_hz": max(hz) if hz else None,
        "display_type": dtype.split(",")[0].strip() or None,
        "peak_nits": max(nits) if nits else None,
        "display_res": "x".join(str((r.get("display_resolution") or {}).get(k, "")) for k in ("width", "height"))
        if r.get("display_resolution") else None,
        "display_ppi": r.get("display_ppi"),
        "battery_mah": r.get("battery_mah"),
        "charge_w": _watts(wired) if wired else None,
        "wireless_w": (_watts(wireless) or None) if wireless else (0 if lines else None),
        "weight_g": r.get("weight_g"),
        "thickness_mm": dims.get("thickness"),
        "ip_rating": "/".join(ip) or None,
        "has_5g": ("5G" in _get(net, "Technology")) if _get(net, "Technology") else None,
        "nfc": _yes(_get(comms, "NFC")),
        "esim": ("esim" in _get(body, "SIM").lower()) if _get(body, "SIM") else None,
        "ir_port": _yes(_get(comms, "Infrared port")) or False if comms else None,
        "jack35": _yes(jack),
        "sd_card": _yes(card),
        "ram_options_gb": r.get("ram_options_gb"), "storage_options_gb": r.get("storage_options_gb"),
        "main_camera_mp": r.get("main_camera_mp"), "selfie_camera_mp": r.get("selfie_camera_mp"),
        "main_camera_count": {"single": 1, "dual": 2, "triple": 3, "quad": 4, "five": 5}.get(cam_key.lower()),
        "main_cameras": parse_cameras(_get(main_cam, cam_key)) if cam_key else [],
        "selfie_cameras": parse_cameras(_get(selfie, selfie_key)) if selfie_key else [],
        "video_max": video_max,
        "antutu": int(antutu.group(1)) if antutu else None, "antutu_ver": antutu.group(2) if antutu else None,
        "geekbench": int(gb.group(1)) if gb else None, "geekbench_ver": gb.group(2) if gb else None,
        "battery_test": _get(tests, "Battery", "Battery life") or None,
        "measured_nits": int(m.group(1)) if (m := re.search(r"(\d+)\s*nits", _get(tests, "Display"))) else None,
        "loudspeaker_lufs": float(m.group(1)) if (m := re.search(r"(-?\d+(?:\.\d+)?)\s*LUFS",
                                                                  _get(tests, "Loudspeaker"))) else None,
        "threedmark": _get(tests, "Performance").split("3DMark:")[-1].strip() if "3DMark:" in perf else None,
        "price_text": r.get("price"),
    }


# ───────────────────────────── проверка, тот ли телефон ─────────────────────────────

def _tokens(name: str) -> list[str]:
    n = name.lower().replace("+", " plus ").replace("(", " ").replace(")", " ")
    n = re.sub(r"[^\w\s]", " ", n)
    return n.split()


def match_status(p: dict, found_name: str) -> tuple[str, str]:
    """('ok' | 'check' | 'mismatch', пояснение). ok — то же имя (с поправкой на 4G/5G)."""
    if not found_name:
        return "mismatch", "ничего не найдено"
    want, got = _tokens(gsm_query(p)), _tokens(found_name)
    if want == got:
        return "ok", ""
    ws, gs = set(want), set(got)
    extra, lost = gs - ws, ws - gs
    has5g = (p.get("specs") or {}).get("has_5g")
    if (extra | lost) <= {"5g"} and has5g:
        return "ok", "5G в названии у одного из двух"
    if (extra | lost) <= {"4g"} and has5g is False:
        return "ok", "4G в названии у одного из двух"
    if not lost and extra:
        return "check", f"у GSMArena лишнее: {' '.join(sorted(extra))}"
    return "mismatch", f"нашёл другую модель (нет: {' '.join(sorted(lost))}; лишнее: {' '.join(sorted(extra))})"


# ───────────────────────────── parse ─────────────────────────────

DIFF_FIELDS = ["screen_in", "refresh_hz", "battery_mah", "charge_w", "wireless_w", "weight_g", "thickness_mm",
               "ip_rating", "has_5g", "nfc", "esim", "ir_port", "jack35", "sd_card"]
TOLERANCE = {"screen_in": 0.05, "battery_mah": 30, "weight_g": 2, "thickness_mm": 0.15, "charge_w": 1,
             "wireless_w": 1}


def differs(field: str, ours, theirs) -> bool:
    if theirs is None or ours is None:
        return False
    if field in TOLERANCE and isinstance(ours, (int, float)) and isinstance(theirs, (int, float)):
        return abs(float(ours) - float(theirs)) > TOLERANCE[field]
    if field == "ip_rating":
        return str(ours).upper() not in str(theirs).upper().split("/") and str(ours).upper() != str(theirs).upper()
    return ours != theirs


def cmd_parse(args) -> None:
    phones = select(load_catalog(), args)
    specs_rows, review_rows, diff_rows = [], [], []
    missing = 0
    for p in phones:
        s = saved(p["slug"])
        if s is None:
            missing += 1
            continue
        req, resp = s["_request"], s["response"]
        query = req["params"].get("q") or req["params"].get("id") or req["params"].get("url")
        if req["http_status"] != 200 or not isinstance(resp, dict) or not resp.get("name"):
            review_rows.append({"slug": p["slug"], "our_name": p["full_name"], "query": query,
                                "status": f"http {req['http_status']}", "gsm_name": "", "gsm_url": "",
                                "note": str(resp)[:200], "request_id": req.get("request_id", "")})
            continue
        row = parse_phone(resp)
        status, note = match_status(p, row["gsm_name"]) if "q" in req["params"] else ("ok", "id/ссылка из gsmarena_ids.txt")
        spec = p.get("specs") or {}
        ours_ram = sorted({v["ram_gb"] for v in p.get("variants", []) if v.get("ram_gb")})
        ours_rom = sorted({v["rom_gb"] for v in p.get("variants", []) if v.get("rom_gb")})
        sanity = []
        if row["battery_mah"] and spec.get("battery_mah") and abs(row["battery_mah"] - spec["battery_mah"]) > 400:
            sanity.append(f"батарея {spec['battery_mah']}≠{row['battery_mah']}")
        if row["screen_in"] and spec.get("screen_in") and abs(row["screen_in"] - spec["screen_in"]) > 0.3:
            sanity.append(f"экран {spec['screen_in']}≠{row['screen_in']}")
        if status == "ok" and sanity:
            status, note = "check", "; ".join(sanity)
        if status != "ok":
            review_rows.append({"slug": p["slug"], "our_name": p["full_name"], "query": query, "status": status,
                                "gsm_name": row["gsm_name"], "gsm_url": row["gsm_url"], "note": note,
                                "request_id": req.get("request_id", "")})
        flat = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in row.items()}
        specs_rows.append({"slug": p["slug"], "our_name": p["full_name"], "match": status, **flat})
        if status == "ok":
            for f in DIFF_FIELDS:
                if differs(f, spec.get(f), row.get(f)):
                    diff_rows.append({"slug": p["slug"], "field": f, "catalog": spec.get(f), "gsmarena": row.get(f),
                                      "catalog_q": spec.get("_q"), "gsm_url": row["gsm_url"]})
            for f, ours, theirs in (("ram_gb", ours_ram, row["ram_options_gb"]),
                                    ("rom_gb", ours_rom, row["storage_options_gb"])):
                if theirs and ours and set(ours) - set(theirs):
                    diff_rows.append({"slug": p["slug"], "field": f, "catalog": ours, "gsmarena": theirs,
                                      "catalog_q": "variants", "gsm_url": row["gsm_url"]})
            if p.get("release_date") and row["release_date"] and len(row["release_date"]) == 7 \
                    and p["release_date"] != row["release_date"]:
                diff_rows.append({"slug": p["slug"], "field": "release_date", "catalog": p["release_date"],
                                  "gsmarena": row["release_date"], "catalog_q": "", "gsm_url": row["gsm_url"]})

    def write(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    write(SPECS_CSV, specs_rows)
    write(REVIEW_CSV, review_rows)
    write(DIFF_CSV, diff_rows)
    ok = sum(r["match"] == "ok" for r in specs_rows)
    print(f"Разобрано: {len(specs_rows)} (совпало точно: {ok}); на проверку: {len(review_rows)}; "
          f"не скачано: {missing}; расхождений с каталогом: {len(diff_rows)}")
    print(f"  {SPECS_CSV.relative_to(ROOT)}\n  {REVIEW_CSV.relative_to(ROOT)}\n  {DIFF_CSV.relative_to(ROOT)}")
    if review_rows:
        print(f"Модели из {REVIEW_CSV.name}: откройте ссылку gsm_url или найдите телефон на gsmarena.com, впишите "
              f"`slug<TAB>id` в {OVERRIDES.relative_to(ROOT)} и запустите fetch ещё раз.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "check", "fetch", "parse"])
    ap.add_argument("--all", action="store_true", help="весь каталог, а не только in_ml")
    ap.add_argument("--only", help="slug через запятую")
    ap.add_argument("--limit", type=int, help="только первые N моделей (для пробы)")
    ap.add_argument("--max-usd", type=float, help="fetch: остановиться, потратив столько долларов")
    ap.add_argument("--yes", action="store_true", help="fetch: не спрашивать подтверждение")
    ap.add_argument("--retry-errors", action="store_true", help="fetch: перескачать ответы с ошибкой HTTP")
    ap.add_argument("--show", type=int, default=15, help="plan: сколько строк показать")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    {"plan": cmd_plan, "check": cmd_check, "fetch": cmd_fetch, "parse": cmd_parse}[args.command](args)


if __name__ == "__main__":
    main()
