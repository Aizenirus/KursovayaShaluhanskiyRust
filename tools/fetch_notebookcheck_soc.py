"""Замеры процессоров и видеоядер смартфонов из сводных таблиц Notebookcheck — для справочника чипов.

Запуск:  python tools/fetch_notebookcheck_soc.py
Пишет:   data/sources/notebookcheck_soc.json — {fetched, sources, cpus: [...], gpus: [...]}

- «Smartphone Processors – Benchmark List»: модель, кодовое имя, частоты, ядра/потоки, техпроцесс, архитектура,
  видеоядро, Geekbench 6 одноядерный и многоядерный (среднее по замерам Notebookcheck; n — число замеров);
- «Smartphone graphics adapters – Benchmark List»: модель видеоядра, архитектура, частота, 3DMark Steel Nomad Light,
  3DMark Solar Bay, Geekbench 6 GPU OpenCL.
У каждой строки — ссылка на страницу чипа или видеоядра на Notebookcheck (источник для пометки verified).
robots.txt Notebookcheck эти страницы не запрещает; запросов всего два, между ними пауза.
Только стандартная библиотека.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sources" / "notebookcheck_soc.json"
UA = {"User-Agent": "PhonePickerCatalog/0.3 (student course project; catalog verification)"}
CPU_URL = "https://www.notebookcheck.net/Smartphone-Processors-Benchmark-List.149513.0.html"
GPU_URL = "https://www.notebookcheck.net/Smartphone-graphics-adapters-Benchmark-List.149363.0.html"


class FormFields(HTMLParser):
    """Поля самой большой POST-формы страницы — как их отправил бы браузер (отмеченные галочки, выбранные пункты)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.forms, self._form, self._select = [], None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form" and (a.get("method") or "").lower() == "post":
            self._form = []
        elif self._form is None:
            return
        elif tag == "input" and a.get("name"):
            kind = (a.get("type") or "text").lower()
            if kind in ("checkbox", "radio"):
                if "checked" in a:
                    self._form.append((a["name"], a.get("value") or "on"))
            elif kind not in ("submit", "button", "image", "reset"):
                self._form.append((a["name"], a.get("value") or ""))
        elif tag == "select":
            self._select = a.get("name")
        elif tag == "option" and self._select and "selected" in a:
            self._form.append((self._select, a.get("value") or ""))

    def handle_endtag(self, tag):
        if tag == "select":
            self._select = None
        elif tag == "form" and self._form is not None:
            self.forms.append(self._form)
            self._form = None


def page_form(url: str) -> list[tuple[str, str]]:
    p = FormFields()
    p.feed(request(url))
    return max(p.forms, key=len)


# столбцы, которые не нужны: у OpenGL в заголовке есть ячейка, а в строках данных её нет — сдвиг всех столбцов
DROP = {"opengl", "pixelshaders", "vertexshaders", "glbenchmark", "gfxbench30"}


def with_columns(form: list[tuple[str, str]], checks: list[str], games: list[str] | None = None):
    """Форма страницы + нужные столбцы: галочки checks включены; если games задан — выбранные бенчмарки только эти."""
    out = [(k, v) for k, v in form
           if k not in checks and k not in DROP and not (games is not None and k == "gameselect[]")]
    out += [(k, "1") for k in checks]
    out += [("gameselect[]", g) for g in games or []]
    return out


def request(url: str, data: bytes | None = None) -> str:
    req = urllib.request.Request(url, data=data, headers=UA)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001 — сеть: повторить с паузой
            print("  повтор:", type(e).__name__, str(e)[:100], flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"Notebookcheck не ответил: {url}")


def post(url: str, fields: list[tuple[str, str]]) -> str:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(fields).encode(), headers=UA)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001 — сеть: повторить с паузой
            print("  повтор:", type(e).__name__, str(e)[:100], flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"Notebookcheck не ответил: {url}")


class Tables(HTMLParser):
    """Все таблицы страницы: строки → ячейки (текст + первая ссылка в ячейке)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._stack = [], []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._stack.append([])
        elif not self._stack:
            return
        elif tag == "tr":
            self._stack[-1].append([])
        elif tag in ("td", "th") and self._stack[-1]:
            self._stack[-1][-1].append({"text": "", "href": None})
        elif tag == "a" and self._stack[-1] and self._stack[-1][-1]:
            cell = self._stack[-1][-1][-1]
            if cell["href"] is None:
                cell["href"] = dict(attrs).get("href")

    def handle_endtag(self, tag):
        if tag == "table" and self._stack:
            self.tables.append(self._stack.pop())

    def handle_data(self, data):
        if self._stack and self._stack[-1] and self._stack[-1][-1]:
            self._stack[-1][-1][-1]["text"] += data


def biggest_table(html: str) -> list[list[dict]]:
    p = Tables()
    p.feed(html)
    return max(p.tables, key=len)


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("‑", "-")).strip()


def score(s: str) -> tuple[float | None, int | None]:
    """«4098.5n2» → (4098.5, 2): Notebookcheck приписывает число замеров через «n»."""
    m = re.match(r"^\s*([\d.]+)\s*(?:n\s*(\d+))?", s.replace(",", ""))
    return (float(m.group(1)), int(m.group(2)) if m.group(2) else 1) if m else (None, None)


def rows(table: list[list[dict]]) -> list[dict]:
    head = [clean(c["text"]) for c in table[0]]
    lens = {len(tr) for tr in table[1:] if len(tr) > 3}
    if lens != {len(head)} and len(head) not in lens:
        raise RuntimeError(f"столбцы не совпадают с заголовком: заголовок {len(head)}, строки {sorted(lens)} — {head}")
    out = []
    for tr in table[1:]:
        if len(tr) != len(head):
            continue
        out.append({h: {"text": clean(c["text"]), "href": c["href"]} for h, c in zip(head, tr)})
    return out


def full_url(href: str | None) -> str | None:
    return None if not href else urllib.parse.urljoin("https://www.notebookcheck.net/", href)


def fetch_cpus() -> list[dict]:
    fields = with_columns(page_form(CPU_URL),
                          ["cpu_fullname", "codename", "mhz", "turbo_mhz", "cores", "threads", "technology",
                           "architecture", "gpu_name", "showBars"],
                          ["geekbench6_2_single", "geekbench6_2_multi"])
    time.sleep(3)
    out = []
    for r in rows(biggest_table(post(CPU_URL, fields))):
        name = r.get("Model", {}).get("text")
        if not name:
            continue
        sc, sc_n = score(r.get("Geekbench 6.7 Single-Core", {}).get("text", ""))
        mc, mc_n = score(r.get("Geekbench 6.7 Multi-Core", {}).get("text", ""))
        clocks = re.findall(r"\d+", r.get("MHz - Turbo", {}).get("text", ""))
        cores = re.findall(r"\d+", r.get("Cores / Threads", {}).get("text", ""))
        nm = re.findall(r"[\d.]+", r.get("Process (nm)", {}).get("text", ""))
        out.append({
            "name": name, "url": full_url(r["Model"]["href"]), "codename": r.get("Codename", {}).get("text") or None,
            "base_mhz": int(clocks[0]) if len(clocks) > 1 else None, "turbo_mhz": int(clocks[-1]) if clocks else None,
            "cores": int(cores[0]) if cores else None, "threads": int(cores[1]) if len(cores) > 1 else None,
            "process_nm": float(nm[0]) if nm else None, "architecture": r.get("Architecture", {}).get("text") or None,
            "gpu": r.get("Graphics Card", {}).get("text") or None,
            "gpu_url": full_url(r.get("Graphics Card", {}).get("href")),
            "gb6_sc": sc, "gb6_sc_n": sc_n, "gb6_mc": mc, "gb6_mc_n": mc_n,
        })
    return out


GPU_COLUMNS = ["gpu_fullname", "architecture", "corespeed", "boostspeed", "technology", "3dmark_steel_nomad_light",
               "3dmark_solar_bay", "geekbench_opencl", "gfxbench31", "showBars"]


def fetch_gpus() -> list[dict]:
    """Два списка — смартфонный (как на странице) и общий: новые видеоядра (Adreno 840…) Notebookcheck относит не к
    смартфонным. Строки объединяются по ссылке на страницу видеоядра.
    GFXBench Manhattan 3.1 — у старых и бюджетных видеоядер, где 3DMark Steel Nomad Light ещё не запускали."""
    form = with_columns(page_form(GPU_URL), GPU_COLUMNS)
    time.sleep(3)
    found = rows(biggest_table(post(GPU_URL, form)))
    time.sleep(5)
    found += rows(biggest_table(post(GPU_URL, [(k, v) for k, v in form if k != "deskornote"])))
    out, seen = [], set()
    for r in found:
        href = r.get("Model", {}).get("href")
        if href in seen:
            continue
        seen.add(href)
        name = r.get("Model", {}).get("text")
        if not name:
            continue
        snl, snl_n = score(r.get("3DMark Steel Nomad Light Score", {}).get("text", ""))
        sb, sb_n = score(r.get("3DMark Solar Bay Score", {}).get("text", ""))
        ocl, ocl_n = score(r.get("Geekbench 6.7 GPU OpenCL", {}).get("text", ""))
        man, man_n = score(r.get("GFXBench 3.1 Manhattan ES 3.1 Offscreen", {}).get("text", ""))
        speed = re.findall(r"\d+", r.get("Core speed", {}).get("text", ""))
        nm = re.findall(r"[\d.]+", r.get("Process (nm)", {}).get("text", ""))
        out.append({
            "name": name, "url": full_url(r["Model"]["href"]), "architecture": r.get("Architecture", {}).get("text") or None,
            "core_mhz": int(speed[-1]) if speed else None, "process_nm": float(nm[0]) if nm else None,
            "steel_nomad_light": snl, "steel_nomad_light_n": snl_n, "solar_bay": sb, "solar_bay_n": sb_n,
            "opencl": ocl, "opencl_n": ocl_n, "manhattan31": man, "manhattan31_n": man_n,
        })
    return out


MOBILE_SOC = re.compile(r"Snapdragon|Dimensity|Helio|Exynos|Tensor|Apple A\d|Kirin|Unisoc|UNISOC|Tiger|XRING", re.I)
MOBILE_GPU = re.compile(r"Adreno|Mali|Immortalis|PowerVR|Xclipse|Maleoon|IMG |Apple A\d|Apple M\d|GE8|BXM", re.I)


def main():
    # таблица Notebookcheck общая для всех устройств: оставляем ARM-процессоры («ARM», «ARM v9»…) и мобильные чипы по названию
    # и повторяющуюся внутри таблицы строку заголовка выбрасываем
    cpus = [c for c in fetch_cpus() if c["name"] != "Model" and ((c["architecture"] or "").startswith("ARM") or MOBILE_SOC.search(c["name"]))]
    print(f"ARM-процессоров: {len(cpus)}, с Geekbench 6: {sum(1 for c in cpus if c['gb6_sc'])}", flush=True)
    time.sleep(5)
    used = {c["gpu_url"] for c in cpus if c["gpu_url"]}
    gpus = [g for g in fetch_gpus() if g["name"] != "Model" and (g["url"] in used or MOBILE_GPU.search(g["name"]))]
    print(f"видеоядер: {len(gpus)}, со Steel Nomad Light: {sum(1 for g in gpus if g['steel_nomad_light'])}")
    OUT.write_text(json.dumps({"fetched": date.today().isoformat(), "sources": {"cpu": CPU_URL, "gpu": GPU_URL},
                               "cpus": cpus, "gpus": gpus}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
