"""Описание мобильных чипов из таблиц Wikipedia — для справочника чипов.

Запуск:  python tools/fetch_wikipedia_soc.py
Пишет:   data/sources/wikipedia_soc.json — {fetched, pages: {title: {url, revid}}, rows: [{page, cells, text}]}

Страницы — сводные статьи о линейках чипов (Snapdragon, Dimensity, Helio, Exynos, Tensor, Apple A, Kirin, Unisoc,
XRING). Каждая строка таблицы разворачивается с учётом объединённых ячеек (rowspan/colspan) и сохраняется целиком:
что из неё брать (раскладка ядер, видеоядро, частота, GFLOPS, техпроцесс), решает tools/build_chipsets.py.
Текст Wikipedia — CC BY-SA 4.0; в файле — ячейки таблиц со ссылкой на статью и номер правки.
Через API MediaWiki с паузами (правила Wikimedia для ботов: User-Agent и умеренная частота). Только стандартная библиотека.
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
OUT = ROOT / "data" / "sources" / "wikipedia_soc.json"
API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "PhonePickerCatalog/0.3 (student course project; catalog verification)"}
TRANSPOSED = {"Google Tensor", "UNISOC"}
PAGES = ["List of Qualcomm Snapdragon systems on chips", "MediaTek Dimensity", "MediaTek Helio", "Exynos",
         "Google Tensor", "Apple silicon", "HiSilicon", "Unisoc", "Xiaomi XRING O1", "Xring O1"]


def api(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 — сеть: повторить с паузой
            print("  повтор:", type(e).__name__, str(e)[:100], flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"Wikipedia API не ответил: {url[:120]}")


class Grid(HTMLParser):
    """Таблицы страницы как сетки строк: объединённые ячейки повторяются во всех строках и столбцах, которые занимают.
    Сноски ([1], [a]) и скрытые элементы (style display:none) не попадают в текст."""

    SKIP = ("sup", "style", "script")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []   # список таблиц; таблица — список строк; строка — список текстов
        self._t = []       # стек таблиц: {"rows": [[(text, rowspan, colspan)]], "cell": None}
        self._skip = 0     # глубина внутри <sup>/<style>/<script>
        self._hide = 0     # глубина <span> внутри скрытого <span style="display:none"> (ключи сортировки)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in self.SKIP:
            self._skip += 1
            return
        if tag == "span":
            if self._hide:
                self._hide += 1
            elif "display:none" in (a.get("style") or "").replace(" ", ""):
                self._hide = 1
        if tag == "table":
            self._t.append({"rows": [], "cell": None})
        elif not self._t:
            return
        elif tag == "tr":
            self._t[-1]["rows"].append([])
        elif tag in ("td", "th") and self._t[-1]["rows"] is not None:
            span = lambda k: int(re.sub(r"\D", "", a.get(k) or "1") or 1)  # noqa: E731
            self._t[-1]["cell"] = ["", min(span("rowspan"), 60), min(span("colspan"), 30)]
            if not self._t[-1]["rows"]:
                self._t[-1]["rows"].append([])
            self._t[-1]["rows"][-1].append(self._t[-1]["cell"])
        elif tag == "br" and self._t and self._t[-1]["cell"] is not None:
            self._t[-1]["cell"][0] += " "

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if tag == "span" and self._hide:
            self._hide -= 1
        if tag in ("td", "th") and self._t:
            self._t[-1]["cell"] = None
        elif tag == "table" and self._t:
            self.tables.append(expand(self._t.pop()["rows"]))

    def handle_data(self, data):
        if self._skip or self._hide or not self._t or self._t[-1]["cell"] is None:
            return
        self._t[-1]["cell"][0] += data


def expand(rows: list[list[list]]) -> list[list[str]]:
    grid, pending = [], {}  # pending[(r, c)] = текст ячейки, растянутой с верхних строк
    for r, row in enumerate(rows):
        out, c = [], 0
        cells = iter(row)
        while True:
            while (r, c) in pending:
                out.append(pending.pop((r, c)))
                c += 1
            cell = next(cells, None)
            if cell is None:
                break
            text = re.sub(r"\s+", " ", cell[0]).strip()
            for dc in range(cell[2]):
                out.append(text)
                for dr in range(1, cell[1]):
                    pending[(r + dr, c + dc)] = text
            c += cell[2]
        while (r, c) in pending:
            out.append(pending.pop((r, c)))
            c += 1
        grid.append(out)
    return grid


def main():
    pages, rows = {}, []
    for title in PAGES:
        d = api({"action": "parse", "page": title, "prop": "text|revid", "redirects": 1})
        if "parse" not in d:
            print(f"{title}: статьи нет ({d.get('error', {}).get('code')})", flush=True)
            continue
        p = d["parse"]
        if p["title"] in pages:  # перенаправление на уже загруженную статью (Helio → List of MediaTek…)
            continue
        g = Grid()
        g.feed(p["text"])
        url = "https://en.wikipedia.org/wiki/" + p["title"].replace(" ", "_")
        pages[p["title"]] = {"url": url, "revid": p["revid"]}
        n = 0
        for t in g.tables:
            if len(t) < 2:
                continue
            # в статьях Google Tensor и UNISOC чипы идут по столбцам: таблицу переворачиваем (столбец → строка)
            width = max(len(r) for r in t)
            grid = [r + [""] * (width - len(r)) for r in t]
            lines = list(grid) + ([list(col) for col in zip(*grid)] if p["title"] in TRANSPOSED else [])
            for cells in lines:
                text = " | ".join(c for c in cells if c)
                # строки описания чипа: есть частота ядер или видеоядро
                if re.search(r"GHz|Adreno|Mali|Immortalis|PowerVR|Xclipse|Maleoon|GPU", text):
                    rows.append({"page": p["title"], "cells": cells, "text": text})
                    n += 1
        print(f"{p['title']}: правка {p['revid']}, таблиц {len(g.tables)}, строк с чипами {n}", flush=True)
        time.sleep(3)
    OUT.write_text(json.dumps({"fetched": date.today().isoformat(), "pages": pages, "rows": rows},
                              ensure_ascii=False, indent=0), encoding="utf-8")
    print(OUT.relative_to(ROOT), len(rows), "строк")


if __name__ == "__main__":
    main()
