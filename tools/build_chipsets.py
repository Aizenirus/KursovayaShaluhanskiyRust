"""Справочник чипов: описание из Wikipedia + замеры Notebookcheck → tools/catalog_data/chipsets_bench.json.

Запуск:  python tools/fetch_wikipedia_soc.py && python tools/fetch_notebookcheck_soc.py   # сырьё в data/sources/
         python tools/build_chipsets.py            # сопоставление с chipsets.txt → chipsets_bench.json + отчёт
         python tools/import_catalog_data.py       # вливает chipsets_bench.json в data/catalog/chipsets.json

Что берётся и откуда (у каждого поля — свой источник в `_fields`):
- Wikipedia (сводные статьи о линейках чипов): номер модели (SM8850-AC), техпроцесс с фабрикой (TSMC N3P), раскладка
  ядер («2× 4.61 GHz Prime cores + 6× 3.63 GHz Performance cores»), видеоядро, его частота и теоретическая мощность
  (GFLOPS FP32);
- Notebookcheck («Smartphone Processors / graphics adapters – Benchmark List»): число ядер, максимальная частота,
  Geekbench 6 одноядерный и многоядерный (среднее по замерам), видеоядро и его замеры — 3DMark Steel Nomad Light,
  GFXBench Manhattan 3.1 Offscreen, Geekbench 6 OpenCL.

Шкала графики `gpu_snl` — в единицах 3DMark Steel Nomad Light. У бюджетных и старых видеоядер этого теста нет — тогда
значение пересчитывается из Geekbench OpenCL или Manhattan 3.1 (сначала тот, где R² выше) по степенной зависимости, построенной на видеоядрах, у которых
есть оба замера; в `_fields` такое значение помечено «:derived-from-manhattan31» и т. п.

Фирменные разгонные версии (Dimensity 8400-Ultra, 7300-Energy, 8+ Gen 1 4G…) источники отдельно не описывают — берутся
данные базового чипа, в `_fields` с пометкой «:variant-of:<базовый>». Ни одно число не берётся «по памяти».
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from import_catalog_data import load_table, slugify  # noqa: E402

WIKI = ROOT / "data" / "sources" / "wikipedia_soc.json"
NBC = ROOT / "data" / "sources" / "notebookcheck_soc.json"
OUT = ROOT / "tools" / "catalog_data" / "chipsets_bench.json"
VENDOR_WORDS = r"\b(qualcomm|mediatek|samsung|google|apple|hisilicon|huawei|unisoc|xiaomi|bionic|mobile|platform)\b"
# номера моделей и приписки в названиях: «MT6789V/CD», «SM7750-AB», «5G», «4G», «6 core» («6s 4G Gen 2» — часть имени)
CODE = r"\b(?:mt\d{4}[\w/-]*|sm\d{4}[\w/-]*|sdm\d+[\w/-]*|s5e\d{4}[\w/-]*|s5p\d{4}[\w/-]*|gs\d{3}|hi\d{4}[\w/-]*|apl\w+|5g|4g(?!\s+gen)|\d+ core)(?=\s|$)"
# суффиксы фирменных вариантов, у которых в источниках нет своей строки: данные — базового чипа
VARIANT = re.compile(r"[\s-]+(ultra|energy|turbo|max|pro|4g|plus|extreme|monster|super|elite)$", re.I)


def norm(s: str) -> str:
    s = s.lower().replace("+", " plus ").replace("‑", "-")
    s = re.sub(r"\[.*?\]", " ", s)
    s = re.sub(VENDOR_WORDS, " ", s)
    s = re.sub(r"[^a-z0-9()/]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def aliases(name: str, prefix: str = "") -> set[str]:
    """Варианты написания: без скобок и номеров моделей, содержимое скобок, «2400/2400e» → два чипа."""
    # номера моделей вырезаются до нормализации: иначе «SM7750-AB» превращается в «sm7750 ab» и остаётся «ab»
    n = norm(re.sub(CODE, " ", name.lower()))
    out = set()
    inner = re.findall(r"\(([^)]*)\)", n)
    base = re.sub(r"\([^)]*\)", " ", n)
    for part in [base] + inner:
        part = re.sub(CODE, " ", part)
        part = re.sub(r"\s+", " ", part).strip(" /")
        if not part:
            continue
        # «exynos 2400/2400e» → «exynos 2400», «exynos 2400e»
        m = re.match(r"^(.*?\b)([a-z]*\d[\w]*)/(\w+)$", part)
        if m:
            out |= {m.group(1) + m.group(2), m.group(1) + m.group(3)}
        out.add(part)
    return {re.sub(r"\s+", " ", (prefix + " " + a).strip()) for a in out if a}


def load_catalog() -> list[dict]:
    out = []
    for r in load_table("chipsets.txt"):
        key, name, vendor, nm, ant, sc, mc, year = (r + ["-"] * 8)[:8]
        out.append({"key": key, "name": name, "vendor": vendor, "slug": slugify(name), "year": year})
    return out


def find(chip_name: str, index: dict[str, list]) -> tuple[object | None, str | None]:
    """Точное совпадение по варианту названия; иначе — базовый чип для фирменного варианта."""
    want = norm(chip_name)
    if want in index:
        return index[want][0], None
    base = VARIANT.sub("", chip_name)
    if base != chip_name and norm(base) in index:
        return index[norm(base)][0], base
    return None, None


def nbc_index(cpus: list[dict]) -> dict[str, list]:
    idx: dict[str, list] = {}
    # при нескольких строках на один вариант названия — с большим числом замеров Geekbench, полные (не «6-Core»)
    for c in sorted(cpus, key=lambda c: (("core" in c["name"].lower()), -(c["gb6_sc_n"] or 0))):
        for a in aliases(c["name"]):
            idx.setdefault(a, []).append(c)
    return idx


def wiki_index(rows: list[dict]) -> dict[str, list]:
    idx: dict[str, list] = {}
    for r in sorted(rows, key=lambda r: len(r["text"])):
        prefix = "tensor" if r["page"] == "Google Tensor" else ""
        for cell in r["cells"][:4]:  # название чипа — в первых столбцах таблицы
            if not cell or len(cell) > 120:
                continue
            al = aliases(cell, prefix)
            if prefix and any(a.startswith("tensor g1") for a in al):
                al.add("tensor")  # первый Tensor в каталоге называется просто «Google Tensor»
            for a in al:
                idx.setdefault(a, []).append(r)
    return idx


# ── разбор строки Wikipedia ──
GPU_RE = re.compile(r"(Adreno\s*\d{3}\w*|Immortalis-?\s?G?\d+\w*(?:\s*(?:MC|MP)\d+)?|Mali[- ]?G\d+[\w-]*(?:\s*(?:MC|MP)\d+)?|"
                    r"Xclipse\s*\d+|Maleoon\s*\d+\w*|PowerVR\s+[\w-]+(?:\s+[\w-]+)?|IMG\s+[\w-]+)")


def wiki_fields(r: dict) -> dict:
    t = r["text"]
    out = {}
    m = re.search(r"\b(SM\d{4}[\w-]*|SDM\d{3}\w*|MT\d{4}\w*|S5E\d{4}\w*|GS\d{3}|Hi\d{4}\w*|T\d{4})\b", t)
    if m:
        out["model_number"] = m.group(1)
    m = re.search(r"(\d+(?:\.\d+)?)\s*nm\b\s*(?:\(([^)]+)\))?", t)
    if m:
        out["process_nm"] = float(m.group(1))
        if m.group(2) and len(m.group(2)) < 30:
            out["process_node"] = m.group(2).strip()
    # раскладка ядер: ячейка с наибольшим числом частот «× … GHz»
    cells = [c for c in r["cells"] if "GHz" in c and ("×" in c or "Cortex" in c or "core" in c.lower()
                                                       or c.count("GHz") >= 2)]  # Kirin: «2.50 GHz (…) 2.15 GHz (…)»
    if cells:
        cpu = max(cells, key=lambda c: (c.count("GHz"), len(c)))
        cpu = re.sub(r"^(Octa|Nona|Hepta|Deca|Hexa|Quad)-core:\s*", "", cpu)
        out["cpu_config"] = re.sub(r"\s+", " ", cpu).strip()[:160]
    else:  # Apple: «2 | 4.26 GHz | 4 | 2.6 GHz» — число ядер и частота в соседних ячейках
        c = [x for x in r["cells"] if x]  # между ячейками бывают пустые
        for i in range(len(c) - 3):
            if re.fullmatch(r"\d", c[i]) and re.fullmatch(r"[\d.]+ GHz", c[i + 1]) and re.fullmatch(r"\d", c[i + 2]) \
                    and re.fullmatch(r"[\d.]+ GHz", c[i + 3]):
                out["cpu_config"] = f"{c[i]}× {c[i + 1]} (P) + {c[i + 2]}× {c[i + 3]} (E)"
                break
    g = GPU_RE.search(t)
    if g:
        out["gpu"] = re.sub(r"\s+", " ", g.group(1)).strip()
        # частота — в той же ячейке до скобки; «981 MHz or 1.15 GHz» → максимальная (паспортная) частота
        tail = t[g.end(): g.end() + 70].split("|")[0].split("(")[0]
        mhz = [float(v) * (1000 if u == "GHz" else 1) for v, u in re.findall(r"([\d.]+)\s*(MHz|GHz)", tail)]
        mhz = [v for v in mhz if 150 <= v <= 2500]
        if mhz:
            out["gpu_mhz"] = int(round(max(mhz)))
    # «(2762.5 or 3238.4 GFLOPS in FP32)» → максимум; TFLOPS → ×1000
    fl = re.search(r"((?:[\d][\d,.]*\s*(?:or|/)\s*)*[\d][\d,.]*)\s*(GFLOPS|GFLOPs|TFLOPS)", t)
    if fl:
        vals = [float(v.replace(",", "")) for v in re.findall(r"[\d][\d,.]*", fl.group(1))]
        v = max(vals) * (1000 if fl.group(2) == "TFLOPS" else 1)
        if 10 <= v <= 20000:
            out["gpu_gflops"] = round(v, 1)
    return out


# ── единая шкала графики ──
def fit_power(pairs: list[tuple[float, float]]) -> tuple[float, float, float]:
    """ln y = a + b ln x по парам (x, y); возвращает (a, b, R²)."""
    xs, ys = [math.log(x) for x, _ in pairs], [math.log(y) for _, y in pairs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    ss = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    st = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss / st


def gpu_scale(gpus: list[dict]) -> dict:
    fits = {}
    for key in ("manhattan31", "opencl"):
        pairs = [(g[key], g["steel_nomad_light"]) for g in gpus if g[key] and g["steel_nomad_light"]]
        if len(pairs) >= 8:
            fits[key] = fit_power(pairs) + (len(pairs),)
    return fits


def snl_of(g: dict, fits: dict) -> tuple[float | None, str | None]:
    if g["steel_nomad_light"]:
        return g["steel_nomad_light"], None
    for key in sorted(fits, key=lambda k: -fits[k][2]):  # сначала пересчёт с лучшим R²
        if g.get(key):
            a, b, _, _ = fits[key]
            return round(math.exp(a + b * math.log(g[key])), 1), key
    return None, None


def page(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url)


def main():
    chips = load_catalog()
    nbc = json.loads(NBC.read_text(encoding="utf-8"))
    wiki = json.loads(WIKI.read_text(encoding="utf-8"))
    n_idx, w_idx = nbc_index(nbc["cpus"]), wiki_index(wiki["rows"])
    gpus_by_url = {g["url"]: g for g in nbc["gpus"] if g["url"]}
    fits = gpu_scale(nbc["gpus"])
    for k, (a, b, r2, n) in fits.items():
        print(f"шкала графики: Steel Nomad Light ≈ e^{a:.2f} · {k}^{b:.2f}  (R² = {r2:.2f}, видеоядер с обоими замерами: {n})")

    out, report = {}, {"no_nbc": [], "no_wiki": [], "variant": [], "no_gb6": [], "no_gpu": []}
    for ch in chips:
        rec, fields, src = {}, {}, []
        w, w_base = find(ch["name"], w_idx)
        if w:
            wp = wiki["pages"][w["page"]]
            wsrc = f"wikipedia:{page(wp['url'])}?oldid={wp['revid']}"
            suffix = f":variant-of:{w_base}" if w_base else ""
            for k, v in wiki_fields(w).items():
                rec[k] = v
                fields[k] = wsrc + suffix
            src.append(wsrc)
        else:
            report["no_wiki"].append(ch["name"])
        n, n_base = find(ch["name"], n_idx)
        if n:
            nsrc = f"notebookcheck:{page(n['url'])}" if n["url"] else f"notebookcheck:{page(nbc['sources']['cpu'])}"
            suffix = f":variant-of:{n_base}" if n_base else ""
            if n_base or w_base:
                report["variant"].append(f"{ch['name']} → {n_base or w_base}")
            for k, v in (("cpu_cores", n["cores"]), ("cpu_max_mhz", n["turbo_mhz"])):
                if v:
                    rec[k] = v
                    fields[k] = nsrc + suffix
            if n["gb6_sc"] and n["gb6_mc"]:
                rec["geekbench_sc"], rec["geekbench_mc"] = int(round(n["gb6_sc"])), int(round(n["gb6_mc"]))
                fields["geekbench_sc"] = fields["geekbench_mc"] = (
                    f"{nsrc}{suffix}:geekbench-6:n={min(n['gb6_sc_n'] or 1, n['gb6_mc_n'] or 1)}")
            else:
                report["no_gb6"].append(ch["name"])
            if n["gpu"]:
                rec.setdefault("gpu", n["gpu"])
                fields.setdefault("gpu", nsrc + suffix)
            g = gpus_by_url.get(n["gpu_url"]) if n["gpu_url"] else None
            if g:
                gsrc = f"notebookcheck:{page(g['url'])}"
                snl, via = snl_of(g, fits)
                if snl:
                    rec["gpu_snl"] = int(round(snl))
                    fields["gpu_snl"] = gsrc + suffix + (f":derived-from-{via}" if via else ":3dmark-steel-nomad-light")
                if g.get("core_mhz") and "gpu_mhz" not in rec:
                    rec["gpu_mhz"] = g["core_mhz"]
                    fields["gpu_mhz"] = gsrc + suffix
                src.append(gsrc)
            if "gpu_snl" not in rec:
                report["no_gpu"].append(ch["name"])
            src.append(nsrc)
        else:
            report["no_nbc"].append(ch["name"])
        if rec:
            out[ch["key"]] = {**rec, "_fields": fields, "_src": sorted(set(src))}
    OUT.write_text(json.dumps({"_about": "сгенерировано tools/build_chipsets.py; правки — через источники и MANUAL",
                               "gpu_scale": {k: {"a": round(v[0], 4), "b": round(v[1], 4), "r2": round(v[2], 3),
                                                 "pairs": v[3]} for k, v in fits.items()},
                               "chips": out}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    total = len(chips)
    print(f"чипов {total}: с данными {len(out)}; Wikipedia {total - len(report['no_wiki'])}, "
          f"Notebookcheck {total - len(report['no_nbc'])}, Geekbench 6 {total - len(report['no_nbc']) - len(report['no_gb6'])}, "
          f"шкала графики {sum(1 for r in out.values() if 'gpu_snl' in r)}")
    for k, title in (("variant", "варианты → базовый чип"), ("no_wiki", "нет в Wikipedia"), ("no_nbc", "нет у Notebookcheck"),
                     ("no_gb6", "у Notebookcheck нет Geekbench 6"), ("no_gpu", "нет замера графики")):
        if report[k]:
            print(f"{title} ({len(report[k])}): " + "; ".join(report[k]))
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
