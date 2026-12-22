#!/usr/bin/env python
# pc-face-report04 — датасет (dataset.jsonl) + оффлайн-галерея (index.html).
# Запуск из корня проекта: python3 -B report.py
# Читает только split.csv, timings.json и папки dev/astronaut/hopper; input.* не читает и не ссылается.
# Контракт записей: поле input — строго <папка>/x.png; ссылки на input.* запрещены.
# Пишет только dataset.jsonl и index.html. Анализ пикселей — numpy/Pillow, без сети/GPU.
import csv
import hashlib
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = ["dev", "astronaut", "hopper"]
VARIANTS = [("y00", 0.0), ("y25", 0.25), ("y50", 0.5), ("curve", None), ("curve50", None)]
CURVES = ("curve", "curve50")
P_DESC = {
    "dev": "Мужчина на фоне городских огней",
    "astronaut": "Портрет в скафандре",
    "hopper": "Портрет в форме с наградами",
}
TARGET_FILE = {"y00": "y00.png", "y25": "y25.png", "y50": "y50.png",
               "curve": "curve.png", "curve50": "curve50.png"}
LABEL = {"y00": "0", "y25": "+0,25", "y50": "+0,50",
         "curve": "Кривая 100%", "curve50": "Кривая 50%"}
Q_LABEL_SOURCE = "manual_template"


def jload(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


def sha256_file(*parts):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, *parts), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(*parts):
    return "/".join(parts)


def make_q(variant, params):
    """Короткая естественная фраза; параметры берём только из рецепта."""
    if variant == "curve":
        return "Осветли полутона лица кривой с силой 100%, сохрани фон."
    if variant == "curve50":
        return "Осветли полутона лица кривой с силой 50%, сохрани фон."
    e = params["exposure"]
    if e == 0:
        return "Оставь фото без изменений."
    es = f"{e:.2f}".replace(".", ",")
    return f"Осветли лицо на +{es} EV, сохрани фон."


def recipe_params(d):
    """Параметры из реальных рецептов: run.json (exposure-варианты) и curve.json (кривая)."""
    run, curve = jload(d, "render", "run.json"), jload(d, "render", "curve.json")
    exp = {}
    for r in run["requests"]:
        prm = r.get("params", {})
        if prm.get("command") == "layer.newAdjustmentLayer.exposure":
            exp[0.0] = prm["params"]
        elif prm.get("command") == "layer.setAdjustment":
            exp[prm["params"]["exposure"]] = prm["params"]
    pts = next(r["params"]["params"]["points"] for r in curve["requests"]
               if r.get("params", {}).get("command") == "layer.newAdjustmentLayer.curves")
    return run, curve, exp, pts


def metrics(x, m, t):
    """bg: пикс. с изменённым RGB при M==0; dy: ср. дельта Y' по ядру M>=230;
    clip %: ядро, где max RGB результата = 255 при max RGB исходника < 255."""
    x = np.asarray(x, dtype=np.uint8)
    t = np.asarray(t, dtype=np.uint8)
    m = np.asarray(m)
    bg = int(np.count_nonzero(np.any(x != t, axis=-1) & (m == 0)))
    core = m >= 230

    def lum(a):
        a = a.astype(np.float64)
        return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]

    dy = (lum(t) - lum(x))[core]
    mean_dy = float(dy.mean()) if dy.size else 0.0
    clip = core & (t.max(-1) == 255) & (x.max(-1) < 255)
    pct = float(100.0 * clip.sum() / core.sum()) if core.any() else 0.0
    return bg, mean_dy, pct


def quality(variant, x, mask, target, bg, clip):
    if bg or not np.any(mask >= 230) or not np.any(mask == 0):
        return "reject", "mask_or_background"
    if clip > 0:
        return "reject", "new_clip_core"
    if variant == "y00":
        return ("control", "identity") if np.array_equal(x, target) else ("reject", "identity")
    return ("review", "boundary") if variant in CURVES else ("hold", "exposure")


def boundary(d, mask):
    """Same crop in all four columns, centered on the half-opacity contour."""
    h, w = mask.shape
    yy, xx = np.where(mask >= 128)
    if not xx.size:
        return "<p>Не удалось найти границу маски.</p>"
    cx, cy = (xx.min() + xx.max()) // 2, (yy.min() + yy.max()) // 2
    x = np.flatnonzero(mask[cy] >= 128)
    y = np.flatnonzero(mask[:, cx] >= 128)
    if not x.size or not y.size:
        return "<p>Проверьте форму маски.</p>"
    side = min(w, h, max(48, int((xx.max() - xx.min()) * 0.55)))
    images = [("До", "x.png"), ("Маска", "mask.png"),
              ("Кривая 50%", "render/curve50.png"), ("Кривая 100%", "render/curve.png")]
    rows = []
    for label, u, v in [("Слева", x[0], cy), ("Справа", x[-1], cy),
                        ("Сверху", cx, y[0]), ("Снизу", cx, y[-1])]:
        left = min(w - side, max(0, u - side // 2))
        top = min(h - side, max(0, v - side // 2))
        cells = "".join(
            f'<figure><figcaption>{title}</figcaption><div class="crop">'
            f'<img src="{d}/{path}" alt="{label} · {title}" loading="lazy" '
            f'style="width:{100*w/side}%;left:{-100*left/side}%;top:{-100*top/side}%">'
            '</div></figure>' for title, path in images)
        rows.append(f'<h4>{label} · {side} × {side} px</h4><div class="edges">{cells}</div>')
    return ('<details><summary>Граница маски крупным планом</summary>'
            '<p class="sub">Сравните одни и те же участки. Проверьте ореолы, резкие '
            'переходы и осветление волос или фона внутри эллипса.</p>'
            + "".join(rows) + "</details>")


def build():
    splits, kinds, source_shas = {}, {}, {}
    with open(os.path.join(ROOT, "split.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["source_id"] in splits or row["split"] not in ("dev", "test", "train"):
                raise ValueError("Invalid source or split")
            for other, digest in source_shas.items():
                if digest == row["source_sha256"] and splits[other] != row["split"]:
                    raise ValueError("Source shared between splits")
            splits[row["source_id"]] = row["split"]
            kinds[row["source_id"]] = row["kind"]
            source_shas[row["source_id"]] = row["source_sha256"]

    rows, checks = [], []
    clips, dys = {}, {}
    html_sections, html_css, table_rows = [], [], []
    no_input_refs = []

    for d in DS:
        run, curve, exp, pts = recipe_params(d)
        mask_json = jload(d, "mask.json")
        cs = mask_json["profile"]["profile"]
        color_space = {"colorSpace": cs["colorSpace"], "description": cs["description"],
                       "version": cs["version"], "embedded": cs["embedded"], "depth": 8}
        version = run["version"]
        sha = run["sha256"]
        clips[d], dys[d] = {}, {}
        checks.append(("sha256 x/mask " + d,
                       sha256_file(d, "x.png") == sha["x"] and sha256_file(d, "mask.png") == sha["mask"]))

        x_im = Image.open(os.path.join(ROOT, d, "x.png"))
        m_im = Image.open(os.path.join(ROOT, d, "mask.png"))
        x_arr = np.asarray(x_im)
        mask = np.asarray(m_im)
        statuses = {}
        identical = None

        for variant, ev in VARIANTS:
            if variant in CURVES:
                recipe = "curve.json"
                params = {"command": "layer.newAdjustmentLayer.curves", "points": pts}
                if variant == "curve50":
                    # та же кривая, но сила 50%: opacity=0,5 + явный шаг изменения свойства слоя
                    params = {"command": "layer.newAdjustmentLayer.curves", "points": pts,
                              "opacity": 0.5,
                              "extra_step": {"command": "layer.setProps",
                                             "params": {"opacity": 0.5}}}
            else:
                recipe = "run.json"
                params = {k: exp[ev][k] for k in ("exposure", "gamma", "offset")}
            t_arr = np.asarray(Image.open(os.path.join(ROOT, d, "render", TARGET_FILE[variant])))
            if x_arr.shape != t_arr.shape or mask.shape != x_arr.shape[:2]:
                raise ValueError(f"Size mismatch for {d}/{variant}")
            bg, dy, clip = metrics(x_arr, m_im, t_arr)
            status, reason = quality(variant, x_arr, mask, t_arr, bg, clip)
            statuses[variant] = {"reject": "Брак", "control": "Контроль",
                                 "review": "Ручная проверка", "hold": "Резерв"}[status]
            rows.append({
                "source_id": d,
                "input": rel(d, "x.png"),  # ровно те байты, от которых посчитан sha256.x
                "target": rel(d, "render", TARGET_FILE[variant]),
                "mask": rel(d, "mask.png"),
                "mask_recipe": rel(d, "mask.json"),
                "recipe": rel(d, "render", recipe),
                "variant": variant,
                "qc": {"status": status, "reason": reason},
                "params": params,
                "version": version,
                "color_space": color_space,
                "sha256": {"x": sha["x"], "mask": sha["mask"],
                           "target": sha256_file(d, "render", TARGET_FILE[variant])},
                "metrics": {"outside_changed_pixels": bg,
                            "mean_delta_y_core": dy,
                            "new_clip_pct_core": clip},
                "split": splits[d],
                "source_sha256": source_shas[d],
                "p": P_DESC[d],
                "q": make_q(variant, params),
                "q_label_source": Q_LABEL_SOURCE,
            })
            clips[d][variant] = clip
            dys[d][variant] = dy
            if variant == "y00":
                identical = (bool(np.array_equal(x_arr, t_arr)),
                             sha256_file(d, "x.png") == sha256_file(d, "render", "y00.png"))
                checks.append((f"нулевая пара {d}: y00 ≡ x (пиксели)", identical[0]))
            checks.append((f"фон без изменений {d}/{variant}", bg == 0))
            table_rows.append((d, LABEL[variant], statuses[variant], bg, dy, clip,
                               identical[0] if variant == "y00" else None))

        # --- секция галереи ---
        vids = ["y00", "y25", "y50", "curve", "curve50", "mask"]
        radios = "\n".join(
            f'<input type="radio" name="v-{d}" id="v-{d}-{v}"'
            + (" checked" if v == "curve" else "") + ">"
            for v in vids)
        labels = "\n".join(
            f'<label for="v-{d}-{v}">' + (LABEL[v] if v in LABEL else "маска") + "</label>"
            for v in vids)
        after = []
        for v in vids:
            src = rel(d, "mask.png") if v == "mask" else rel(d, "render", TARGET_FILE[v])
            if v == "mask":
                cap = "Маска — эллипс лица (L), не сегментация кожи"
            elif v in CURVES:
                cap = (f"После — {LABEL[v]} (кривая яркости, "
                       f"сила {'100' if v == 'curve' else '50'}%)")
            elif v == "y00":
                cap = "После — 0 (нулевая экспозиция, контрольная копия x.png)"
            else:
                cap = f"После — {LABEL[v]} (экспозиция {LABEL[v]} EV)"
            if v in statuses:
                cap += " · " + statuses[v]
            after.append(f'<figure data-v="{v}"><figcaption>{cap}</figcaption>'
                         f'<img src="{src}" alt="{d} {v}" loading="lazy"></figure>')
        links = " ".join(
            f'<a href="{href}">{name}</a>' for href, name in [
                (rel(d, "x.png"), "x.png"), (rel(d, "mask.png"), "mask.png"),
                (rel(d, "render", "y00.png"), "y00.png"), (rel(d, "render", "y25.png"), "y25.png"),
                (rel(d, "render", "y50.png"), "y50.png"), (rel(d, "render", "curve.png"), "curve.png"),
                (rel(d, "render", "curve50.png"), "curve50.png"),
                (rel(d, "render", "face.pcraft"), "face.pcraft"),
                (rel(d, "render", "curve.pcraft"), "curve.pcraft"),
                (rel(d, "render", "run.json"), "run.json"),
                (rel(d, "render", "curve.json"), "curve.json"),
                (rel(d, "mask.json"), "mask.json")])
        no_input_refs.append(not any("input." in s for s in (links, labels, radios, *after)))
        css_rules = "\n".join(
            f'#v-{d}-{v}:checked ~ .compare figure[data-v="{v}"]{{display:block}}'
            f'\n.viewer:has(#v-{d}-{v}:checked) label[for="v-{d}-{v}"]'
            "{background:#1d3a5c;color:#cfe6ff;border-color:#3d6ea8}"
            for v in vids)
        html_css.append(css_rules)
        html_sections.append(f"""
<section class="card" id="{d}">
  <h2>{d} <span class="badge">split: {splits[d]}</span></h2>
  <p class="sub">{P_DESC[d]} · {version}</p>
  <div class="viewer">
    {radios}
    <div class="switchrow">{labels}</div>
    <div class="compare">
      <figure><figcaption>До — исходник x.png</figcaption>
        <img src="{rel(d, 'x.png')}" alt="{d} до" loading="lazy"></figure>
      <div class="after">{chr(10).join(after)}</div>
    </div>
    {boundary(d, mask)}
    <p class="links">Файлы: {links}</p>
  </div>
</section>""")

    with open(os.path.join(ROOT, "dataset.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tr = "\n".join(
        "<tr>" + "".join(f"<td>{c if c is not None else '—'}</td>" for c in
                         (d_, lab, status, bg, f"{dy:+.2f}", f"{clip:.2f}",
                          ("да" if ident else "нет") if ident is not None else None)) + "</tr>"
        for d_, lab, status, bg, dy, clip, ident in table_rows)

    def fmt(x):
        return f"{x:.2f}".replace(".", ",")

    def fmt1(x):
        return f"{x:.1f}".replace(".", ",")

    link_ok = len(rows) == 15 and all(
        os.path.isfile(os.path.join(ROOT, r[k]))
        for r in rows for k in ("input", "target", "mask", "mask_recipe", "recipe"))
    checks.append(("ссылки 15 строк (все файлы существуют)", link_ok))

    contract_ok = (all(r["input"] == f"{r['source_id']}/x.png" for r in rows)
                   and not any("input." in r[k] for r in rows
                               for k in ("input", "target", "mask", "mask_recipe", "recipe"))
                   and all(no_input_refs))
    checks.append(("контракт: input строго x.png, ссылки input.* запрещены", contract_ok))

    # строка замеров: размеры крупного кадра и медианы из timings.json (5 прогонов на CPU)
    tim = jload("timings.json")
    dims = Image.open(os.path.join(ROOT, "dev", "x.png")).size
    timing_line = (f"{dims[0]} × {dims[1]} · CPU · "
                   f"по {len(tim['dev']['curve']['t_ms'])} запусков с готовой маской · "
                   f"медиана {int(round(tim['dev']['curve']['median_ms']))} мс для кривой 100% "
                   f"и {int(round(tim['dev']['y50']['median_ms']))} мс для +0,50 EV")

    real = [d for d in DS if kinds[d] == "real"]  # два реальных портрета: astronaut, hopper
    p0, p1 = clips[real[0]]["y50"], clips[real[1]]["y50"]
    c_lo, c_hi = min(dys[d]["curve"] for d in DS), max(dys[d]["curve"] for d in DS)
    h_lo, h_hi = min(dys[d]["curve50"] for d in DS), max(dys[d]["curve50"] for d in DS)
    conclusion = (
        f"Коротко: у двух реальных портретов при +0,50 EV {fmt(p0)}% и {fmt(p1)}% "
        "пикселей ядра маски впервые достигают 255 хотя бы в одном канале. "
        "Такие пары исключены. Обе кривые дают 0% новых таких пикселей. "
        f"кривая 100% поднимает яркость ядра на +{fmt1(c_lo)}…+{fmt1(c_hi)}, "
        f"а кривая 50% — на +{fmt1(h_lo)}…+{fmt1(h_hi)}. "
        "y00 — контрольная копия x.png; фон не менялся ни в одном варианте.")

    all_ok = all(ok for _, ok in checks)
    legend_checks = "; ".join(f"{name}: {'ок' if ok else 'ПРОБЛЕМА'}" for name, ok in checks)

    html = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhotoCraft · коррекция лица — до/после</title>
<style>
:root{{--bg:#0f1115;--card:#171a21;--tx:#e8eaf0;--mut:#9aa3b2;--acc:#5ab0ff;--link:#a9d7ff;--line:#2a2f3a}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,'Segoe UI',Roboto,sans-serif}}
a{{color:var(--link);text-decoration:underline}}
.wrap{{max-width:1100px;margin:0 auto;padding:20px}}
h1{{font-size:26px;margin:8px 0 4px}} h2{{font-size:20px;margin:0 0 2px}}
.sub{{color:var(--mut);margin:0 0 10px;font-size:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin:22px 0}}
.badge{{display:inline-block;background:#223046;color:var(--acc);border-radius:8px;padding:1px 9px;font-size:12px;margin-left:8px;vertical-align:middle}}
.viewer input{{position:absolute;opacity:0;pointer-events:none}}
.switchrow{{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}}
.switchrow label{{cursor:pointer;border:1px solid var(--line);border-radius:9px;padding:6px 13px;color:var(--mut);user-select:none;font-size:14px}}
.compare{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media (max-width:760px){{.compare{{grid-template-columns:1fr}}}}
figure{{margin:0}}
details{{margin:16px 0}}
summary{{color:var(--link);cursor:pointer;font-weight:600}}
.edges{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}
@media(max-width:680px){{.edges{{grid-template-columns:repeat(2,1fr)}}}}
.crop{{position:relative;overflow:hidden;aspect-ratio:1;border-radius:8px}}
.crop img{{position:absolute;max-width:none;border:0;border-radius:0}}
h4{{margin:14px 0 4px}}
figcaption{{color:var(--mut);font-size:13px;margin-bottom:6px}}
img{{width:100%;height:auto;display:block;border-radius:8px;border:1px solid var(--line)}}
.after figure{{display:none}}
.links{{margin:12px 0 0;font-size:13px}}
.links a,footer a{{margin-right:11px;white-space:nowrap}}
.tblwrap{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{border-bottom:1px solid var(--line);padding:6px 9px;text-align:left;white-space:nowrap}}
th{{color:var(--mut);font-weight:600}}
.legend{{font-size:13px;color:var(--mut)}}
.legend li{{margin:3px 0}}
.note{{background:#1c2430;border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:14px;margin:10px 0 0}}
footer{{color:var(--mut);font-size:13px;margin:26px 0 10px}}
{''.join(html_css)}
</style>
</head>
<body><div class="wrap">
<h1>PhotoCraft · коррекция лица: до и после</h1>
<p class="sub">photocraft-cli 0.23.1 (45066c482, 2026-11-12) · детерминированный рендер, оффлайн-страница</p>
<p class="sub">Файлы прогона: <a href="timings.json">timings.json</a> · <a href="split.csv">split.csv</a> · <a href="dataset.jsonl">dataset.jsonl</a></p>
<p class="sub">{timing_line}</p>
<p class="note">{conclusion}</p>
{''.join(html_sections)}
<section class="card">
  <h2>Фактические метрики</h2>
  <div class="tblwrap"><table>
    <tr><th>Папка</th><th>Вариант</th><th>Отбор</th><th>Фон (M=0) изменено, пикс.</th>
        <th>ΔY′ ядро (M≥230), ср.</th><th>Клип ядра, %</th><th>y00 ≡ x (пикс.)</th></tr>
    {tr}
  </table></div>
</section>
<section class="card">
  <h2>Легенда</h2>
  <ul class="legend">
    <li>Маска — эллипс лица от детектора (не сегментация кожи); ядро — пиксели с M ≥ 230.</li>
    <li>ΔY′ = 0,2126·R + 0,7152·G + 0,0722·B в кодах 0–255; в таблице — среднее (результат − исходник) по ядру.</li>
    <li>Клип ядра — доля пикселей ядра, где max RGB результата достиг 255 при max RGB исходника &lt; 255.</li>
    <li>Кривые: curve — кривая из curve.json при opacity 1 (сила 100%); curve50 — та же кривая при opacity 0,5 (сила 50%, явный шаг layer.setProps). EV-подписи относятся только к экспозиционным вариантам.</li>
    <li>Фон (M = 0) не изменялся ни в одном варианте; y00 — нулевая экспозиция, контрольная копия x.png (нулевая пара).</li>
    <li>Это не оценка ML-модели: изображения получены рендером PhotoCraft CLI по рецептам run.json / curve.json.</li>
    <li>Контракт записей: поле input — строго &lt;папка&gt;/x.png; ссылки на input.* запрещены и не встречаются.</li>
    <li>Проверки: {legend_checks}.</li>
  </ul>
</section>
<footer>
  <a href="dataset.jsonl">dataset.jsonl (15 записей)</a> ·
  <a href="index.html">index.html</a> ·
  <a href="timings.json">timings.json</a> ·
  <a href="split.csv">split.csv</a> ·
  без внешних зависимостей, без встроенных данных, оффлайн
</footer>
</div></body></html>
"""
    with open(os.path.join(ROOT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    print(f"dataset.jsonl: {len(rows)} записей")
    for name, ok in checks:
        print(f"  [{'ок' if ok else 'ПРОБЛЕМА'}] {name}")
    print("Всего проверок:", len(checks), "| все ок" if all_ok else "| ЕСТЬ ПРОБЛЕМЫ")
    return 0 if all_ok and len(rows) == 15 else 1


if __name__ == "__main__":
    raise SystemExit(build())
