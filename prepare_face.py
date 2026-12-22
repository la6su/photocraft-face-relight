#!/usr/bin/env python3
"""prepare_face.py — подготовка маски лица через PhotoCraft CLI (CPU).

CLI: prepare_face.py X.PNG MASK.PNG OUT.PCRAFT   (три относительных пути)

Порядок работы (только реальные вызовы CLI; собственных правок
изображений нет):
  1. photocraft-cli -V                                  — версия;
  2. photocraft-cli run --no-gpu X
       --cmd edit.profileInfo --cmd image.detectFaces   — JSONL из stdout:
       у каждого --cmd свой result (profile и faces). Требуются профиль
       RGB sRGB и ровно одно лицо с score >= 0.80 (rect=[x,y,w,h]);
  3. 64-вершинный эллипс по формуле
       (x + w*(.5 + .425*cos(t)), y + h*(.5 + .44*sin(t))),
       t = 2*pi*i/64, координаты округлены до 2 знаков;
       feather = round(max(1, w*.045), 2);
     photocraft-cli run --no-gpu X
       --cmd select.lasso --params '{...}'
       --cmd layer.newAdjustmentLayer.exposure --params '{...}'
       --out OUT.PCRAFT (временный .pcraft);
  4. извлечение фактической маски:
       [sys.executable, "-B", "extract_mask.py", OUT.PCRAFT, MASK.PNG].
После успеха рядом с mask.png пишется mask.json: все точные параметры
команд, результат face, профиль, версия photocraft-cli -V, аргументы
по шагам и длительность detection_seconds; время подготовки записывается
отдельно от рендера (render_seconds, extract_seconds, prepare_seconds).

Дубли не перезаписываются: если mask.png, mask.json или OUT.PCRAFT уже
существуют, запуск отклоняется до первых вызовов CLI.
Только stdlib.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

CLI = "photocraft-cli"
EXTRACT_SCRIPT = "extract_mask.py"
POINTS_N = 64          # число вершин эллипса
MIN_SCORE = 0.80       # минимальный score лица
TIMEOUT_DETECT = 600   # секунды на профиль+лица
TIMEOUT_RENDER = 900   # секунды на выделение+слой
TIMEOUT_EXTRACT = 300  # секунды на извлечение маски


def fail(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="prepare_face.py",
        description="Подготовка маски лица: профиль+лица (CPU), эллипс-"
                    "выделение 64 вершин, слой Face и извлечение фактической "
                    "маски из временного .pcraft.",
        epilog="Пример: python -B prepare_face.py dev/x.png dev/mask.png "
               "probes/dev.pcraft",
    )
    parser.add_argument("x", help="входной PNG (относительный путь)")
    parser.add_argument("mask", help="выходной PNG маски (относительный путь)")
    parser.add_argument("pcraft", help="временный .pcraft (относительный путь)")
    args = parser.parse_args(argv[1:])
    return args.x, args.mask, args.pcraft


def validate(x, mask, pcraft):
    """Контракт путей: три относительных пути, выходных файлов нет."""
    for name, p in (("x", x), ("mask", mask), ("pcraft", pcraft)):
        if os.path.isabs(p):
            fail(f"{name}: ожидается относительный путь, получен: {p}", 2)
    if not os.path.isfile(x):
        fail(f"x: файл не найден: {x}", 2)
    if not pcraft.lower().endswith(".pcraft"):
        fail(f"pcraft: третий аргумент должен быть .pcraft: {pcraft}", 2)
    for name, p in (("mask", mask), ("pcraft", pcraft)):
        parent = os.path.dirname(p) or "."
        if not os.path.isdir(parent):
            fail(f"{name}: директория не существует: {parent}", 2)
    mask_json = os.path.join(os.path.dirname(mask) or ".", "mask.json")
    # дубли не перезаписываем: отказ до первых вызовов CLI
    for name, p in (("mask", mask), ("mask.json", mask_json),
                    ("pcraft", pcraft)):
        if os.path.exists(p):
            fail(f"выходной файл уже существует "
                 f"(дубли не перезаписываются): {p}", 2)
    if not os.path.isfile(EXTRACT_SCRIPT):
        fail(f"{EXTRACT_SCRIPT} не найден (запускайте из каталога скрипта)", 2)
    return mask_json


def run(argv, timeout, step):
    """subprocess.run без shell; возвращает (stdout, stderr, rc, seconds)."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(argv, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout)
    except FileNotFoundError:
        fail(f"{step}: {argv[0]} не найден в PATH")
    except subprocess.TimeoutExpired:
        fail(f"{step}: тайм-аут {timeout}s")
    seconds = round(time.perf_counter() - t0, 6)
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    return out, err, proc.returncode, seconds


def parse_jsonl(stdout, step):
    """JSONL из stdout: каждая непустая строка — один JSON-объект."""
    objects = []
    for lineno, raw in enumerate(stdout.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            objects.append(json.loads(line))
        except json.JSONDecodeError as e:
            fail(f"{step}: строка {lineno} — не JSON: {e}: {line[:200]}")
    return objects


def unwrap(obj, step):
    """Снимает обёртку вида {"ok": true, "result": {...}}; ошибки — отказ."""
    if not isinstance(obj, dict):
        return obj
    if obj.get("ok") is not True and "ok" in obj:
        fail(f"{step}: команда вернула ok != true: "
             f"{json.dumps(obj, ensure_ascii=False)[:500]}")
    if isinstance(obj.get("result"), (dict, list)):
        return obj["result"]
    return obj


def split_results(objects, step):
    """Распределяет разобранное по result'ам: ровно один profile, один faces."""
    profiles = []
    faces = []
    for obj in objects:
        payload = unwrap(obj, step)
        if isinstance(payload, dict) and isinstance(payload.get("faces"), list):
            faces.append(payload)
        else:
            profiles.append(payload)
    if len(faces) != 1:
        fail(f"{step}: ожидался ровно один результат faces, "
             f"найдено {len(faces)}")
    if len(profiles) != 1:
        fail(f"{step}: ожидался ровно один результат profile, "
             f"найдено {len(profiles)}")
    return profiles[0], faces[0]


def iter_string_fields(obj, depth=0):
    """(ключ, значение) всех строковых полей, вложенность до 4 уровней."""
    if depth > 4:
        return
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, str):
                yield key, val
            else:
                yield from iter_string_fields(val, depth + 1)
    elif isinstance(obj, list):
        for val in obj:
            yield from iter_string_fields(val, depth + 1)


SPACE_KEYS = {"colorspace", "color_space", "colormode", "color_mode",
              "mode", "space"}


def check_profile_rgb_srgb(profile):
    """Требование: цветовой режим RGB и профиль sRGB."""
    is_rgb = any(val.strip().lower() == "rgb"
                 for key, val in iter_string_fields(profile)
                 if key.lower() in SPACE_KEYS)
    is_srgb = any("srgb" in val.lower()
                  for _, val in iter_string_fields(profile))
    if not (is_rgb and is_srgb):
        fail(f"профиль документа — не RGB sRGB (режим RGB: {is_rgb}, "
             f"профиль sRGB: {is_srgb}): "
             f"{json.dumps(profile, ensure_ascii=False)[:500]}")


def pick_face(faces):
    """Ровно одно лицо с score >= 0.80; rect=[x,y,w,h] числами."""
    qualified = []
    for idx, face in enumerate(faces):
        if not isinstance(face, dict):
            fail(f"faces[{idx}]: ожидался объект")
        score = face.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            fail(f"faces[{idx}]: score — число: {score!r}")
        rect = face.get("rect")
        if (not isinstance(rect, list) or len(rect) != 4
                or any(isinstance(c, bool) or not isinstance(c, (int, float))
                       for c in rect)):
            fail(f"faces[{idx}]: rect должен быть [x,y,w,h] числами: {rect!r}")
        if rect[2] <= 0 or rect[3] <= 0:
            fail(f"faces[{idx}]: w и h должны быть > 0: {rect!r}")
        if score >= MIN_SCORE:
            qualified.append(face)
    if len(qualified) != 1:
        fail(f"ожидалось ровно одно лицо с score >= {MIN_SCORE}, "
             f"найдено {len(qualified)} из {len(faces)}")
    return qualified[0]


def build_ellipse(rect):
    """64 вершины эллипса; координаты до 2 знаков; feather из ширины."""
    x, y, w, h = rect
    points = []
    for i in range(POINTS_N):
        t = 2.0 * math.pi * i / POINTS_N
        px = x + w * (0.5 + 0.425 * math.cos(t))
        py = y + h * (0.5 + 0.44 * math.sin(t))
        points.append([round(px, 2), round(py, 2)])
    feather = round(max(1, w * 0.045), 2)
    return points, feather


def dumps_compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def main(argv):
    t_start = time.perf_counter()
    x, mask, pcraft = parse_args(argv)
    mask_json = validate(x, mask, pcraft)

    # 1. версия PhotoCraft
    argv_version = [CLI, "-V"]
    out, err, rc, sec_version = run(argv_version, 60, "version")
    if rc != 0:
        fail(f"photocraft-cli -V вернул код {rc}: "
             f"{(err or out).strip()[:300]}")
    version = (out or err).strip()
    if not version:
        fail("photocraft-cli -V не выдал версию")

    # 2. профиль + лица (JSONL из stdout)
    argv_detect = [CLI, "run", "--no-gpu", x,
                   "--cmd", "edit.profileInfo",
                   "--cmd", "image.detectFaces"]
    out, err, rc, sec_detect = run(argv_detect, TIMEOUT_DETECT, "detect")
    if rc != 0:
        fail(f"detect вернул код {rc}: {(err or out).strip()[:500]}")
    objects = parse_jsonl(out, "detect")
    if not objects:
        fail("detect: stdout пуст, JSONL нет")
    profile, faces_payload = split_results(objects, "detect")
    check_profile_rgb_srgb(profile)
    faces = faces_payload["faces"]
    if not faces:
        fail("detect: лица не найдены")
    face = pick_face(faces)
    points, feather = build_ellipse(face["rect"])

    # 3. выделение + слой Face во временный .pcraft
    lasso_params = {"points": points, "mode": "replace",
                    "polygonal": True, "antiAlias": True,
                    "feather": feather}
    exposure_params = {"name": "Face", "exposure": 0.5, "gamma": 1,
                       "offset": 0}
    argv_render = [CLI, "run", "--no-gpu", x,
                   "--cmd", "select.lasso", "--params",
                   dumps_compact(lasso_params),
                   "--cmd", "layer.newAdjustmentLayer.exposure",
                   "--params", dumps_compact(exposure_params),
                   "--out", pcraft]
    out, err, rc, sec_render = run(argv_render, TIMEOUT_RENDER, "render")
    if rc != 0:
        fail(f"render вернул код {rc}: {(err or out).strip()[:500]}")

    # 4. извлечение фактической маски (без собственных правок)
    argv_extract = [sys.executable, "-B", EXTRACT_SCRIPT, pcraft, mask]
    out, err, rc, sec_extract = run(argv_extract, TIMEOUT_EXTRACT,
                                    "extract_mask")
    if rc != 0:
        fail(f"extract_mask вернул код {rc}: {(err or out).strip()[:500]}")

    prepare_seconds = round(time.perf_counter() - t_start, 6)

    report = {
        "version": version,
        "inputs": {"x": x, "mask": mask, "pcraft": pcraft},
        "profile": profile,
        "faces": faces_payload,
        "face": face,
        "rect": face["rect"],
        "steps": [
            {"step": 1, "name": "version", "argv": argv_version,
             "seconds": sec_version},
            {"step": 2, "name": "detect", "argv": argv_detect,
             "seconds": sec_detect},
            {"step": 3, "name": "render", "argv": argv_render,
             "params": {"select.lasso": lasso_params,
                        "layer.newAdjustmentLayer.exposure": exposure_params},
             "seconds": sec_render},
            {"step": 4, "name": "extract_mask", "argv": argv_extract,
             "seconds": sec_extract},
        ],
        "detection_seconds": sec_detect,
        "render_seconds": sec_render,
        "extract_seconds": sec_extract,
        "prepare_seconds": prepare_seconds,
    }
    # режим "x": дубль mask.json не перезаписывается
    try:
        with open(mask_json, "x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
            f.write("\n")
    except FileExistsError:
        fail(f"выходной файл уже существует "
             f"(дубли не перезаписываются): {mask_json}", 2)

    print(f"ok: профиль RGB sRGB, лицо score={face['score']}, "
          f"{POINTS_N} вершин, feather={feather}, "
          f"detection {sec_detect}s, render {sec_render}s, "
          f"итого {prepare_seconds}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))