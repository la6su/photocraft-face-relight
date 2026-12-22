#!/usr/bin/env python3
"""reproduce.py — CPU-повтор рендера PhotoCraft (0.23.1) для датасета.

CLI: python3 -B reproduce.py {astronaut|dev|hopper|all}
Рабочая папка — корень репозитория (три относительных пути, как у
prepare_face.py и replay.py).

Требования: Linux, Python 3.10+, Pillow, numpy, zstd, photocraft-cli в PATH.

Для каждого датасета d создаётся НОВАЯ отдельная папка rerun/<d>
(родительская rerun/ создаётся при необходимости; существующую папку
датасета скрипт не перезаписывает и не удаляет) и выполняются только
известные, заданные в этом коде шаги:
  1. sys.executable -B prepare_face.py d/x.png rerun/<d>/mask.png
                                    rerun/<d>/base.pcraft
  2. sys.executable -B replay.py d/x.png rerun/<d>/mask.png
                                rerun/<d>/render
  3. свежий photocraft-cli serve --no-gpu
       --automation-read-root "$PWD" --automation-write-root "$PWD"
     (stdio JSONL, PHOTOCRAFT_CONTROL_PORT исключён из окружения).
     Протокол запросов — ровно структура d/render/curve.json: из файла
     извлекаются ТОЛЬКО численные точки кривой; пути подставляются на
     d/x.png, rerun/<d>/mask.png и rerun/<d>/render/{curve.png,
     curve.pcraft}. ok каждого ответа проверяется.
  4. photocraft-cli run --no-gpu rerun/<d>/render/curve.pcraft
       --cmd layer.setProps --params '{"opacity":0.5}'
       --out rerun/<d>/render/curve50.png
  5. сверка декодированных пикселей (Pillow/numpy) шести пар:
       rerun/<d>/mask.png                с d/mask.png
       rerun/<d>/render/y00.png          с d/render/y00.png
       rerun/<d>/render/y25.png          с d/render/y25.png
       rerun/<d>/render/y50.png          с d/render/y50.png
       rerun/<d>/render/curve.png        с d/render/curve.png
       rerun/<d>/render/curve50.png      с d/render/curve50.png
     При любых отличиях — exit-код 1.

Произвольные команды из файлов не исполняются.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading

DATASETS = ("astronaut", "dev", "hopper")
TIMEOUT_PREPARE = 1800  # секунды: профиль+лица, эллипс, извлечение маски
TIMEOUT_REPLAY = 600    # секунды: replay.py (10 шагов serve)
TIMEOUT_CURVE50 = 300   # секунды: photocraft-cli run (один шаг)
COMPARE_PAIRS = (
    ("mask.png", "mask.png"),
    ("render/y00.png", "render/y00.png"),
    ("render/y25.png", "render/y25.png"),
    ("render/y50.png", "render/y50.png"),
    ("render/curve.png", "render/curve.png"),
    ("render/curve50.png", "render/curve50.png"),
)


def fail(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def check_environment():
    if platform.system() != "Linux":
        fail(f"поддерживается только Linux (получено: {platform.system()})")
    if sys.version_info < (3, 10):
        fail(f"нужен Python 3.10+ (получено: {sys.version.split()[0]})")
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as e:
        fail(f"нет зависимости: {e} (нужны Pillow и numpy)")
    for tool in ("photocraft-cli", "zstd"):
        if shutil.which(tool) is None:
            fail(f"{tool} не найден в PATH")


def check_layout():
    """Корень репозитория: скрипты и входные файлы на месте."""
    for name in ("prepare_face.py", "replay.py", "extract_mask.py"):
        if not os.path.isfile(name):
            fail(f"{name} не найден — запускайте из корня репозитория", 2)


def run_step(argv, timeout, step):
    """subprocess.run без shell; ненулевой код — отказ."""
    try:
        proc = subprocess.run(argv, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout)
    except FileNotFoundError:
        fail(f"{step}: {argv[0]} не найден")
    except subprocess.TimeoutExpired:
        fail(f"{step}: тайм-аут {timeout}s")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        fail(f"{step}: код {proc.returncode}" + (f": {err}" if err else ""))
    return proc


def extract_curve_points(d):
    """Только численные точки кривой из d/render/curve.json; команды не
    читаются — они заданы в build_curve_requests."""
    path = os.path.join(d, "render", "curve.json")
    try:
        with open(path, encoding="utf-8") as f:
            curve = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        fail(f"не удалось прочитать {path}: {e}")
    points = None
    for req in curve.get("requests", []):
        params = req.get("params", {})
        if params.get("command") == "layer.newAdjustmentLayer.curves":
            points = params.get("params", {}).get("points")
            break
    if not isinstance(points, list) or not points:
        fail(f"{path}: не найдены точки кривой (layer.newAdjustmentLayer.curves)")
    for i, pt in enumerate(points):
        if (not isinstance(pt, list) or len(pt) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       for v in pt)):
            fail(f"{path}: points[{i}] — пара чисел [x,y]: {pt!r}")
    return points


def build_curve_requests(d, points):
    """Ровно протокол d/render/curve.json; динамичны только пути."""
    return [
        {"id": 1, "method": "doc.open",
         "params": {"path": f"rerun/{d}/mask.png"}},
        {"id": 2, "method": "doc.open",
         "params": {"path": f"{d}/x.png"}},
        {"id": 3, "method": "engine.execute",
         "params": {"command": "select.loadSelection",
                    "params": {"document": 0, "channel": "composite"}}},
        {"id": 4, "method": "engine.execute",
         "params": {"command": "layer.newAdjustmentLayer.curves",
                    "params": {"points": points, "name": "Face",
                               "opacity": 1.0}}},
        {"id": 9, "method": "doc.save",
         "params": {"path": f"rerun/{d}/render/curve.png"}},
        {"id": 10, "method": "doc.save",
         "params": {"path": f"rerun/{d}/render/curve.pcraft"}},
    ]


def serve_curve(d, points):
    """Свежий serve --no-gpu, stdio JSONL; ok каждого ответа проверяется."""
    root = os.getcwd()
    env = dict(os.environ)
    env.pop("PHOTOCRAFT_CONTROL_PORT", None)
    cmd = ["photocraft-cli", "serve", "--no-gpu",
           "--automation-read-root", root, "--automation-write-root", root]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", env=env)
    except FileNotFoundError:
        fail("photocraft-cli не найден в PATH")
    stderr_chunks = []

    def drain():
        for line in proc.stderr:
            stderr_chunks.append(line)

    stderr_thread = threading.Thread(target=drain, daemon=True)
    stderr_thread.start()
    try:
        for req in build_curve_requests(d, points):
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            resp = None
            while True:
                raw = proc.stdout.readline()
                if raw == "":
                    fail(f"сервер закрыл stdout на запросе {req['id']} "
                         f"({req['method']})")
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") == req["id"]:
                    resp = msg
                    break
            if resp.get("ok") is not True:
                fail(f"запрос {req['id']} ({req['method']}) вернул ok != true: "
                     f"{json.dumps(resp, ensure_ascii=False)[:500]}")
        proc.stdin.close()
    finally:
        if proc.poll() is None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                exit_code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.terminate()
                exit_code = proc.wait()
        else:
            exit_code = proc.returncode
        stderr_thread.join(timeout=5)
    if exit_code != 0:
        err = "".join(stderr_chunks).strip()
        fail(f"сервер завершился с кодом {exit_code}"
             + (f": {err}" if err else ""))


def compare_pixels(d):
    """Декодированные пиксели всех шести пар должны совпасть."""
    import numpy as np
    from PIL import Image
    for new_rel, ref_rel in COMPARE_PAIRS:
        new_path = os.path.join("rerun", d, new_rel)
        ref_path = os.path.join(d, ref_rel)
        if not os.path.isfile(new_path):
            fail(f"пропал выходной файл: {new_path}")
        if not os.path.isfile(ref_path):
            fail(f"нет поставляемого примера: {ref_path}")
        with Image.open(new_path) as a, Image.open(ref_path) as b:
            if a.size != b.size:
                fail(f"{new_rel}: размер {a.size} != {b.size} "
                     f"(ожидалось у {ref_rel})")
            arr_a, arr_b = np.asarray(a), np.asarray(b)
        if not np.array_equal(arr_a, arr_b):
            fail(f"{new_rel}: пиксели отличаются от {ref_rel}")
        print(f"ok: {new_rel} == {ref_rel}", file=sys.stderr)


def run_dataset(d):
    x = os.path.join(d, "x.png")
    if not os.path.isfile(x):
        fail(f"нет входного файла: {x}", 2)
    extract_curve_points(d)  # d/render/curve.json должен быть читаем
    rerun_dir = os.path.join("rerun", d)
    if os.path.exists(rerun_dir):
        fail(f"папка уже существует (повтор без перезаписи): {rerun_dir}", 2)
    os.makedirs("rerun", exist_ok=True)
    os.makedirs(rerun_dir)
    os.makedirs(os.path.join(rerun_dir, "render"))

    mask = os.path.join("rerun", d, "mask.png")
    base = os.path.join("rerun", d, "base.pcraft")
    render_dir = os.path.join("rerun", d, "render")

    print(f"[{d}] шаг 1/5: подготовка маски (prepare_face.py)", file=sys.stderr)
    run_step([sys.executable, "-B", "prepare_face.py", x, mask, base],
             TIMEOUT_PREPARE, "prepare_face")

    print(f"[{d}] шаг 2/5: рендер y00/y25/y50 (replay.py)", file=sys.stderr)
    run_step([sys.executable, "-B", "replay.py", x, mask, render_dir],
             TIMEOUT_REPLAY, "replay")

    print(f"[{d}] шаг 3/5: кривая через photocraft-cli serve (JSONL)",
          file=sys.stderr)
    serve_curve(d, extract_curve_points(d))

    print(f"[{d}] шаг 4/5: curve50 (layer.setProps opacity 0.5)",
          file=sys.stderr)
    run_step(["photocraft-cli", "run", "--no-gpu",
              os.path.join(render_dir, "curve.pcraft"),
              "--cmd", "layer.setProps",
              "--params", '{"opacity":0.5}',
              "--out", os.path.join(render_dir, "curve50.png")],
             TIMEOUT_CURVE50, "curve50")

    print(f"[{d}] шаг 5/5: сверка пикселей с поставляемыми примерами",
          file=sys.stderr)
    compare_pixels(d)


def main(argv):
    parser = argparse.ArgumentParser(
        prog="reproduce.py",
        description="CPU-повтор рендера PhotoCraft Face Relight: маска, "
                    "варианты экспозиции и кривые с побайтовой сверкой "
                    "пикселей с поставляемыми примерами.",
        epilog="Пример: python3 -B reproduce.py astronaut "
               "(или dev, hopper, all — из корня репозитория)",
    )
    parser.add_argument("dataset", choices=("astronaut", "dev", "hopper", "all"),
                        help="датасет или все три")
    args = parser.parse_args(argv[1:])
    check_environment()
    check_layout()
    targets = DATASETS if args.dataset == "all" else (args.dataset,)
    for d in targets:
        run_dataset(d)
    print(f"ok: повтор выполнен и пиксели совпали: {', '.join(targets)}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
