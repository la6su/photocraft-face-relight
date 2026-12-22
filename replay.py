#!/usr/bin/env python3
"""replay.py — повторение обработки с внешней маской на CPU (PhotoCraft 0.23.1).

CLI: replay.py X.PNG MASK.PNG OUT_DIR   (три относительных пути)

Порядок запросов (JSONL по stdin/stdout, photocraft-cli serve --no-gpu):
  1. doc.open   путь = маска          (документ 0)
  2. doc.open   путь = x              (документ 1)
  3. engine.execute select.loadSelection {document:0, channel:"composite"}
  4. engine.execute layer.newAdjustmentLayer.exposure
     {exposure:0, offset:0, gamma:1, name:"Face", opacity:1}
  5. doc.save   OUT/y00.png
  6. engine.execute layer.setAdjustment {exposure:0.25, offset:0, gamma:1}
  7. doc.save   OUT/y25.png
  8. engine.execute layer.setAdjustment {exposure:0.5, offset:0, gamma:1}
  9. doc.save   OUT/y50.png
 10. doc.save   OUT/face.pcraft

Пиксели не изменяются — только реальные вызовы CLI. Дубли (существующие
выходные файлы) не перезаписываются: при любом совпадении запуск отклоняется.
Только stdlib.
"""

import hashlib
import json
import os
import resource
import subprocess
import sys
import threading
import time

OUT_NAMES = ("y00.png", "y25.png", "y50.png", "face.pcraft")


def fail(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv):
    if len(argv) != 4:
        fail("usage: replay.py X.PNG MASK.PNG OUT_DIR (три относительных пути)", 2)
    x_path, mask_path, out_dir = argv[1], argv[2], argv[3]
    for name, p in (("x", x_path), ("mask", mask_path)):
        if not os.path.isfile(p):
            fail(f"{name}: файл не найден: {p}", 2)
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        fail(f"OUT_DIR существует и не является директорией: {out_dir}", 2)
    # дубли не перезаписываем: любые существующие выходные файлы — отказ
    for name in OUT_NAMES + ("run.json",):
        dst = os.path.join(out_dir, name)
        if os.path.exists(dst):
            fail(f"выходной файл уже существует (дубли не перезаписываются): {dst}", 2)
    return x_path, mask_path, out_dir


def get_version():
    """Версия PhotoCraft снимается ДО старта сервера."""
    try:
        proc = subprocess.run(
            ["photocraft-cli", "--version"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        fail("photocraft-cli не найден в PATH")
    if proc.returncode != 0:
        fail(f"photocraft-cli --version вернул код {proc.returncode}: "
             f"{proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout.decode("utf-8", "replace").strip()


def build_requests(x_path, mask_path, out_dir):
    out = lambda name: os.path.join(out_dir, name)
    return [
        {"id": 1, "method": "doc.open",
         "params": {"path": mask_path}},
        {"id": 2, "method": "doc.open",
         "params": {"path": x_path}},
        {"id": 3, "method": "engine.execute",
         "params": {"command": "select.loadSelection",
                    "params": {"document": 0, "channel": "composite"}}},
        {"id": 4, "method": "engine.execute",
         "params": {"command": "layer.newAdjustmentLayer.exposure",
                    "params": {"exposure": 0, "offset": 0, "gamma": 1,
                               "name": "Face", "opacity": 1}}},
        {"id": 5, "method": "doc.save",
         "params": {"path": out("y00.png")}},
        {"id": 6, "method": "engine.execute",
         "params": {"command": "layer.setAdjustment",
                    "params": {"exposure": 0.25, "offset": 0, "gamma": 1}}},
        {"id": 7, "method": "doc.save",
         "params": {"path": out("y25.png")}},
        {"id": 8, "method": "engine.execute",
         "params": {"command": "layer.setAdjustment",
                    "params": {"exposure": 0.5, "offset": 0, "gamma": 1}}},
        {"id": 9, "method": "doc.save",
         "params": {"path": out("y50.png")}},
        {"id": 10, "method": "doc.save",
         "params": {"path": out("face.pcraft")}},
    ]


def main(argv):
    t0 = time.perf_counter()
    x_path, mask_path, out_dir = parse_args(argv)
    os.makedirs(out_dir, exist_ok=True)

    version = get_version()
    hash_x = sha256_file(x_path)
    hash_mask = sha256_file(mask_path)

    root = os.getcwd()
    cmd = ["env", "-u", "PHOTOCRAFT_CONTROL_PORT",
           "photocraft-cli", "serve",
           "--no-gpu",
           "--automation-read-root", root,
           "--automation-write-root", root]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8",
    )
    stderr_chunks = []

    def drain():
        for line in proc.stderr:
            stderr_chunks.append(line)
    stderr_thread = threading.Thread(target=drain, daemon=True)
    stderr_thread.start()

    requests = build_requests(x_path, mask_path, out_dir)
    records = []
    exit_code = None
    try:
        for req in requests:
            line = json.dumps(req, ensure_ascii=False) + "\n"
            t_start = time.perf_counter() - t0
            proc.stdin.write(line)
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
                    continue  # не JSON-строка — пропускаем
                if msg.get("id") == req["id"]:
                    resp = msg
                    break
            t_done = time.perf_counter() - t0
            if resp.get("ok") is not True:
                fail(f"запрос {req['id']} ({req['method']}) вернул ok != true: "
                     f"{json.dumps(resp, ensure_ascii=False)}")
            records.append({
                "id": req["id"],
                "method": req["method"],
                "params": req["params"],
                "t_start_s": round(t_start, 6),
                "elapsed_s": round(t_done - t_start, 6),
            })
            print(f"step {req['id']:>2} {req['method']:<16} "
                  f"elapsed {t_done - t_start:8.3f}s", file=sys.stderr)
        # закрыть stdin и дождаться завершения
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

    elapsed = time.perf_counter() - t0
    peak_rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

    run = {
        "version": version,
        "sha256": {"x": hash_x, "mask": hash_mask},
        "requests": records,
        "elapsed_s": round(elapsed, 6),
        "peak_rss_kib": peak_rss_kib,
        "server_exit_code": exit_code,
    }
    run_path = os.path.join(out_dir, "run.json")
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=1)
        f.write("\n")

    if exit_code != 0:
        err = "".join(stderr_chunks).strip()
        fail(f"сервер завершился с кодом {exit_code}"
             + (f": {err}" if err else ""))
    print(f"ok: {len(records)} шагов, elapsed {elapsed:.3f}s, "
          f"peak RSS {peak_rss_kib} KiB, exit {exit_code}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))