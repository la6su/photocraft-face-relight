#!/usr/bin/env python3
"""extract_mask.py — точное извлечение маски слоя Face из .pcraft (PhotoCraft 0.23.1).

CLI: extract_mask.py INPUT.pcraft OUT.png

Формат .pcraft: ZIP-архив с manifest.json (format_version 1),
document.size.{width,height}, document.layers[].Layer с name=="Face" и
маской: mask.surface.format {mode:"Grayscale", sample:"U8", alpha:false},
mask.default (hex, "00"), mask.enabled, mask.density, mask.feather,
mask.tiles [{tx,ty,hash}]. Каждый тайл — tiles/{hash}.zst, распаковывается
`zstd -qd` (stdin, без shell) в ровно 256x256 байт (1 байт = 1 пиксель U8),
размещается по координатам (tx*256, ty*256) с crop по границам документа.
Пиксели маски не изменяются — только точное извлечение.

Выход: 8-bit PNG в режиме L размера документа.
Только stdlib + Pillow.
"""

import json
import subprocess
import sys
import zipfile

TILE = 256
TILE_BYTES = TILE * TILE  # 65536 байт на тайл U8 256x256


class ExtractError(Exception):
    pass


def fail(msg):
    raise ExtractError(msg)


def parse_args(argv):
    if len(argv) != 3:
        fail("usage: extract_mask.py INPUT.pcraft OUT.png")
    return argv[1], argv[2]


def load_manifest(zf):
    try:
        manifest = json.loads(zf.read("manifest.json"))
    except KeyError:
        fail("manifest.json отсутствует в архиве")
    except json.JSONDecodeError as e:
        fail(f"manifest.json: некорректный JSON: {e}")
    if not isinstance(manifest, dict):
        fail("manifest.json: ожидался объект")
    if manifest.get("format_version") != 1:
        fail(f"format_version != 1 (получено {manifest.get('format_version')!r})")
    return manifest


def find_face_layer(manifest):
    doc = manifest.get("document")
    if not isinstance(doc, dict):
        fail("manifest: отсутствует document")
    size = doc.get("size")
    if not isinstance(size, dict) or "width" not in size or "height" not in size:
        fail("document.size: отсутствуют width/height")
    w, h = size["width"], size["height"]
    if not (isinstance(w, int) and isinstance(h, int)) or w <= 0 or h <= 0:
        fail(f"document.size: некорректные width/height: {w!r}x{h!r}")
    layers = doc.get("layers")
    if not isinstance(layers, list):
        fail("document.layers: ожидался массив")
    face = [l for l in layers if isinstance(l, dict) and l.get("name") == "Face"]
    if len(face) != 1:
        fail(f"ожидался единственный слой Face (найдено {len(face)})")
    return face[0], w, h


def validate_mask(layer):
    mask = layer.get("mask")
    if not isinstance(mask, dict):
        fail("слой Face: отсутствует mask")
    if mask.get("enabled") is not True:
        fail("маска Face: enabled != true")
    density = mask.get("density")
    feather = mask.get("feather")
    if not isinstance(density, (int, float)) or density != 1:
        fail(f"маска Face: density != 1 (получено {density!r})")
    if not isinstance(feather, (int, float)) or feather != 0:
        fail(f"маска Face: feather != 0 (получено {feather!r})")
    surface = mask.get("surface")
    if not isinstance(surface, dict):
        fail("маска Face: отсутствует surface")
    fmt = surface.get("format")
    if not isinstance(fmt, dict):
        fail("маска Face: отсутствует surface.format")
    if fmt.get("mode") != "Grayscale":
        fail(f"формат маски: mode != Grayscale (получено {fmt.get('mode')!r})")
    if fmt.get("sample") != "U8":
        fail(f"формат маски: sample != U8 (получено {fmt.get('sample')!r})")
    if fmt.get("alpha") is not False:
        fail(f"формат маски: alpha != false (получено {fmt.get('alpha')!r})")
    default = surface.get("default")
    if not isinstance(default, str):
        fail(f"маска Face: default не строка ({default!r})")
    try:
        default_bytes = bytes.fromhex(default)
    except ValueError:
        fail(f"маска Face: default не hex ({default!r})")
    if len(default_bytes) != 1:
        fail(f"маска Face: default должен быть 1 байт для Grayscale U8 "
             f"(получено {len(default_bytes)} байт: {default!r})")
    tiles = surface.get("tiles")
    if not isinstance(tiles, list):
        fail("маска Face: tiles не массив")
    return default_bytes[0], tiles


def decompress_tile(zf, hash_hex):
    name = f"tiles/{hash_hex}.zst"
    try:
        compressed = zf.read(name)
    except KeyError:
        fail(f"тайл отсутствует в архиве: {name}")
    except zipfile.BadZipFile as e:
        fail(f"битый ZIP при чтении {name}: {e}")
    try:
        proc = subprocess.run(
            ["zstd", "-qd"],
            input=compressed,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        fail("зест-утилита zstd не найдена в PATH")
    if proc.returncode != 0:
        fail(f"zstd -qd вернул код {proc.returncode} для {name}: "
             f"{proc.stderr.decode('utf-8', 'replace').strip()}")
    data = proc.stdout
    if len(data) != TILE_BYTES:
        fail(f"{name}: распакованные данные {len(data)} байт, "
             f"ожидалось ровно {TILE_BYTES}")
    return data


def build_mask(zf, w, h, default_value, tiles):
    buf = bytearray([default_value]) * (w * h)
    seen = set()
    for idx, tile in enumerate(tiles):
        if not isinstance(tile, dict):
            fail(f"tiles[{idx}]: ожидался объект")
        tx, ty, hash_hex = tile.get("tx"), tile.get("ty"), tile.get("hash")
        if not isinstance(tx, int) or isinstance(tx, bool) or tx < 0:
            fail(f"tiles[{idx}]: некорректный tx={tx!r}")
        if not isinstance(ty, int) or isinstance(ty, bool) or ty < 0:
            fail(f"tiles[{idx}]: некорректный ty={ty!r}")
        if not isinstance(hash_hex, str) or not hash_hex:
            fail(f"tiles[{idx}]: некорректный hash={hash_hex!r}")
        if tx * TILE >= w or ty * TILE >= h:
            fail(f"tiles[{idx}]: тайл ({tx},{ty}) полностью вне документа "
                 f"{w}x{h}")
        coord = (tx, ty)
        if coord in seen:
            fail(f"tiles[{idx}]: дубликат координат тайла {coord}")
        seen.add(coord)
        data = decompress_tile(zf, hash_hex)
        x0, y0 = tx * TILE, ty * TILE
        tw = min(TILE, w - x0)
        th = min(TILE, h - y0)
        for row in range(th):
            src = row * TILE
            dst = ((y0 + row) * w) + x0
            buf[dst:dst + tw] = data[src:src + tw]
    return buf


def main(argv):
    try:
        src, out_png = parse_args(argv)
        try:
            zf = zipfile.ZipFile(src)
        except (OSError, zipfile.BadZipFile) as e:
            fail(f"не удалось открыть {src} как ZIP: {e}")
        with zf:
            manifest = load_manifest(zf)
            layer, w, h = find_face_layer(manifest)
            default_value, tiles = validate_mask(layer)
            buf = build_mask(zf, w, h, default_value, tiles)

        from PIL import Image
        img = Image.frombytes("L", (w, h), bytes(buf))
        img.save(out_png, format="PNG")

        mn = min(buf)
        mx = max(buf)
        print(f"{w}x{h} min{mn} max{mx}")
        return 0
    except ExtractError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
