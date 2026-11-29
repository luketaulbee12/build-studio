"""
Build Studio: look at builds before you build them, then send them to the game.

The workflow it serves: a build is written as code (scripts/builds/*.py, by Claude) and saved as a schematic ->
here you check it in 3D (layer by layer, with or without its terrain) and see what materials it takes -> "Send to
game" copies it into the mod's import folder -> in game, /ghost import <file> and the auto-builder builds it.

Run:   python studio.py            then open http://localhost:8765
Active schematics: the files you add (copied to studio/data/uploads/, removed again with the x).
       Formats: Sponge .schem (v2/v3), Litematica .litematic, vanilla structure .nbt, mod blueprint .nbt.
Block models/textures are extracted once from your own Minecraft client jar (not stored in the repo).
Standard library only.
"""
import base64
import gzip
import json
import os
import shutil
import struct
import sys
import urllib.parse
import zipfile
from array import array
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB = HERE / "web"
DATA = HERE / "data"
ASSETS = DATA / "mc"  # extracted vanilla assets (gitignored)
UPLOADS = DATA / "uploads"
OUT = ROOT / "out"
CONFIG = HERE / "config.json"
FORMATS = (".schem", ".litematic", ".nbt", ".schematic")


def _default_game_dir():
    """The vanilla launcher's game folder on this OS."""
    if sys.platform == "win32":
        return os.path.expandvars(r"%APPDATA%\.minecraft")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/minecraft")
    return os.path.expanduser("~/.minecraft")


DEFAULT_CONFIG = {
    "port": 8765,
    "clientJar": os.path.join(_default_game_dir(), "versions", "1.21.1", "1.21.1.jar"),
    "gameDirs": [_default_game_dir()],  # add your CurseForge/Prism instance folders here
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text()))
    else:
        CONFIG.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
    return cfg


# ---------------------------------------------------------------------------------------- assets

ASSET_PREFIXES = (
    "assets/minecraft/blockstates/",
    "assets/minecraft/models/block/",
    "assets/minecraft/textures/block/",
    "assets/minecraft/textures/colormap/",
)


def ensure_assets(jar_path):
    marker = ASSETS / ".done"
    if marker.exists():
        return
    print(f"Extracting block models and textures from {jar_path} (one time)...")
    with zipfile.ZipFile(jar_path) as z:
        for name in z.namelist():
            if name.startswith(ASSET_PREFIXES) and not name.endswith("/"):
                rel = name[len("assets/minecraft/"):]
                out = ASSETS / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))
    marker.write_text("ok")
    print("Done.")


# ---------------------------------------------------------------------------------------- NBT

def read_nbt(raw):
    data = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    pos = 0

    def u(fmt):
        nonlocal pos
        v = struct.unpack_from(">" + fmt, data, pos)
        pos += struct.calcsize(">" + fmt)
        return v[0]

    def s():
        nonlocal pos
        n = u("H")
        v = data[pos:pos + n].decode("utf8", "replace")
        pos += n
        return v

    def payload(t):
        nonlocal pos
        if t == 1: return u("b")
        if t == 2: return u("h")
        if t == 3: return u("i")
        if t == 4: return u("q")
        if t == 5: return u("f")
        if t == 6: return u("d")
        if t == 7:
            n = u("i"); v = data[pos:pos + n]; pos += n; return v
        if t == 8: return s()
        if t == 9:
            et = u("b"); n = u("i"); return [payload(et) for _ in range(n)]
        if t == 10:
            d = {}
            while True:
                tt = u("b")
                if tt == 0:
                    return d
                k = s()
                d[k] = payload(tt)
        if t == 11:
            n = u("i"); v = list(struct.unpack_from(">%di" % n, data, pos)); pos += 4 * n; return v
        if t == 12:
            n = u("i"); v = list(struct.unpack_from(">%dq" % n, data, pos)); pos += 8 * n; return v
        raise ValueError(f"bad NBT tag {t}")

    t = u("b")
    s()
    return payload(t)


def state_string(compound):
    """NbtUtils block state {Name, Properties} -> 'minecraft:oak_stairs[facing=north,half=bottom]'."""
    name = compound.get("Name", "minecraft:air")
    props = compound.get("Properties")
    if props:
        return name + "[" + ",".join(f"{k}={v}" for k, v in sorted(props.items())) + "]"
    return name


# ---------------------------------------------------------------------------------------- schematics
# Every reader returns (palette, xs, ys, zs, ids, origin): air left out, coordinates shifted to start at 0, and
# origin = where that 0 was in the file's own frame (so a build's _building and _terrain parts line up again).

def _varints(data, n):
    out, i, v, s = array("i"), 0, 0, 0
    for b in data:
        v |= (b & 0x7F) << s
        if b & 0x80:
            s += 7
            continue
        out.append(v)
        v = s = 0
        i += 1
        if i == n:
            break
    return out


def _is_air(state):
    return state.split("[")[0] in ("minecraft:air", "minecraft:cave_air", "minecraft:void_air", "minecraft:structure_void")


def _pack(palette, cells):
    """cells: iterable of (x, y, z, palette index). Drops air, shifts to start at 0, compacts the palette."""
    used, xs, ys, zs, ids = {}, array("i"), array("i"), array("i"), array("i")
    pal = []
    for x, y, z, i in cells:
        st = palette[i]
        if _is_air(st):
            continue
        j = used.get(i)
        if j is None:
            j = used[i] = len(pal)
            pal.append(st)
        xs.append(x); ys.append(y); zs.append(z); ids.append(j)
    origin = [0, 0, 0]
    if xs:
        origin = [min(xs), min(ys), min(zs)]
        mx, my, mz = origin
        xs = array("i", (v - mx for v in xs)); ys = array("i", (v - my for v in ys)); zs = array("i", (v - mz for v in zs))
    return pal, xs, ys, zs, ids, origin


def read_sponge(root):
    root = root.get("Schematic", root)
    blocks = root.get("Blocks", root)  # v3 keeps palette + data under Blocks
    pal_map = blocks.get("Palette") or root.get("Palette")
    data = blocks["Data"] if "Data" in blocks else root.get("BlockData")
    w, h, l = int(root["Width"]), int(root["Height"]), int(root["Length"])
    palette = ["minecraft:air"] * (max(pal_map.values()) + 1)
    for k, v in pal_map.items():
        palette[v] = k
    raw = bytes(b & 0xFF for b in data) if isinstance(data, list) else bytes(data)
    idx = _varints(raw, w * h * l)

    def cells():
        for i, p in enumerate(idx):
            yield i % w, i // (w * l), (i // w) % l, p   # index = (y * l + z) * w + x
    return _pack(palette, cells())


def read_litematic(root):
    """Litematica: one or more regions, block states as tightly packed longs (bits per entry from palette size)."""
    all_cells, palette, offset = [], [], {}
    for reg in root.get("Regions", {}).values():
        pos, size = reg["Position"], reg["Size"]
        sx, sy, sz = int(size["x"]), int(size["y"]), int(size["z"])
        ox = int(pos["x"]) + min(0, sx + 1); oy = int(pos["y"]) + min(0, sy + 1); oz = int(pos["z"]) + min(0, sz + 1)
        sx, sy, sz = abs(sx), abs(sy), abs(sz)
        pal = [state_string(p) for p in reg["BlockStatePalette"]]
        base = len(palette)
        palette += pal
        bits = max(2, (len(pal) - 1).bit_length())
        mask = (1 << bits) - 1
        longs = [v & 0xFFFFFFFFFFFFFFFF for v in reg["BlockStates"]]
        for i in range(sx * sy * sz):
            b = i * bits
            li, off = b >> 6, b & 63
            v = longs[li] >> off
            if off + bits > 64:
                v |= longs[li + 1] << (64 - off)
            p = v & mask
            if p:
                x = i % sx; z = (i // sx) % sz; y = i // (sx * sz)   # index = (y * sz + z) * sx + x
                all_cells.append((ox + x, oy + y, oz + z, base + p))
    return _pack(palette, all_cells)


def read_structure_or_blueprint(root):
    if "blocks" in root and isinstance(root["blocks"], list) and root["blocks"] and isinstance(root["blocks"][0], dict):
        # vanilla structure block file
        pal_list = root.get("palette") or (root.get("palettes") or [[]])[0]
        palette = [state_string(p) for p in pal_list]
        return _pack(palette, ((b["pos"][0], b["pos"][1], b["pos"][2], b["state"]) for b in root["blocks"]))
    # mod blueprint: palette + int quads (x, y, z, index), absolute coordinates; air = "dig here"
    palette = [state_string(p) for p in root.get("palette", [])]
    b = root.get("blocks", [])
    return _pack(palette, ((b[i], b[i + 1], b[i + 2], b[i + 3]) for i in range(0, len(b) - 3, 4)))


def read_any(path):
    path = Path(path)
    root = read_nbt(path.read_bytes())
    if path.suffix == ".litematic":
        return read_litematic(root)
    if path.suffix == ".nbt":
        return read_structure_or_blueprint(root)
    return read_sponge(root)


def build_payload(path):
    """Compact transfer for the viewer: base64 little-endian uint16 x, y, z, palette index per block."""
    pal, xs, ys, zs, ids, origin = read_any(path)
    flat = array("H")
    for i in range(len(xs)):
        flat.extend((xs[i], ys[i], zs[i], ids[i]))
    if sys.byteorder != "little":
        flat.byteswap()
    size = [max(xs) + 1, max(ys) + 1, max(zs) + 1] if xs else [0, 0, 0]
    return {"palette": pal, "count": len(xs), "size": size, "origin": origin, "blocksB64": base64.b64encode(flat.tobytes()).decode()}


# ---------------------------------------------------------------------------------------- library

def _entry(path, source, **extra):
    st = path.stat()
    return {"name": path.stem.replace("_", " ").title(), "file": path.name, "path": str(path), "source": source,
            "format": path.suffix[1:], "mtime": st.st_mtime, "bytes": st.st_size, **extra}


def list_builds(cfg):
    """The active schematics: the files added in the studio (kept in studio/data/uploads/), newest first. One saved
    with its terrain parts (X.schem + X_building.schem + X_terrain.schem) is one entry with both parts."""
    out = []
    if UPLOADS.is_dir():
        for f in UPLOADS.iterdir():
            if f.suffix not in FORMATS or f.stem.endswith(("_building", "_terrain")):
                continue
            b, t = f.with_name(f.stem + "_building" + f.suffix), f.with_name(f.stem + "_terrain" + f.suffix)
            extra = {"building": str(b), "terrain": str(t)} if b.is_file() and t.is_file() else {}
            out.append(_entry(f, "Uploaded", **extra))
    out.sort(key=lambda e: -e["mtime"])
    return out


def game_dirs(cfg):
    out = []
    for gd in cfg["gameDirs"]:
        p = Path(gd)
        label = ("CurseForge: " + p.name if "curseforge" in str(p).lower() else
                 "Dev client" if p.name == "run" else "Minecraft launcher" if p == Path(_default_game_dir()) else p.name)
        out.append({"path": gd, "label": label, "exists": p.is_dir()})
    return out


def readable(path, cfg):
    """Only serve files the library lists from."""
    p = Path(path).resolve()
    roots = [OUT, UPLOADS]
    return p.suffix in FORMATS and p.is_file() and any(r.resolve() in p.parents for r in roots)


def send_to_game(req, cfg):
    """Copy a schematic into <game dir>/freecam_ghosts/import/ so /ghost import can place it."""
    src = Path(req["path"])
    if not readable(src, cfg):
        raise ValueError("unknown file")
    if req["gameDir"] not in cfg["gameDirs"]:
        raise ValueError("unknown game folder")
    name = "".join(c if c.isalnum() or c in "._-" else "_" for c in (req.get("name") or src.stem)) + src.suffix
    dest_dir = Path(req["gameDir"]) / "freecam_ghosts" / "import"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest_dir / name)
    return {"saved": str(dest_dir / name), "command": f'/ghost import "{name}"'}


def save_upload(name, raw):
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(name).name)[-80:]
    if Path(name).suffix not in FORMATS:
        raise ValueError("expected a .schem, .litematic or .nbt file")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS / name
    dest.write_bytes(raw)
    try:
        read_any(dest)  # fail now if it can't be read
    except Exception:
        dest.unlink()
        raise
    # A build from this repo (out/) that was saved with its terrain: bring its building/terrain parts along, so the
    # materials count only what has to be built and Send can give the auto-builder just the building.
    if OUT.is_dir():
        for twin in OUT.rglob(name):
            b = twin.with_name(twin.stem + "_building" + twin.suffix)
            t = twin.with_name(twin.stem + "_terrain" + twin.suffix)
            if b.is_file() and t.is_file() and twin.read_bytes() == raw:
                shutil.copyfile(b, UPLOADS / b.name)
                shutil.copyfile(t, UPLOADS / t.name)
                break
    return {"path": str(dest)}


def remove_upload(path):
    p = Path(path).resolve()
    if UPLOADS.resolve() not in p.parents:
        raise ValueError("not an active schematic")
    for f in (p, p.with_name(p.stem + "_building" + p.suffix), p.with_name(p.stem + "_terrain" + p.suffix)):
        f.unlink(missing_ok=True)
    return {"removed": p.name}


# ---------------------------------------------------------------------------------------- server

class Handler(SimpleHTTPRequestHandler):
    cfg = None

    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, ctype):
        data = Path(path).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(url.query)
        cfg = self.cfg
        try:
            if url.path in ("/", "/index.html"):
                return self.send_file(WEB / "index.html", "text/html")
            if url.path.startswith("/web/"):
                f = (WEB / url.path[5:]).resolve()
                if WEB.resolve() in f.parents and f.is_file():
                    ctype = "text/javascript" if f.suffix == ".js" else "text/css" if f.suffix == ".css" else "application/octet-stream"
                    return self.send_file(f, ctype)
            if url.path.startswith("/mc/"):
                f = (ASSETS / urllib.parse.unquote(url.path[4:])).resolve()
                if ASSETS.resolve() in f.parents and f.is_file():
                    return self.send_file(f, "image/png" if f.suffix == ".png" else "application/json")
                return self.send_json({"error": "not found"}, 404)
            if url.path == "/api/builds":
                return self.send_json({"builds": list_builds(cfg), "gameDirs": game_dirs(cfg)})
            if url.path == "/api/build":
                p = q["path"][0]
                if readable(p, cfg):
                    return self.send_json(build_payload(p))
                return self.send_json({"error": "unknown file"}, 403)
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n)
            if url.path == "/api/send":
                return self.send_json(send_to_game(json.loads(raw), self.cfg))
            if url.path == "/api/remove":
                return self.send_json(remove_upload(json.loads(raw)["path"]))
            if url.path == "/api/upload":
                name = urllib.parse.parse_qs(url.query).get("name", ["upload.schem"])[0]
                return self.send_json(save_upload(name, raw))
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)


def main():
    cfg = load_config()
    jar = Path(cfg["clientJar"])
    fetched = ROOT / "corpus" / "downloads" / "client-1.21.1.jar"  # from scripts/fetch_corpus.py vanilla
    if not jar.is_file() and fetched.is_file():
        jar = fetched
    if not jar.is_file():
        sys.exit(f"Minecraft client jar not found: {jar}  (set clientJar in {CONFIG})")
    ensure_assets(jar)
    Handler.cfg = cfg
    server = ThreadingHTTPServer(("127.0.0.1", cfg["port"]), Handler)
    print(f"Build Studio running at http://localhost:{cfg['port']}")
    server.serve_forever()


if __name__ == "__main__":
    main()
