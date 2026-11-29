"""Render corpus builds into (picture, build) training/test pairs: each real building from several camera angles,
with Minecraft's own block models and textures, on a grass plane under a sky - like an in-game screenshot.

The block model code is a port of studio/web/blockmodels.js + mesher.js (blockstates -> models -> faces, face
culling, tints, cutout/translucent textures). Rendering is offscreen OpenGL (moderngl), so it runs on any GPU
including Apple silicon.

Output (corpus/renders/, not in git):
  <build>__v<k>.jpg      512x512 screenshot
  manifest.jsonl         one line per picture: build file, source, camera (azimuth/elevation/fov/distance/target),
                         size, so a pipeline result can later be compared with the true build block by block.

Run: python scripts/render_pairs.py [--views 4] [--size 512] [--limit N] [--only substring] [--all]
     (default: only real buildings - mine_patterns.is_building, a door, >= 15 wall blocks: ~4,700 builds)
Safe to stop and re-run: pictures already in manifest.jsonl are skipped.
Needs studio/data/mc (python scripts/fetch_corpus.py vanilla extracts it).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MC = ROOT / "studio" / "data" / "mc"
BUILDS = ROOT / "corpus" / "builds"
OUT = ROOT / "corpus" / "renders"
sys.path.insert(0, str(Path(__file__).resolve().parent))

DIRS = {"down": (0, -1, 0), "up": (0, 1, 0), "north": (0, 0, -1), "south": (0, 0, 1), "west": (-1, 0, 0),
        "east": (1, 0, 0)}
GRASS = (0x91 / 255, 0xbd / 255, 0x59 / 255)
FOLIAGE = (0x77 / 255, 0xab / 255, 0x2f / 255)
SELF_CULL = ("glass", "ice", "water", "slime", "honey", "leaves")


def tint_for(name):
    if name == "water":
        return (0x3f / 255, 0x76 / 255, 0xe4 / 255)
    if name == "birch_leaves":
        return (0x80 / 255, 0xa7 / 255, 0x55 / 255)
    if name == "spruce_leaves":
        return (0x61 / 255, 0x99 / 255, 0x61 / 255)
    if name == "lily_pad":
        return (0x20 / 255, 0x80 / 255, 0x30 / 255)
    if name.endswith("leaves") or name == "vine":
        return FOLIAGE
    return GRASS


# ------------------------------------------------------------------------------------- block models

def parse_state(s):
    i = s.find("[")
    name = s if i < 0 else s[:i]
    props = {}
    if i >= 0:
        for kv in s[i + 1:-1].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                props[k] = v
    return name.replace("minecraft:", ""), props


_json = {}


def get_json(rel):
    if rel not in _json:
        p = MC / rel
        _json[rel] = json.loads(p.read_text()) if p.exists() else None
    return _json[rel]


_models = {}


def load_model(ref):
    name = ref.replace("minecraft:", "")
    if name in _models:
        return _models[name]
    m = {"textures": {}, "elements": None}
    if not name.startswith("builtin/"):
        j = get_json(f"models/{name}.json")
        if j:
            parent = load_model(j["parent"]) if j.get("parent") else {"textures": {}, "elements": None}
            m = {"textures": {**parent["textures"], **j.get("textures", {})},
                 "elements": j.get("elements") or parent["elements"]}
    _models[name] = m
    return m


def resolve_texture(textures, ref):
    t = ref
    for _ in range(10):
        if not t or not t.startswith("#"):
            break
        t = textures.get(t[1:])
    return t.replace("minecraft:", "") if t and not t.startswith("#") else None


def _when(w, props):
    if not w:
        return True
    if "OR" in w:
        return any(_when(x, props) for x in w["OR"])
    if "AND" in w:
        return all(_when(x, props) for x in w["AND"])
    return all(str(props.get(k)) in str(v).split("|") for k, v in w.items())


def _variant(key, props):
    if key in ("", "normal"):
        return True
    for kv in key.split(","):
        k, v = kv.split("=", 1)
        if k in props and str(props[k]) != v:
            return False
    return True


def resolve_state(s):
    name, props = parse_state(s)
    if name in ("air", "cave_air", "void_air", "structure_void", "barrier", "light", "jigsaw", "structure_block"):
        return name, []
    if name in ("water", "bubble_column", "lava"):
        return name, "fluid"
    bs = get_json(f"blockstates/{name}.json")
    if not bs:
        return name, []
    picks = []
    if "variants" in bs:
        for key, v in bs["variants"].items():
            if _variant(key, props):
                picks.append(v[0] if isinstance(v, list) else v)
                break
    else:
        for part in bs.get("multipart", []):
            if _when(part.get("when"), props):
                a = part["apply"]
                picks.append(a[0] if isinstance(a, list) else a)
    parts = []
    for v in picks:
        m = load_model(v["model"])
        if m["elements"]:
            parts.append((m, v.get("x", 0), v.get("y", 0)))
    return name, parts


def rot_x(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def face_frame(d, f, t):
    if d == "north": return (t[0], t[1], f[2]), (-1, 0, 0), t[0] - f[0], (0, -1, 0), t[1] - f[1]
    if d == "south": return (f[0], t[1], t[2]), (1, 0, 0), t[0] - f[0], (0, -1, 0), t[1] - f[1]
    if d == "west": return (f[0], t[1], f[2]), (0, 0, 1), t[2] - f[2], (0, -1, 0), t[1] - f[1]
    if d == "east": return (t[0], t[1], t[2]), (0, 0, -1), t[2] - f[2], (0, -1, 0), t[1] - f[1]
    if d == "up": return (f[0], t[1], f[2]), (1, 0, 0), t[0] - f[0], (0, 0, 1), t[2] - f[2]
    return (f[0], f[1], t[2]), (1, 0, 0), t[0] - f[0], (0, 0, -1), t[2] - f[2]


def default_uv(d, f, t):
    if d == "down": return [f[0], 16 - t[2], t[0], 16 - f[2]]
    if d == "up": return [f[0], f[2], t[0], t[2]]
    if d == "north": return [16 - t[0], 16 - t[1], 16 - f[0], 16 - f[1]]
    if d == "south": return [f[0], 16 - t[1], t[0], 16 - f[1]]
    if d == "west": return [f[2], 16 - t[1], t[2], 16 - f[1]]
    return [16 - t[2], 16 - t[1], 16 - f[2], 16 - f[1]]


def shade(n):
    if n[1] > 0.5: return 1.0
    if n[1] < -0.5: return 0.5
    if abs(n[2]) > 0.5: return 0.8
    return 0.6


def nearest_dir(v):
    return max(DIRS, key=lambda k: float(np.dot(v, DIRS[k])))


class Atlas:
    """Every block texture in one image (first frame of animated ones); kind = opaque / cutout / translucent."""

    def __init__(self):
        files = sorted((MC / "textures" / "block").glob("*.png"))
        self.cols = 64
        rows = math.ceil(len(files) / self.cols)
        self.W, self.H = self.cols * 16, rows * 16
        img = np.zeros((self.H, self.W, 4), np.uint8)
        self.uv, self.kind = {}, {}
        for i, f in enumerate(files):
            im = Image.open(f).convert("RGBA")
            w = im.width
            im = im.crop((0, 0, w, w)).resize((16, 16), Image.NEAREST)
            a = np.asarray(im)
            cx, cy = (i % self.cols) * 16, (i // self.cols) * 16
            img[cy:cy + 16, cx:cx + 16] = a
            al = a[..., 3]
            name = "block/" + f.stem
            self.kind[name] = "translucent" if ((al > 0) & (al < 255)).any() else "cutout" if (al == 0).any() else "opaque"
            self.uv[name] = (cx / self.W, cy / self.H, 16 / self.W, 16 / self.H)
        self.image = img


def bake_state(name, parts, atlas):
    """Block-local faces: list of dict(pos [4,3] 0..1, uv [4,2], col (r,g,b), cull dir or None, translucent)."""
    faces = []
    full = len(parts) == 1
    for model, rx, ry in parts:
        rot = rot_y(-ry) @ rot_x(-rx)
        els = model["elements"]
        if len(els) != 1:
            full = False
        for el in els:
            f, t = el["from"], el["to"]
            if list(f) != [0, 0, 0] or list(t) != [16, 16, 16] or el.get("rotation"):
                full = False
            er = eo = None
            if el.get("rotation"):
                r = el["rotation"]
                er = {"x": rot_x, "y": rot_y, "z": rot_z}[r["axis"]](r["angle"])
                eo = np.array(r["origin"], float)
            for d, face in (el.get("faces") or {}).items():
                tex = resolve_texture(model["textures"], face.get("texture"))
                if not tex or tex not in atlas.uv:
                    full = False
                    continue
                k = atlas.kind[tex]
                if k != "opaque":
                    full = False
                tl, u, w, v, h = face_frame(d, f, t)
                tl, u, v = np.array(tl, float), np.array(u, float), np.array(v, float)
                corners = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = tl + u * w * a + v * h * b
                    if er is not None:
                        p = er @ (p - eo) + eo
                    corners.append(rot @ (p / 16 - 0.5) + 0.5)
                uvr = face.get("uv") or default_uv(d, f, t)
                uvc = [(uvr[0], uvr[1]), (uvr[2], uvr[1]), (uvr[2], uvr[3]), (uvr[0], uvr[3])]
                rr = int(face.get("rotation", 0) / 90)
                u0, v0, uw, vh = atlas.uv[tex]
                uvs = []
                for i in range(4):
                    uu, vv = uvc[(i - rr + 4) % 4]
                    uvs.append((u0 + min(15.98, max(0.02, uu)) / 16 * uw, v0 + min(15.98, max(0.02, vv)) / 16 * vh))
                n = np.array(DIRS[d], float)
                if er is not None:
                    n = er @ n
                n = rot @ n
                cf = {"bottom": "down", "top": "up"}.get(face.get("cullface"), face.get("cullface"))
                cull = nearest_dir(rot @ np.array(DIRS[cf], float)) if cf in DIRS else None
                s = shade(n)
                col = tuple(c * s for c in tint_for(name)) if "tintindex" in face else (s, s, s)
                faces.append({"pos": np.array(corners), "uv": np.array(uvs), "col": col, "cull": cull,
                              "translucent": k == "translucent"})
    return faces, full and len(faces) >= 6


def fluid_faces(name, atlas):
    tex = "block/water_still" if name != "lava" else "block/lava_still"
    col = tint_for("water") if name != "lava" else (1, 1, 1)
    u0, v0, uw, vh = atlas.uv[tex]
    uv = np.array([(u0, v0), (u0 + uw, v0), (u0 + uw, v0 + vh), (u0, v0 + vh)])
    out = []
    for d in DIRS:
        tl, u, w, v, h = face_frame(d, (0, 0, 0), (16, 14, 16))
        tl, u, v = np.array(tl, float), np.array(u, float), np.array(v, float)
        pos = np.array([(tl + u * w * a + v * h * b) / 16 for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
        s = shade(np.array(DIRS[d], float))
        out.append({"pos": pos, "uv": uv, "col": tuple(c * s for c in col), "cull": d, "translucent": name != "lava"})
    return out


class Blocks:
    """Baked faces per block-state string (cached across builds)."""

    def __init__(self, atlas):
        self.atlas = atlas
        self.cache = {}

    def info(self, state):
        if state not in self.cache:
            name, parts = resolve_state(state)
            if parts == "fluid":
                self.cache[state] = (name, fluid_faces(name, self.atlas), False)
            else:
                faces, full = bake_state(name, parts, self.atlas)
                self.cache[state] = (name, faces, full)
        return self.cache[state]


# ------------------------------------------------------------------------------------------ meshing

AO_LEVELS = np.array([0.52, 0.68, 0.84, 1.0], np.float32)


def mesh(blocks, palette, B, ao=False):
    """Vertex arrays (solid, translucent): float32 [n, 8] = xyz, uv, rgb; 4 verts per quad.
    ao=True darkens face corners next to solid blocks (Minecraft-style smooth lighting / ambient occlusion)."""
    infos = [B.info(s) for s in palette]
    full_ids = np.array([i[2] for i in infos] + [False])
    names = [i[0] for i in infos]
    X, Y, Z = blocks.shape
    pad = np.pad(blocks, 1, constant_values=-1)
    pad_full = full_ids[np.where(pad >= 0, pad, len(infos))]
    occ2 = np.pad(pad_full[1:-1, 1:-1, 1:-1], 2) if ao else None
    out = {False: [], True: []}
    for sid, (name, faces, _) in enumerate(infos):
        if not faces:
            continue
        pos = np.argwhere(blocks == sid)
        if not len(pos):
            continue
        self_cull = any(t in name for t in SELF_CULL)
        same_name = np.array([n == name for n in names] + [False])
        for fc in faces:
            keep = np.ones(len(pos), bool)
            if fc["cull"]:
                dx, dy, dz = DIRS[fc["cull"]]
                q = pos + 1 + np.array([dx, dy, dz])
                nb_full = pad_full[q[:, 0], q[:, 1], q[:, 2]]
                keep &= ~nb_full
                if self_cull:
                    nid = pad[q[:, 0], q[:, 1], q[:, 2]]
                    keep &= ~same_name[np.where(nid >= 0, nid, len(infos))]
            p = pos[keep]
            if not len(p):
                continue
            v = np.zeros((len(p), 4, 8), np.float32)
            v[:, :, :3] = p[:, None, :] + fc["pos"][None]
            v[:, :, 3:5] = fc["uv"][None]
            v[:, :, 5:8] = fc["col"]
            if ao and fc["cull"]:
                n = np.array(DIRS[fc["cull"]])
                tang = [i for i in range(3) if n[i] == 0]
                base = p + 2 + n
                for i in range(4):
                    c = fc["pos"][i]
                    ea = np.zeros(3, int); eb = np.zeros(3, int)
                    ea[tang[0]] = 1 if c[tang[0]] > 0.5 else -1
                    eb[tang[1]] = 1 if c[tang[1]] > 0.5 else -1
                    s1 = occ2[tuple((base + ea).T)]
                    s2 = occ2[tuple((base + eb).T)]
                    cr = occ2[tuple((base + ea + eb).T)]
                    level = np.where(s1 & s2, 0, 3 - (s1.astype(int) + s2 + cr))
                    v[:, i, 5:8] *= AO_LEVELS[level][:, None]
            out[fc["translucent"]].append(v.reshape(-1, 8))
    cat = lambda l: np.concatenate(l) if l else np.zeros((0, 8), np.float32)
    return cat(out[False]), cat(out[True])


def ground(X, Z, margin, atlas):
    u0, v0, uw, vh = atlas.uv["block/grass_block_top"]
    xs, zs = np.meshgrid(np.arange(-margin, X + margin), np.arange(-margin, Z + margin), indexing="ij")
    xs, zs = xs.ravel(), zs.ravel()
    v = np.zeros((len(xs), 4, 8), np.float32)
    for i, (a, b) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        v[:, i, 0], v[:, i, 1], v[:, i, 2] = xs + a, 0.0, zs + b
        v[:, i, 3], v[:, i, 4] = u0 + (0.02 + 15.96 * a) / 16 * uw, v0 + (0.02 + 15.96 * b) / 16 * vh
    v[:, :, 5:8] = [c * 0.95 for c in GRASS]
    return v.reshape(-1, 8)


# ----------------------------------------------------------------------------------------- rendering

VS = """
#version 330
uniform mat4 mvp; uniform mat4 light_mvp;
in vec3 in_pos; in vec2 in_uv; in vec3 in_col;
out vec2 uv; out vec3 col; out float dist; out vec4 lpos;
uniform vec3 eye;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); uv = in_uv; col = in_col; dist = length(in_pos - eye);
  lpos = light_mvp * vec4(in_pos, 1.0); }
"""
SHADOW_VS = """
#version 330
uniform mat4 light_mvp;
in vec3 in_pos; in vec2 in_uv;
out vec2 uv;
void main() { gl_Position = light_mvp * vec4(in_pos, 1.0); uv = in_uv; }
"""
SHADOW_FS = """
#version 330
uniform sampler2D tex;
in vec2 uv;
void main() { if (texture(tex, uv).a < 0.5) discard; }
"""
FS = """
#version 330
uniform sampler2D tex; uniform float alpha_cut; uniform vec3 fog_col; uniform float fog_far;
uniform sampler2D shadow_map; uniform float use_shadow; uniform float shadow_dark;
in vec2 uv; in vec3 col; in float dist; in vec4 lpos;
out vec4 frag;
float lit() {
  vec3 p = lpos.xyz / lpos.w * 0.5 + 0.5;
  if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
  vec2 ts = 1.0 / vec2(textureSize(shadow_map, 0));
  float s = 0.0;
  for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
    s += (p.z - 0.0012 > texture(shadow_map, p.xy + vec2(i, j) * ts).r) ? 0.0 : 1.0;
  return s / 9.0;
}
void main() {
  vec4 t = texture(tex, uv);
  if (t.a < alpha_cut) discard;
  vec3 c = t.rgb * col;
  if (use_shadow > 0.5) c *= mix(shadow_dark, 1.0, lit());
  float f = clamp((dist - fog_far * 0.6) / (fog_far * 0.4), 0.0, 1.0);
  frag = vec4(mix(c, fog_col, f * 0.8), t.a);
}
"""


def perspective(fovy, aspect, near, far):
    f = 1 / math.tan(math.radians(fovy) / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]], np.float32)


def ortho(half, near, far):
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = m[1, 1] = 1 / half
    m[2, 2] = -2 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def look_at(eye, target, up=(0, 1, 0)):
    f = target - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


class Renderer:
    def __init__(self, size):
        import moderngl
        self.size = size
        self.ctx = moderngl.create_standalone_context(require=330)
        self.atlas = Atlas()
        self.blocks = Blocks(self.atlas)
        self.tex = self.ctx.texture((self.atlas.W, self.atlas.H), 4, self.atlas.image.tobytes())
        self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.sprog = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.prog["tex"].value = 0
        self.prog["shadow_map"].value = 1
        self.shadow_tex = self.ctx.depth_texture((4096, 4096))
        self.shadow_tex.compare_func = ""
        self.shadow_tex.repeat_x = self.shadow_tex.repeat_y = False
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_tex)
        ss = 2  # supersample, then downscale (cheap anti-aliasing)
        self.fbo = self.ctx.framebuffer(self.ctx.renderbuffer((size * ss, size * ss), 4, samples=0),
                                        self.ctx.depth_renderbuffer((size * ss, size * ss)))
        self.ss = ss
        self.moderngl = moderngl

    def _draw(self, verts, alpha_cut, blend, shadow_pass=False):
        if not len(verts):
            return
        n = len(verts) // 4
        idx = (np.arange(n, dtype=np.uint32)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3], np.uint32)).ravel()
        vbo = self.ctx.buffer(verts.astype(np.float32).tobytes())
        ibo = self.ctx.buffer(idx.tobytes())
        if shadow_pass:
            vao = self.ctx.vertex_array(self.sprog, [(vbo, "3f 2f 12x", "in_pos", "in_uv")], ibo)
            vao.render()
            vao.release(); vbo.release(); ibo.release()
            return
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 2f 3f", "in_pos", "in_uv", "in_col")], ibo)
        self.prog["alpha_cut"].value = alpha_cut
        if blend:
            self.ctx.enable(self.moderngl.BLEND)
            self.ctx.depth_mask = False
        vao.render()
        if blend:
            self.ctx.disable(self.moderngl.BLEND)
            self.ctx.depth_mask = True
        vao.release(); vbo.release(); ibo.release()

    def render(self, solid, trans, eye, target, fov, far, sky_top, sky_bottom, sun=None):
        """sun: None (flat light, as for the corpus renders) or (direction toward the sun, scene centre,
        scene radius, shadow darkness) to cast sun shadows."""
        S = self.size * self.ss
        self.tex.use(0)
        if sun is not None:
            d, centre, radius, dark = sun
            d = np.array(d, float); d /= np.linalg.norm(d)
            centre = np.array(centre, float)
            lmvp = ortho(radius, 0.1, radius * 4) @ look_at(centre + d * radius * 2, centre)
            self.shadow_fbo.use()
            self.ctx.viewport = (0, 0, 4096, 4096)
            self.ctx.clear(depth=1.0)
            self.ctx.enable(self.moderngl.DEPTH_TEST)
            self.sprog["light_mvp"].write(lmvp.T.astype(np.float32).tobytes())
            self._draw(solid, 0.5, False, shadow_pass=True)
            self.prog["light_mvp"].write(lmvp.T.astype(np.float32).tobytes())
            self.prog["use_shadow"].value = 1.0
            self.prog["shadow_dark"].value = float(dark)
            self.shadow_tex.use(1)
        else:
            self.prog["use_shadow"].value = 0.0
            self.prog["light_mvp"].write(np.eye(4, dtype=np.float32).tobytes())
        self.fbo.use()
        self.ctx.depth_func = "<="   # coplanar overlay faces (grass block sides) must pass the depth test
        self.ctx.viewport = (0, 0, S, S)
        self.ctx.clear(0, 0, 0, 1)
        self.ctx.enable(self.moderngl.DEPTH_TEST)
        self.ctx.disable(self.moderngl.CULL_FACE)
        mvp = perspective(fov, 1.0, 0.1, far * 1.5) @ look_at(eye, target)
        self.prog["mvp"].write(mvp.T.astype(np.float32).tobytes())
        self.prog["eye"].value = tuple(float(c) for c in eye)
        self.prog["fog_col"].value = tuple(sky_bottom)
        self.prog["fog_far"].value = float(far)
        self.tex.use(0)
        self._draw(solid, 0.5, False)
        self._draw(trans, 0.02, True)
        rgba = np.frombuffer(self.fbo.read(components=4), np.uint8).reshape(S, S, 4)[::-1]
        # sky gradient where nothing was drawn
        depth = np.frombuffer(self.fbo.read(attachment=-1, components=1, dtype="f4"), np.float32).reshape(S, S)[::-1]
        drawn = depth < 1.0
        ys = np.linspace(0, 1, S)[:, None, None]
        sky = (np.array(sky_top) * (1 - ys) + np.array(sky_bottom) * ys) * 255
        img = np.where(drawn[..., None], rgba[..., :3].astype(float), sky)
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        return im.resize((self.size, self.size), Image.LANCZOS)


def cameras(shape, views, rng):
    """Spread views around the build: azimuths evenly spaced from a random start, elevation 12-35 deg."""
    X, Y, Z = shape
    centre = np.array([X / 2, Y * 0.45, Z / 2])
    radius = 0.5 * math.sqrt(X * X + Y * Y + Z * Z)
    start = rng.uniform(0, 360)
    out = []
    for k in range(views):
        az = (start + k * 360 / views + rng.uniform(-15, 15)) % 360
        el = rng.uniform(12, 35)
        fov = rng.uniform(40, 60)
        dist = radius / math.sin(math.radians(fov / 2)) * rng.uniform(0.95, 1.15)
        d = np.array([math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el)),
                      math.cos(math.radians(el)) * math.cos(math.radians(az))])
        eye = centre + d * dist
        eye[1] = max(eye[1], 1.7)
        out.append({"azimuth": round(az, 2), "elevation": round(el, 2), "fov": round(fov, 2), "distance": round(dist, 2),
                    "target": [round(float(c), 3) for c in centre], "eye": [round(float(c), 3) for c in eye]})
    return out


SKIES = [((0.47, 0.65, 1.0), (0.75, 0.85, 1.0)), ((0.55, 0.7, 0.95), (0.85, 0.9, 0.98)),
         ((0.35, 0.5, 0.85), (0.95, 0.75, 0.55))]  # clear, hazy, evening


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="only builds whose file name contains this")
    ap.add_argument("--all", action="store_true", help="every build, not just real buildings")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from mine_patterns import base_name, is_building, roles
    OUT.mkdir(parents=True, exist_ok=True)
    R = Renderer(a.size)
    manifest = OUT / "manifest.jsonl"
    done = set()
    if manifest.exists():
        done = {json.loads(l)["image"] for l in manifest.read_text().splitlines() if l.strip()}
    files = sorted(BUILDS.glob("*.npz"))
    if a.only:
        files = [f for f in files if a.only in f.name]
    n_builds = n_imgs = 0
    with open(manifest, "a") as mf:
        for f in files:
            if a.limit and n_builds >= a.limit:
                break
            d = np.load(f)
            blocks, palette = d["blocks"], [str(s) for s in d["palette"]]
            if not a.all:
                # real buildings: is_building, plus a door (glass alone lets cars and ships in) and real walls
                names = [base_name(s) for s in palette]
                if not is_building(blocks, names) or not any(n.endswith("_door") for n in names):
                    continue
                if roles(blocks, palette)[1]["wall"].sum() < 15:
                    continue
            n_builds += 1
            stem = f.stem
            rng = random.Random(f"{a.seed}:{stem}")
            cams = cameras(blocks.shape, a.views, rng)
            todo = [(k, c) for k, c in enumerate(cams) if f"{stem}__v{k}.jpg" not in done]
            if not todo:
                continue
            try:
                solid, trans = mesh(blocks, palette, R.blocks)
            except Exception as e:  # odd block model: skip this build, keep going
                print(f"  skip {stem}: {type(e).__name__}: {e}", flush=True)
                continue
            X, Y, Z = blocks.shape
            margin = max(64, int(max(X, Z) * 3))  # ground runs past the fog, so no edge shows
            solid = np.concatenate([solid, ground(X, Z, margin, R.atlas)])
            for k, c in todo:
                sky = SKIES[rng.randrange(len(SKIES))]
                img = R.render(solid, trans, np.array(c["eye"]), np.array(c["target"]), c["fov"],
                               c["distance"] * 2.5, *sky)
                name = f"{stem}__v{k}.jpg"
                img.save(OUT / name, quality=90)
                mf.write(json.dumps({"image": name, "build": f.name, "source": str(d["source"]), "view": k,
                                     "shape": list(blocks.shape), "size": a.size, **c}) + "\n")
                n_imgs += 1
            if n_builds % 200 == 0:
                print(f"  {n_builds} builds, {n_imgs} pictures", flush=True)
                mf.flush()
    print(f"{n_builds} builds, {n_imgs} new pictures -> {OUT}")


if __name__ == "__main__":
    main()
