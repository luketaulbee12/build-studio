"""St. Nikolai, Hamburg (neo-gothic) from the user's Pinterest reference, in grey stone with dark slate roofs, on
realistic terrain, with a full interior.

Read from the picture (south elevation, tower to the west/left):
  - one great west tower: angle buttresses rising in stages with setbacks and pinnacles, a clock stage, a tall
    belfry with paired openings and gables (wimpergs) crowning every face, corner pinnacles, a very tall
    octagonal spire with dormer openings (lucarnes) and ribbed corners
  - nave with aisles: tall traceried windows on two levels (aisle + clerestory), buttresses with pinnacles along
    the aisles, flying buttresses to the clerestory, a steep roof with cresting
  - south transept: big gabled front with a rose window over a gabled portal, flanking turrets
  - slender spire (fleche) over the crossing; choir and polygonal apse to the east; a small side chapel
User's changes: grey stone instead of red brick, dark slate instead of green copper; realistic terrain;
realistic interior.
Interior (invented, as in a real gothic church): narthex with font under the tower, organ loft, clustered piers
with capitals, pointed arcades, triforium, clerestory, quadripartite rib vaults with bosses, stained glass,
patterned floors and tomb slabs, pews, pulpit with sounding board, crossing with lectern, choir stalls, altar
with reredos, side altars in the transepts, chandeliers.
Terrain: fBm hills, a river valley with gravel banks, slope-based rock/grass/dirt, forests by height and slope,
the cathedral on a graded churchyard plateau with a wall, graveyard, yews, paths and a stone bridge.
Run: python scripts/builds/st_nikolai.py -> out/st_nikolai/
"""
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from buildkit import Build, Mix, OPP, full_block, pane, slab, stairs, toward  # noqa: E402

OUT = ROOT / "out" / "st_nikolai"
rng = random.Random(21)
X, Y, Z = 216, 236, 176
b = Build(X, Y, Z, seed=21)
P = 46                         # cathedral floor / churchyard level
CZ = 60                        # long axis z (nave centre line)

# ------------------------------------------------------------------ palettes
STONE = Mix({"stone_bricks": 10, "andesite": 1, "tuff_bricks": 1, "cracked_stone_bricks": 1, "stone": 1},
            low={"mossy_stone_bricks": 2, "cobblestone": 1, "mossy_cobblestone": 1}, low_height=5, base_y=P, seed=1)
TRIM = "polished_andesite"                     # string courses, mouldings, tracery frames, quoins
TRIM_ST = "polished_andesite"                  # stairs material for trim
STONE_ST = ["stone_brick", "stone_brick", "stone_brick", "andesite"]
BASE = Mix({"polished_andesite": 2, "andesite": 2, "stone": 1}, seed=2)     # plinth
SLATE = ["deepslate_tile", "deepslate_tile", "deepslate_tile", "polished_deepslate", "cobbled_deepslate",
         "deepslate_brick"]
SPIRE = ["deepslate_tile", "deepslate_tile", "polished_deepslate", "deepslate_brick"]
RIB_DARK = "polished_blackstone"
MULLION = "stone_brick_wall[up=true]"
GLASS = Mix({"blue_stained_glass_pane": 5, "red_stained_glass_pane": 2, "purple_stained_glass_pane": 2,
             "yellow_stained_glass_pane": 1, "light_blue_stained_glass_pane": 2, "cyan_stained_glass_pane": 1},
            seed=3)
GLASS_BLOCK = Mix({"blue_stained_glass": 5, "red_stained_glass": 2, "purple_stained_glass": 2,
                   "yellow_stained_glass": 1, "light_blue_stained_glass": 2}, seed=4)
VAULT = Mix({"calcite": 6, "smooth_quartz": 1, "white_concrete": 1}, seed=5)   # limewashed webs (no powder: it falls)
RIB = "stone_bricks"


def st(x, y, z, facing, half="bottom", mat=None):
    b.put(x, y, z, stairs(mat or b.pick(STONE_ST), facing, half))


# ====================================================================== TERRAIN
def value_noise(shape, cell, seed):
    r = np.random.default_rng(seed)
    gx, gz = shape[0] // cell + 2, shape[1] // cell + 2
    g = r.random((gx, gz))
    xs = np.arange(shape[0]) / cell
    zs = np.arange(shape[1]) / cell
    xi, zi = xs.astype(int), zs.astype(int)
    xf, zf = xs - xi, zs - zi
    sx, sz = xf * xf * (3 - 2 * xf), zf * zf * (3 - 2 * zf)
    a = g[xi][:, zi]; bb = g[xi + 1][:, zi]; c = g[xi][:, zi + 1]; d = g[xi + 1][:, zi + 1]
    sx, sz = sx[:, None], sz[None, :]
    return a * (1 - sx) * (1 - sz) + bb * sx * (1 - sz) + c * (1 - sx) * sz + d * sx * sz


def fbm(seed, base=64, octaves=5):
    tot, amp, norm = 0, 1.0, 0
    for o in range(octaves):
        tot = tot + amp * value_noise((X, Z), max(2, base >> o), seed + o)
        norm += amp
        amp *= 0.5
    return tot / norm


xs, zs = np.meshgrid(np.arange(X), np.arange(Z), indexing="ij")
n1, n2, n3 = fbm(1), fbm(7, 96), fbm(13, 32, 4)
ridged = 1 - np.abs(2 * fbm(23, 48) - 1)                     # sharp ridges for hills
WL = P - 21                                                    # river water level
# rolling land; hills rising to the north; a valley falling south to the river
h = P - 3 + 10 * (n1 - 0.5) + 6 * (n3 - 0.5)
h += 30 * np.clip((40 - zs) / 40, 0, 1) ** 1.3 * (0.55 + 0.9 * ridged * n2)
h -= 24 * np.clip((zs - 96) / 40, 0, 1) ** 1.2
river_z = 150 + 7 * np.sin(xs / 27.0) + 3 * np.sin(xs / 11.0 + 1.3)
dr = np.abs(zs - river_z)
h = np.where(dr < 14, np.minimum(h, WL + 1 + (dr - 5) * 0.9), h)
riverbed = dr < 5
h = np.where(riverbed, WL - 2 - (5 - dr) * 0.5, h)
# graded churchyard plateau around the cathedral (blends into the land over ~14 blocks)
PX0, PX1, PZ0, PZ1 = 6, 160, 18, 104
dx = np.maximum(np.maximum(PX0 - xs, xs - PX1), 0)
dz = np.maximum(np.maximum(PZ0 - zs, zs - PZ1), 0)
dp = np.hypot(dx, dz)
w = np.clip(1 - dp / 14, 0, 1)
w = w * w * (3 - 2 * w)
h = h * (1 - w) + P * w
H = np.round(h).astype(int)
H = np.clip(H, 3, Y - 40)
b.ground = H.copy()

# fill the ground in bulk (vectorised): stone deep, dirt layer, surface by slope / place
ids = {k: b.sid(k) for k in ("stone", "dirt", "grass_block[snowy=false]", "andesite", "tuff", "gravel",
                              "coarse_dirt", "sand", "clay", "water[level=0]", "mud", "cobblestone",
                              "podzol[snowy=false]", "deepslate", "moss_block", "rooted_dirt")}
ys = np.arange(Y)[None, None, :]
Hh = H[:, :, None]
grid = b.grid.transpose(0, 2, 1)                               # view as [x, z, y]
grid[...] = np.where(ys < Hh - 4, ids["stone"], -1)
grid[...] = np.where((ys >= Hh - 4) & (ys < Hh), ids["dirt"], grid)
grid[...] = np.where(ys < 8, ids["deepslate"], grid)
pad = np.pad(H, 1, mode="edge")
slope = np.max(np.stack([np.abs(H - pad[2:, 1:-1]), np.abs(H - pad[:-2, 1:-1]), np.abs(H - pad[1:-1, 2:]),
                         np.abs(H - pad[1:-1, :-2])]), 0)
r = np.random.default_rng(5).random((X, Z))
top = np.full((X, Z), ids["grass_block[snowy=false]"])
rocky = slope >= 3
top = np.where(rocky, np.where(r < 0.45, ids["stone"], np.where(r < 0.7, ids["andesite"],
                                                                 np.where(r < 0.85, ids["tuff"], ids["gravel"]))), top)
mid = slope == 2
top = np.where(mid & (r < 0.35), ids["coarse_dirt"], top)
top = np.where(mid & (r > 0.9), ids["stone"], top)
bank = (dr < 9) & ~riverbed
top = np.where(bank, np.where(r < 0.4, ids["gravel"], np.where(r < 0.65, ids["sand"],
                                                               np.where(r < 0.8, ids["mud"], top))), top)
top = np.where(riverbed, np.where(r < 0.5, ids["gravel"], np.where(r < 0.8, ids["clay"], ids["sand"])), top)
xi, zi = np.nonzero(np.ones((X, Z), bool))
grid[xi, zi, H[xi, zi]] = top[xi, zi]
# rock exposed under steep faces a few blocks down too (cliff faces are rock, not dirt)
for k in range(1, 4):
    yk = np.clip(H - k, 0, Y - 1)
    grid[xi, zi, yk[xi, zi]] = np.where(rocky[xi, zi], ids["stone"], grid[xi, zi, yk[xi, zi]])
# river water
wm = riverbed | ((dr < 9) & (H < WL))
for x, z in zip(*np.nonzero(wm)):
    for y in range(H[x, z] + 1, WL + 1):
        b.grid[x, y, z] = ids["water[level=0]"]


b.mark_terrain()


def gy(x, z):
    return int(H[min(max(x, 0), X - 1), min(max(z, 0), Z - 1)])


# ====================================================================== GOTHIC PARTS
def plane_pos(axis, plane, a, y, d=0, inward=None):
    """Cell in a wall plane: axis 'x' = wall runs along x at z=plane; d steps along `inward`."""
    ix, iz = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}[inward] if inward else (0, 0)
    return (a + ix * d, y, plane + iz * d) if axis == "x" else (plane + ix * d, y, a + iz * d)


def pointed_head(w):
    """Widths of the rows above the jambs of a pointed arch of width w (each row shrinks one per side;
    the first row keeps full width for a taller, more lancet-like head)."""
    rows = [w]
    cur = w
    while cur > 2:
        cur -= 2
        rows.append(cur)
    if cur == 2:
        rows.append(2)
    return rows


def gothic_window(axis, plane, inward, a0, w, y0, y1, glass=GLASS, recess=1, depth=2, frame=TRIM,
                  mullions=True, hood=True, sill=True):
    """Traceried pointed window: opening through the wall (`depth` blocks), glazed `recess` in from the face,
    stone mullions dividing it into lights, panes in the pointed head, a hood moulding and a sloped sill."""
    c = a0 + (w - 1) / 2
    rows = pointed_head(w)
    cells = []
    for y in range(y0, y1 + 1):
        cells += [(a, y) for a in range(a0, a0 + w)]
    for i, rw in enumerate(rows):
        lo = int(round(c - (rw - 1) / 2))
        cells += [(a, y1 + 1 + i) for a in range(lo, lo + rw)]
    top = y1 + len(rows)
    for a, y in cells:
        for d in range(depth):
            b.put(*plane_pos(axis, plane, a, y, d, inward), None)
        mull = mullions and w >= 3 and y <= y1 and ((w % 2 == 1 and (a - a0) % 2 == 1) or
                                                     (w % 2 == 0 and a - a0 in (w // 2 - 1 + (w // 2) % 2,)))
        if w == 3:
            mull = mullions and y <= y1 and a == a0 + 1 and (y - y0) % 4 != 3 if False else (mullions and y <= y1 and a == a0 + 1)
        cell = MULLION if mull else (pane(glass() if callable(glass) else glass, axis))
        b.put(*plane_pos(axis, plane, a, y, recess, inward), cell)
    # a transom across the lights near the top of the jambs
    if mullions and w >= 3 and y1 - y0 > 6:
        for a in range(a0, a0 + w):
            b.put(*plane_pos(axis, plane, a, y1 - 2, recess, inward), TRIM)
    if hood:   # hood moulding following the arch, one block proud
        outward = OPP[inward]
        lo_hi = [(a0 - 1, y) for y in range(y1 - 1, y1 + 1)] + [(a0 + w, y) for y in range(y1 - 1, y1 + 1)]
        for i, rw in enumerate(rows):
            lo = int(round(c - (rw - 1) / 2))
            lo_hi += [(lo - 1, y1 + 1 + i), (lo + rw, y1 + 1 + i)]
        lo_hi += [(int(round(c)), top + 1)] if w % 2 == 1 else [(int(c), top + 1), (int(c) + 1, top + 1)]
        for a, y in lo_hi:
            p = plane_pos(axis, plane, a, y, 0, inward)
            if b.get(*p) is not None:
                b.put(*p, frame)
    if sill:
        outward = OPP[inward]
        for a in range(a0, a0 + w):
            b.put(*plane_pos(axis, plane, a, y0 - 1, -1, inward), stairs(TRIM_ST, inward))
    return top


def rose(axis, plane, inward, ca, cy, R, depth=2):
    """Rose window: circle of radius R with radiating tracery spokes, rings and a coloured centre."""
    for a in range(int(ca - R - 1), int(ca + R + 2)):
        for y in range(int(cy - R - 1), int(cy + R + 2)):
            d = math.hypot(a - ca, y - cy)
            if d <= R + 0.5:
                for k in range(depth):
                    b.put(*plane_pos(axis, plane, a, y, k, inward), None)
                ang = math.atan2(y - cy, a - ca)
                spokes = 12
                spoke = abs((ang / (2 * math.pi / spokes)) - round(ang / (2 * math.pi / spokes))) < 0.12 and d > 1.6
                ring = (2.2 < d < 3.0) or d > R - 0.6
                sector = int(((ang + math.pi) / (2 * math.pi / spokes))) % spokes
                if d < 1.4:
                    cell = pane("yellow_stained_glass_pane", axis)
                elif spoke or ring:
                    cell = TRIM if ring and d > R - 0.6 else MULLION
                elif d < 2.2:
                    cell = pane("red_stained_glass_pane", axis)           # inner ring of red
                else:                                                      # petals: alternate blue / purple,
                    cell = pane(("blue_stained_glass_pane" if sector % 2 else "purple_stained_glass_pane")
                                if d < R - 1.6 else "light_blue_stained_glass_pane", axis)   # pale outer rim
                b.put(*plane_pos(axis, plane, a, y, 1, inward), cell)
            elif d <= R + 1.5:
                p = plane_pos(axis, plane, a, y, 0, inward)
                if b.get(*p) is not None:
                    b.put(*p, TRIM)


def wimperg(axis, plane, outward, a0, a1, y0, fill=None, finial=True, tracery=True):
    """Gothic gable (wimperg) standing one block proud of a wall: stair edges, stone field, blind tracery
    roundel, finial pinnacle."""
    inward = OPP[outward]
    c = (a0 + a1) / 2
    k = 0
    while a0 + k <= a1 - k:
        y = y0 + k
        for a in range(a0 + k, a1 - k + 1):
            p = plane_pos(axis, plane, a, y, -1, inward)
            if a == a0 + k and a != a1 - k:
                b.put(*p, stairs(TRIM_ST, "east" if axis == "x" else "south"))
            elif a == a1 - k and a != a0 + k:
                b.put(*p, stairs(TRIM_ST, "west" if axis == "x" else "north"))
            else:
                b.put(*p, fill or STONE)
        k += 1
    top = y0 + k
    if tracery and a1 - a0 >= 6:
        ty = y0 + (a1 - a0) // 4 + 1
        for a in range(int(c) - 1, int(c) + 2 + (1 if (a1 - a0) % 2 else 0)):
            for y in (ty - 1, ty, ty + 1):
                if abs(a - c) + abs(y - ty) <= 1.6:
                    b.put(*plane_pos(axis, plane, a, y, -1, inward), "chiseled_stone_bricks"
                          if (a, y) != (round(c), ty) else "polished_andesite")
    if finial:
        p = plane_pos(axis, plane, int(round(c)), top, -1, inward)
        pinnacle(p[0], p[1], p[2], 3)
    return top


def pinnacle(x, y, z, h=4, size=1):
    """Pinnacle: size 1 = slender (walls + rod); size 3 = shafted base with gablets and a spirelet."""
    if size == 1:
        for k in range(h):
            b.put(x, y + k, z, "stone_brick_wall[up=true]" if k < h - 1 else "andesite_wall[up=true]")
        b.put(x, y + h, z, "lightning_rod[facing=up]")
        return y + h
    for k in range(3):
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                b.put(x + dx, y + k, z + dz, STONE if (dx or dz) else TRIM)
    for dx, dz, f in ((-1, 0, "east"), (1, 0, "west"), (0, -1, "south"), (0, 1, "north")):
        b.put(x + dx, y + 3, z + dz, stairs(TRIM_ST, f))
    for dx, dz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        b.put(x + dx, y + 3, z + dz, "stone_brick_wall[up=true]")
        b.put(x + dx, y + 4, z + dz, "lightning_rod[facing=up]")
    for k in range(3, 3 + h):
        b.put(x, y + k, z, STONE if k == 3 else "stone_brick_wall[up=true]")
    b.put(x, y + 3 + h, z, "lightning_rod[facing=up]")
    return y + 3 + h


def buttress(axis, plane, outward, a0, a1, y0, levels, pin=True, pin_size=1):
    """Buttress against a wall plane, stepping back at each level: levels = [(depth, top_y), ...] from the
    ground up; each setback gets a sloped stair weathering; a pinnacle crowns it."""
    inward = OPP[outward]
    yb = y0
    for i, (depth, ytop) in enumerate(levels):
        nxt = levels[i + 1][0] if i + 1 < len(levels) else 0
        for a in range(a0, a1 + 1):
            for d in range(1, depth + 1):
                x, _, z = plane_pos(axis, plane, a, 0, -d, inward)
                for y in range(yb if i else gy(x, z) - 1, ytop + 1):
                    b.put(x, y, z, BASE if y <= P + 2 else STONE)
                if d > nxt:
                    b.put(x, ytop + 1, z, stairs(b.pick(STONE_ST), inward))
        yb = ytop + 1
    if pin:
        ca = (a0 + a1) // 2
        x, _, z = plane_pos(axis, plane, ca, 0, -max(1, levels[-1][0]), inward)
        return pinnacle(x, levels[-1][1] + 1, z, 5 if pin_size == 1 else 4, size=pin_size)


def flyer(axis, plane_from, plane_to, a, y_from, y_to, width=2):
    """Flying buttress spanning from a buttress (plane_from) to the clerestory wall (plane_to), rising."""
    n = abs(plane_to - plane_from)
    step = 1 if plane_to > plane_from else -1
    up_face = None
    for i in range(n + 1):
        p = plane_from + step * i
        y = int(round(y_from + (y_to - y_from) * i / max(n, 1)))
        for da in range(width):
            pos = (a + da, y, p) if axis == "x" else (p, y, a + da)
            facing = ("south" if step > 0 else "north") if axis == "x" else ("east" if step > 0 else "west")
            b.put(*pos, STONE)
            pos2 = (pos[0], y + 1, pos[2])
            b.put(*pos2, stairs(b.pick(STONE_ST), facing))
            if 0 < i < n:
                b.put(pos[0], y - 1, pos[2], stairs(b.pick(STONE_ST), OPP[facing], "top"))


def octdist(dx, dz):
    return max(abs(dx), abs(dz), (abs(dx) + abs(dz)) / 1.41421)


def octa_spire(cx, cz, y0, r0, height, mats=SPIRE, rib=RIB_DARK, lucarne_levels=(), finial=True):
    """Octagonal spire: shrinking octagonal shells, stairs where the face steps in, dark ribs on the 8
    edges, gabled lucarnes on the cardinal faces at given heights, cross finial."""
    for i in range(height):
        r = r0 * (1 - i / height)
        rn = r0 * (1 - (i + 1) / height)
        y = y0 + i
        R = int(r) + 2
        for dx in range(-R, R + 1):
            for dz in range(-R, R + 1):
                d = octdist(dx + 0.5 - (cx % 1), dz + 0.5 - (cz % 1)) if False else octdist(dx, dz)
                if d <= r + 0.5 and d > r - 1.3:
                    x, z = int(cx + dx), int(cz + dz)
                    ang = math.degrees(math.atan2(dz, dx)) % 45
                    on_rib = abs(ang - 22.5) < 6 and d > 0.8
                    if d > rn + 0.5 and r > 0.8:
                        b.put(x, y, z, stairs(b.pick(mats), toward(x, z, cx, cz)) if not on_rib else rib)
                    else:
                        b.put(x, y, z, rib if on_rib else full_block(b.pick(mats)))
                    # crockets: little knobs climbing the ribs every few courses
                    if on_rib and i % 4 == 2 and d > r - 0.6 and r > 1.5:
                        ox_, oz_ = (dx > 0) - (dx < 0), (dz > 0) - (dz < 0)
                        if b.get(x + ox_, y, z + oz_) is None:
                            b.put(x + ox_, y, z + oz_, stairs("polished_blackstone", toward(x + ox_, z + oz_, cx, cz), "top"))
    top = y0 + height
    for ly, lh in lucarne_levels:
        r = r0 * (1 - (ly - y0) / height)
        for dirx, dirz, face in ((1, 0, "east"), (-1, 0, "west"), (0, 1, "south"), (0, -1, "north")):
            fx, fz = int(cx + dirx * (r + 1)), int(cz + dirz * (r + 1))
            axis = "z" if dirx else "x"
            for k in range(-1, 2):
                for y in range(ly, ly + lh):
                    p = (fx, y, fz + k) if dirx else (fx + k, y, fz)
                    edge = k != 0
                    b.put(*p, STONE if edge else pane("black_stained_glass_pane", axis))
                    # the dormer's cheeks back into the spire
                    q = (fx - dirx, y, fz + k) if dirx else (fx + k, y, fz - dirz)
                    b.put(*q, STONE)
            # little gable roof over the lucarne
            for k in range(-2, 3):
                hgt = 2 - abs(k)
                for j in range(hgt + 1):
                    p = (fx, ly + lh + j, fz + k) if dirx else (fx + k, ly + lh + j, fz)
                    if j == hgt:
                        b.put(*p, stairs(b.pick(mats), ("south" if k < 0 else "north") if dirx else
                                         ("east" if k < 0 else "west")) if k else slab(b.pick(mats)))
                    else:
                        b.put(*p, STONE)
            pinnacle(*( (fx + dirx, ly + lh + 3, fz) if dirx else (fx, ly + lh + 3, fz + dirz) ), 2)
    if finial:
        cxi, czi = int(cx), int(cz)
        for k in range(4):
            b.put(cxi, top + k, czi, "polished_blackstone_wall[up=true]")
        b.put(cxi - 1, top + 2, czi, "gold_block"); b.put(cxi + 1, top + 2, czi, "gold_block")
        b.put(cxi, top + 4, czi, "gold_block")
        b.put(cxi, top + 5, czi, "lightning_rod[facing=up]")
    return top


def clock(axis, plane, outward, ca, cy, R=3):
    inward = OPP[outward]
    for a in range(ca - R - 1, ca + R + 2):
        for y in range(cy - R - 1, cy + R + 2):
            d = math.hypot(a - ca, y - cy)
            p = plane_pos(axis, plane, a, y, -1, inward)
            if d <= R - 0.5:
                b.put(*p, "calcite")
            elif d <= R + 0.6:
                b.put(*p, RIB_DARK)
    b.put(*plane_pos(axis, plane, ca, cy, -1, inward), "gold_block")
    for y in range(cy + 1, cy + R):                                      # minute hand (12)
        b.put(*plane_pos(axis, plane, ca, y, -1, inward), "polished_blackstone")
    b.put(*plane_pos(axis, plane, ca + 1, cy, -1, inward), "polished_blackstone")   # hour hand (3)
    b.put(*plane_pos(axis, plane, ca + 2, cy, -1, inward), "polished_blackstone")
    for a, y in ((ca, cy + R - 0.0), (ca, cy - R), (ca + R, cy), (ca - R, cy)):     # gold markers
        b.put(*plane_pos(axis, plane, int(a), int(y), -1, inward), "gold_block")


# ====================================================================== PLAN
TX0, TX1 = 20, 36                     # tower
NX0, NX1 = 37, 92                     # nave
XX0, XX1 = 93, 109                    # crossing
QX0, QX1 = 110, 133                   # choir
AC = 134                              # apse centre x
WZ0, WZ1 = 52, 68                     # central vessel walls (outer faces); inner 54..66
SA0, SA1 = 69, 76                     # south aisle (outer wall at 75..76)
NA0, NA1 = 44, 51                     # north aisle (outer wall at 44..45)
TRS, TRN = 90, 30                     # transept gable faces (south, north)
EAVE = P + 35                         # top of the clerestory walls
AISLE_TOP = P + 17
BAYS_N = [37, 45, 53, 61, 69, 77, 85, 93]
BAYS_Q = [110, 118, 126, 134]

# clear the site above floor level and lay a plinth of floor under the whole building
b.clear(TX0 - 6, AC + 14, P + 1, Y - 1, TRN - 6, TRS + 6)
for x in range(TX0 - 6, AC + 14):
    for z in range(TRN - 6, TRS + 7):
        for y in range(gy(x, z) - 1, P + 1):
            b.put(x, y, z, BASE if y < P else "grass_block[snowy=false]")


def solid_wall_box(x0, x1, z0, z1, y0, y1, t=2):
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            if min(x - x0, x1 - x, z - z0, z1 - z) < t:
                for y in range(y0, y1 + 1):
                    b.put(x, y, z, BASE if y <= P + 2 else STONE)


# floors (interior)
FLOOR_A = "polished_andesite"
FLOOR_B = "polished_deepslate"


def floor(x0, x1, z0, z1, pattern="check"):
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            if pattern == "check":
                s = FLOOR_A if (x + z) % 2 == 0 else "andesite"
                if (x - x0) % 8 == 0 or z in (z0, z1):
                    s = FLOOR_B
            elif pattern == "diag":
                s = FLOOR_A if ((x + z) // 2) % 2 == 0 else "smooth_stone"
            else:
                s = "smooth_stone"
            b.put(x, P, z, s)


# ---------------------------------------------------------------- central vessel walls (nave + choir)
for x0, x1 in ((NX0, NX1), (QX0, QX1)):
    for z0, z1 in ((WZ0, WZ0 + 1), (WZ1 - 1, WZ1)):
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                for y in range(P + 1, EAVE + 1):
                    b.put(x, y, z, STONE)
# aisles: outer walls and floor
for x0, x1 in ((NX0, NX1), (QX0, QX1 - 3)):
    for z0, z1 in ((SA1 - 1, SA1), (NA0, NA0 + 1)):
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                for y in range(P - 1, AISLE_TOP + 1):
                    b.put(x, y, z, BASE if y <= P + 2 else STONE)
    for z in (SA1, NA0):                 # aisle end walls
        pass
for z in range(NA0, SA1 + 1):            # east ends of the choir aisles
    if not (WZ0 <= z <= WZ1):
        for y in range(P - 1, AISLE_TOP + 1):
            b.put(QX1 - 3, y, z, STONE)
            b.put(QX1 - 2, y, z, STONE)
floor(NX0, NX1, WZ0 + 2, WZ1 - 2)
floor(NX0, NX1, SA0, SA1 - 2, "diag"); floor(NX0, NX1, NA0 + 2, NA1, "diag")
floor(QX0, QX1, WZ0 + 2, WZ1 - 2)
floor(QX0, QX1 - 4, SA0, SA1 - 2, "diag"); floor(QX0, QX1 - 4, NA0 + 2, NA1, "diag")

# ---------------------------------------------------------------- arcade: clustered piers + pointed arches
CAP = P + 12


def arcade(bays):
    for z_line, inward in ((WZ0, "south"), (WZ1 - 1, "south")):
        for bx0, bx1 in zip(bays, bays[1:]):
            o0, o1 = bx0 + 2, bx1 - 2                       # opening between the piers
            for z in (z_line, z_line + 1):
                for x in range(o0, o1 + 1):
                    b.put(x, P, z, FLOOR_B)
                    for y in range(P + 1, CAP + 1):
                        b.put(x, y, z, None)
                # pointed arch head
                w = o1 - o0 + 1
                rows = pointed_head(w)
                c = (o0 + o1) / 2
                for i, rw in enumerate(rows[1:], 1):
                    lo = int(round(c - (rw - 1) / 2))
                    for x in range(lo, lo + rw):
                        b.put(x, CAP + i, z, None)
                for i, rw in enumerate(rows[1:], 1):   # arch moulding (voussoirs) in trim
                    lo = int(round(c - (rw - 1) / 2))
                    b.put(lo - 1, CAP + i, z, TRIM); b.put(lo + rw, CAP + i, z, TRIM)
        for bx in bays[1:-1]:
            # clustered pier: polished core, engaged shafts on all four sides, capital and base
            for dx in (-1, 0, 1):
                for z in (z_line, z_line + 1):
                    for y in range(P + 1, CAP + 1):
                        b.put(bx + dx, y, z, TRIM if dx == 0 else "stone_bricks")
            for zz in (z_line - 1, z_line + 2):
                for y in range(P + 1, EAVE - 3 if zz == WZ0 + 2 or zz == WZ1 - 2 else CAP + 1):
                    b.put(bx, y, zz, "andesite_wall[up=true]")
                b.put(bx, P + 1, zz, "polished_andesite")
                b.put(bx, CAP, zz, "chiseled_stone_bricks")
            for dx in (-2, 2):
                for z in (z_line, z_line + 1):
                    b.put(bx + dx, CAP, z, stairs("stone_brick", "west" if dx < 0 else "east", "top"))
            for zz, f in ((z_line - 1, "south"), (z_line + 2, "north")):
                for dx in (-1, 1):
                    b.put(bx + dx, CAP, zz, stairs("polished_andesite", "west" if dx < 0 else "east", "top"))
            # vaulting shaft: the inner shaft carries on up to the vault springing
            for y in range(CAP + 1, EAVE - 4):
                zz = WZ0 + 2 if z_line == WZ0 else WZ1 - 2
                b.put(bx, y, zz, "andesite_wall[up=true]")


arcade(BAYS_N)
arcade(BAYS_Q)

# ---------------------------------------------------------------- triforium + clerestory windows
for bays in (BAYS_N, BAYS_Q):
    for bx0, bx1 in zip(bays, bays[1:]):
        c = (bx0 + bx1) // 2
        for zp, inward in ((WZ0, "south"), (WZ1, "north")):
            # triforium: small arcade of openings into the aisle roof space
            for x in range(c - 2, c + 3):
                if (x - c) % 2 == 0:
                    for y in range(P + 18, P + 21):
                        b.put(x, y, WZ0 + 1 if zp == WZ0 else WZ1 - 1, None)
                    b.put(x, P + 21, WZ0 + 1 if zp == WZ0 else WZ1 - 1, stairs("stone_brick", "east" if x < c else "west", "top") if x != c else TRIM)
            # clerestory: tall 3-light window
            gothic_window("x", zp, inward, c - 2, 5, P + 23, P + 30, depth=2, recess=1)
# triforium sill string course inside
for x in list(range(NX0, NX1 + 1)) + list(range(QX0, QX1 + 1)):
    for z, f in ((WZ0 + 2, "north"), (WZ1 - 2, "south")):
        if b.get(x, P + 17, z) is None:
            b.put(x, P + 17, z, stairs("polished_andesite", f, "top"))

# ---------------------------------------------------------------- aisle windows, buttresses, flyers
for bays, x_end in ((BAYS_N, None), (BAYS_Q[:-1], None)):
    for bx0, bx1 in zip(bays, bays[1:]):
        c = (bx0 + bx1) // 2
        gothic_window("x", SA1, "north", c - 2, 5, P + 4, P + 12, depth=2)
        gothic_window("x", NA0, "south", c - 2, 5, P + 4, P + 12, depth=2)
    for bx in bays:
        for plane, out in ((SA1, "south"), (NA0, "north")):
            buttress("x", plane, out, bx - 1, bx + 1, P,
                     [(4, P + 8), (3, P + 14), (2, P + 22)], pin=True, pin_size=3)
        if bx not in (NX0, XX0):
            flyer("x", SA1 + 2, WZ1 + 1, bx - 1, P + 22, P + 30)
            flyer("x", NA0 - 2, WZ0 - 1, bx - 1, P + 22, P + 30)


# gables over every aisle window, breaking the parapet line (the spiky Gothic Revival look)
for bays in (BAYS_N, BAYS_Q[:-1]):
    for bx0, bx1 in zip(bays, bays[1:]):
        c = (bx0 + bx1) // 2
        wimperg("x", SA1, "south", c - 3, c + 3, P + 15, tracery=False)
        wimperg("x", NA0, "north", c - 3, c + 3, P + 15, tracery=False)


# aisle roofs: lean-to, half-step (stairs + bottom slabs) from the aisle wall up to the clerestory
def aisle_roof(x0, x1, z_eave, z_wall, y_eave):
    step = 1 if z_wall > z_eave else -1
    n = abs(z_wall - z_eave)
    facing = "south" if step > 0 else "north"
    for i in range(n + 2):
        z = z_eave - step + step * i
        y = y_eave + i // 2
        for x in range(x0, x1 + 1):
            if b.get(x, y, z) is None or "stained" in (b.get(x, y, z) or ""):
                b.put(x, y, z, stairs(b.pick(SLATE), facing) if i % 2 == 0 else slab(b.pick(SLATE), "bottom"))


for x0, x1 in ((NX0, NX1), (QX0, QX1 - 2)):
    aisle_roof(x0, x1, SA1, WZ1, AISLE_TOP + 1)
    aisle_roof(x0, x1, NA0, WZ0, AISLE_TOP + 1)
# aisle parapets with pierced quatrefoil-ish balustrade (walls + slabs)
for x in list(range(NX0, NX1 + 1)) + list(range(QX0, QX1 - 2)):
    for z in (SA1, NA0):
        b.put(x, AISLE_TOP + 1, z, TRIM)
        if b.get(x, AISLE_TOP + 2, z) is None:
            b.put(x, AISLE_TOP + 2, z, "stone_brick_wall[up=true]" if x % 2 else "stone_brick_slab[type=bottom]")

# ---------------------------------------------------------------- vaults (quadripartite rib vaults)
def vault(x0, x1, z0, z1, ys, ya, bays, axis="x"):
    """Pointed quadripartite rib vault. axis 'x': the vessel runs along x from x0..x1 and spans z0..z1;
    axis 'z': it runs along z (x0..x1 are then the z range and z0..z1 the x span). Springing ys, apex ya.
    Plaster-white webs, stone ribs one slab proud, carved bosses where ribs meet."""
    def put(a, y, c, blk):
        b.put(a, y, c, blk) if axis == "x" else b.put(c, y, a, blk)

    def get(a, y, c):
        return b.get(a, y, c) if axis == "x" else b.get(c, y, a)
    zc = (z0 + z1) / 2
    hw = (z1 - z0) / 2 + 0.5
    for x in range(x0, x1 + 1):
        bx = max(b_ for b_ in bays if b_ <= x) if any(b_ <= x for b_ in bays) else x0
        nx = min([b_ for b_ in bays if b_ > x] or [x1 + 1])
        L = nx - bx
        u = abs((x - bx) / max(L, 1) - 0.5) * 2          # 1 at transverse arches, 0 mid-bay
        prev = None
        for z in range(z0, z1 + 1):
            t = min(1, abs(z - zc) / hw)
            y = ys + (ya - ys) * (1 - t) ** 0.55
            yi = int(round(y))
            diag = abs(u - t) < 0.12 and t > 0.1
            trans = (x - bx) == 0
            ridge = abs(z - zc) < 0.6
            blk = RIB if (diag or trans or ridge) else VAULT
            put(x, yi, z, blk)
            if prev is not None:
                for yy in range(min(prev, yi), max(prev, yi)):
                    put(x, yy + 1 if yi > prev else yy, z, VAULT if blk == VAULT else RIB)
            if diag or trans:
                put(x, yi - 1, z, "stone_brick_slab[type=top]")
            if trans and ridge or (diag and t < 0.15):
                put(x, yi - 1, z, "chiseled_stone_bricks")      # boss
                put(x, yi - 2, z, "lantern[hanging=true]") if (trans and ridge and ya - ys > 5) else None
            prev = yi
            for yy in range(yi + 1, ya + 2):                       # fill the vault's back (the extrados)
                if get(x, yy, z) is None:
                    put(x, yy, z, "stone")


vault(NX0, NX1, WZ0 + 2, WZ1 - 2, P + 28, EAVE + 1, BAYS_N)
vault(QX0, QX1, WZ0 + 2, WZ1 - 2, P + 28, EAVE + 1, BAYS_Q)
vault(XX0, XX1, WZ0 + 2, WZ1 - 2, P + 28, EAVE + 1, [XX0, XX1 + 1])
for x0, x1, bays in ((NX0, NX1, BAYS_N), (QX0, QX1 - 4, BAYS_Q)):
    vault(x0, x1, SA0, SA1 - 2, P + 11, AISLE_TOP - 1, bays)
    vault(x0, x1, NA0 + 2, NA1, P + 11, AISLE_TOP - 1, bays)

# ---------------------------------------------------------------- main roofs (dark slate, steep, cresting)
ROOF_Y = EAVE + 1
b.gable_roof(NX0, NX1, WZ0, WZ1, ROOF_Y, SLATE, along="x", overhang=1, rise=2, eave=TRIM_ST)
b.gable_roof(QX0, AC, WZ0, WZ1, ROOF_Y, SLATE, along="x", overhang=1, rise=2, eave=TRIM_ST)
b.gable_roof(XX0, XX1, TRN, TRS, ROOF_Y, SLATE, along="z", overhang=1, rise=2, eave=TRIM_ST, gable=STONE)
b.gable_roof(XX0, XX1, WZ0, WZ1, ROOF_Y, SLATE, along="x", overhang=0, rise=2)
RIDGE = ROOF_Y + 2 * 9 + 1
for x in list(range(NX0, NX1 + 1)) + list(range(QX0, AC)):        # iron cresting along the ridge
    b.put(x, RIDGE + 1, CZ, "iron_bars[east=true,west=true]")
    if x % 8 == 1:
        b.put(x, RIDGE + 1, CZ, "lightning_rod[facing=up]")
# gables over the clerestory windows, standing in front of the eaves
for bays in (BAYS_N, BAYS_Q):
    for bx0, bx1 in zip(bays, bays[1:]):
        c = (bx0 + bx1) // 2
        wimperg("x", WZ1 + 1, "south", c - 3, c + 3, P + 33, tracery=False)
        wimperg("x", WZ0 - 1, "north", c - 3, c + 3, P + 33, tracery=False)
# eaves parapet: pierced balustrade + pinnacles at every bay on the clerestory
for bays in (BAYS_N, BAYS_Q):
    for x in range(bays[0], bays[-1] + 1):
        for z in (WZ0 - 1, WZ1 + 1):
            b.put(x, EAVE, z, stairs(TRIM_ST, "south" if z < CZ else "north", "top"))
    for bx in bays:
        for z in (WZ0 - 1, WZ1 + 1):
            pinnacle(bx, EAVE + 1, z, 4)

# ---------------------------------------------------------------- transept
for zf0, zf1, face, out in ((SA0, TRS, TRS, "south"), (TRN, NA1, TRN, "north")):
    for x in range(XX0, XX1 + 1):
        for z in range(zf0, zf1 + 1):
            side = x in (XX0, XX0 + 1, XX1 - 1, XX1)
            end = z in (face, face - 1 if out == "south" else face + 1)
            for y in range(P - 1, EAVE + 1):
                if side or end:
                    b.put(x, y, z, BASE if y <= P + 2 else STONE)
                elif y > P:
                    b.put(x, y, z, None)
    floor(XX0 + 2, XX1 - 2, min(zf0, zf1), max(zf0, zf1), "check")
    lo, hi = (SA0 + 1, TRS - 2) if out == "south" else (TRN + 2, NA1 - 1)
    for zc in range(lo + 2, hi - 2, 8):
        gothic_window("z", XX0, "east", zc, 5, P + 6, P + 26, depth=2)
        gothic_window("z", XX1, "west", zc, 5, P + 6, P + 26, depth=2)
    vault(lo, hi, XX0 + 2, XX1 - 2, P + 28, EAVE + 1, list(range(lo, hi + 1, 8)), axis="z")
    # transept front: portal, wimperg, rose, flanking turrets, gable
    inward = OPP[out]
    cx = (XX0 + XX1) // 2
    # recessed portal: three orders stepping in, jamb shafts, tympanum
    for order in range(3):
        a0, a1 = cx - 3 - order, cx + 3 + order
        top = P + 9 + order
        for a in range(a0, a1 + 1):
            for y in range(P + 1, top + 1):
                p = plane_pos("x", face, a, y, -order, inward) if False else None
    for a in range(cx - 2, cx + 3):
        for y in range(P + 1, P + 10):
            for d in range(2):
                b.put(*plane_pos("x", face, a, y, d, inward), None)
    for i, rw in enumerate(pointed_head(5)[1:], 1):
        lo_ = cx - (rw - 1) // 2
        for a in range(lo_, lo_ + rw):
            for d in range(2):
                b.put(*plane_pos("x", face, a, P + 9 + i, d, inward), "chiseled_stone_bricks")   # tympanum
    for a, hinge in ((cx - 1, "left"), (cx, "right")):
        b.put(*plane_pos("x", face, a, P + 1, 1, inward), f"dark_oak_door[facing={out},half=lower,hinge={hinge}]")
        b.put(*plane_pos("x", face, a, P + 2, 1, inward), f"dark_oak_door[facing={out},half=upper,hinge={hinge}]")
    for a in (cx - 2, cx + 1, cx + 2):
        for y in range(P + 1, P + 10):
            b.put(*plane_pos("x", face, a, y, 1, inward), "dark_oak_planks" if y > P + 2 or a != cx + 1 else None)
    for order in (1, 2):                                   # jamb shafts and arch orders
        for a in (cx - 2 - order, cx + 2 + order):
            for y in range(P + 1, P + 10):
                b.put(*plane_pos("x", face, a, y, -order + 1, inward), "andesite_wall[up=true]")
        for i, rw in enumerate(pointed_head(5 + 2 * order)):
            lo_ = cx - (rw - 1) // 2
            b.put(*plane_pos("x", face, lo_, P + 9 + i, -order + 1, inward), TRIM)
            b.put(*plane_pos("x", face, lo_ + rw - 1, P + 9 + i, -order + 1, inward), TRIM)
    for a in range(cx - 6, cx + 7):                        # porch block projecting for the orders
        for y in range(P + 1, P + 15):
            for d in (1, 2):
                p = plane_pos("x", face, a, y, -d, inward)
                if b.get(*p) is None and abs(a - cx) >= 3 + (d - 1):
                    b.put(*p, STONE)
    wimperg("x", face - (-2 if out == "south" else 2) * 0 + (2 if out == "south" else -2), out, cx - 6, cx + 6, P + 15)
    rose("x", face, inward, cx, P + 26, 6)
    gothic_window("x", face, inward, cx - 5, 3, P + 17, P + 19, depth=2, mullions=False)
    gothic_window("x", face, inward, cx + 3, 3, P + 17, P + 19, depth=2, mullions=False)
    # flanking octagonal turrets
    for tx in (XX0, XX1):
        tz = face + (1 if out == "south" else -1)
        for y in range(P - 1, EAVE + 12):
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if abs(dx) + abs(dz) < 2 or y < EAVE:
                        b.put(tx + dx, y, tz + dz, STONE)
        for y in range(P + 8, EAVE + 10, 7):
            b.put(tx, y, tz + (1 if out == "south" else -1), None)
        b.put(tx, EAVE + 12, tz, STONE)
        octa_spire(tx, tz, EAVE + 13, 1.6, 10, finial=False)
        pinnacle(tx, EAVE + 23, tz, 2)
    # gable copings: tracery band and a finial at the apex
    gtop = ROOF_Y + 2 * 9
    pinnacle(cx, gtop + 1, face, 4, size=3)

# ---------------------------------------------------------------- crossing piers (big, clustered) + fleche
for x, z in ((XX0, WZ0), (XX1 - 1, WZ0), (XX0, WZ1 - 1), (XX1 - 1, WZ1 - 1)):
    for dx in (0, 1):
        for dz in (0, 1):
            for y in range(P + 1, EAVE + 1):
                b.put(x + dx, y, z + dz, TRIM if (dx, dz) == (0, 0) else "stone_bricks")
# open the crossing to the transept arms and nave/choir above the arcade line
for z in range(WZ0, WZ1 + 1):
    for y in range(P + 1, P + 30):
        for x in (XX0 - 1, XX1 + 1):
            pass
for x in range(XX0 + 2, XX1 - 1):
    for z in list(range(WZ0, WZ0 + 2)) + list(range(WZ1 - 1, WZ1 + 1)):
        for y in range(P + 1, P + 30):
            b.put(x, y, z, None)
floor(XX0, XX1, WZ0, WZ1, "check")
octa_spire(104, CZ, RIDGE - 2, 3.6, 40, lucarne_levels=((RIDGE + 3, 4),))
for dx, dz in ((-4, -4), (4, -4), (-4, 4), (4, 4)):
    pinnacle(104 + dx, RIDGE - 4, CZ + dz, 6)

# ---------------------------------------------------------------- apse (5/8 polygon) with tall windows
for x in range(AC - 1, AC + 12):
    for z in range(WZ0 - 4, WZ1 + 5):
        d = octdist(x - AC, z - CZ)
        if x >= AC and d <= 8.5:
            for y in range(P - 1, EAVE + 1):
                b.put(x, y, z, (BASE if y <= P + 2 else STONE) if d > 6.4 else (None if y > P else FLOOR_A))
for ang in (-67.5, -22.5, 22.5, 67.5, 0):
    if ang == 0:
        continue
    for rr in range(8, 12):
        x = int(round(AC + rr * math.cos(math.radians(ang)) * 1.0))
        z = int(round(CZ + rr * math.sin(math.radians(ang)) * 1.0))
        top = P + 26 - (rr - 8) * 4
        for y in range(gy(x, z), top + 1):
            for dd in (0, 1):
                b.put(x, y, z + dd * (1 if ang > 0 else -1) if abs(ang) > 45 else z, STONE)
        b.put(x, top + 1, z, stairs(b.pick(STONE_ST), toward(x, z, AC, CZ)))
        if rr == 11:
            pinnacle(x, top + 2, z, 5)
for ang in (-45, 0, 45, -90, 90):                       # windows on the facets (stained glass blocks)
    cxw = AC + 7.6 * math.cos(math.radians(ang))
    czw = CZ + 7.6 * math.sin(math.radians(ang))
    for x in range(AC, AC + 10):
        for z in range(WZ0 - 3, WZ1 + 4):
            d = octdist(x - AC, z - CZ)
            if 6.4 < d <= 8.5 and math.hypot(x - cxw, z - czw) <= 2.1:
                for y in range(P + 6, P + 30):
                    b.put(x, y, z, GLASS_BLOCK if d > 7.5 else None)
# apse roof: half octagonal cone
for i in range(20):
    r = 9.5 - i / 2
    if r < 0:
        break
    y = ROOF_Y + i
    for x in range(AC, AC + 11):
        for z in range(WZ0 - 4, WZ1 + 5):
            d = octdist(x - AC, z - CZ)
            if r - 1.2 < d <= r + 0.5:
                b.put(x, y, z, stairs(b.pick(SLATE), toward(x, z, AC, CZ)) if d > r - 0.5 else full_block(b.pick(SLATE)))

# ---------------------------------------------------------------- side chapel on the south choir aisle
CH0, CH1, CHZ0, CHZ1 = 114, 124, SA1 + 1, SA1 + 9
solid_wall_box(CH0, CH1, CHZ0, CHZ1, P - 1, P + 11)
b.clear(CH0 + 2, CH1 - 2, P + 1, P + 11, CHZ0 - 2, CHZ1 - 2)
b.gable_roof(CH0, CH1, CHZ0, CHZ1, P + 12, SLATE, along="z", overhang=1, rise=2, gable=STONE, eave=TRIM_ST)
gothic_window("x", CHZ1, "north", (CH0 + CH1) // 2 - 1, 3, P + 4, P + 8, depth=2)
for a in range((CH0 + CH1) // 2 - 1, (CH0 + CH1) // 2 + 2):
    for y in range(P + 1, P + 10):
        for z in (SA1 - 1, SA1):
            b.put(a, y, z, None)                       # opens into the aisle
pinnacle(CH0, P + 12, CHZ1 + 1, 4); pinnacle(CH1, P + 12, CHZ1 + 1, 4)

# ---------------------------------------------------------------- west tower
TB = 3  # wall thickness
for x in range(TX0, TX1 + 1):
    for z in range(WZ0, WZ1 + 1):
        edge = min(x - TX0, TX1 - x, z - WZ0, WZ1 - z) < TB
        for y in range(gy(x, z) - 1, P + 90):
            if edge:
                b.put(x, y, z, BASE if y <= P + 2 else STONE)
            elif y in (P, P + 24, P + 46, P + 64):
                b.put(x, y, z, FLOOR_A if y == P else "spruce_planks")
            elif y > P:
                b.put(x, y, z, None)
TCX = (TX0 + TX1) // 2
# angle buttresses at the four corners, stepping back up the stages
for cx_, cz_ in ((TX0, WZ0), (TX1, WZ0), (TX0, WZ1), (TX1, WZ1)):
    sx = -1 if cx_ == TX0 else 1
    sz = -1 if cz_ == WZ0 else 1
    for axis, plane, out, a0 in (("x", cz_, "north" if sz < 0 else "south", cx_ - (2 if sx > 0 else 0)),
                                 ("z", cx_, "west" if sx < 0 else "east", cz_ - (2 if sz > 0 else 0))):
        buttress(axis, plane, out, a0, a0 + 2, P, [(4, P + 30), (3, P + 56), (2, P + 82)], pin=False)
    pinnacle(cx_ + sx, P + 83, cz_ + sz, 7, size=3)
# string courses marking the stages
for y in (P + 30, P + 56, P + 82):
    for x, z in b.outer_row(TX0 - 1, TX1 + 1, WZ0 - 1, WZ1 + 1):
        if b.get(x, y, z) is None:
            b.put(x, y, z, stairs(TRIM_ST, toward(x, z, TCX, CZ), "top"))
# west portal: deep, recessed orders, under a big wimperg; a great window above
inward = "east"
for a in range(CZ - 2, CZ + 3):
    for y in range(P + 1, P + 12):
        for d in range(TB):
            b.put(*plane_pos("z", TX0, a, y, d, inward), None)
for i, rw in enumerate(pointed_head(5)[1:], 1):
    lo_ = CZ - (rw - 1) // 2
    for a in range(lo_, lo_ + rw):
        for d in range(TB):
            b.put(*plane_pos("z", TX0, a, P + 11 + i, d, inward), "chiseled_stone_bricks" if d == 2 else None)
for order in (1, 2, 3):
    for a in (CZ - 2 - order, CZ + 2 + order):
        for y in range(P + 1, P + 12):
            b.put(*plane_pos("z", TX0, a, y, -order + 1, inward), "andesite_wall[up=true]" if order % 2 else TRIM)
    for i, rw in enumerate(pointed_head(5 + 2 * order)):
        lo_ = CZ - (rw - 1) // 2
        for a in (lo_, lo_ + rw - 1):
            b.put(*plane_pos("z", TX0, a, P + 11 + i, -order + 1, inward), TRIM)
for a in range(CZ - 6, CZ + 7):
    for y in range(P + 1, P + 17):
        for d in (1, 2):
            p = plane_pos("z", TX0, a, y, -d, inward)
            if b.get(*p) is None and abs(a - CZ) >= 2 + d:
                b.put(*p, STONE)
for a, hinge in ((CZ - 1, "left"), (CZ, "right")):
    b.put(*plane_pos("z", TX0, a, P + 1, 2, inward), f"dark_oak_door[facing=west,half=lower,hinge={hinge}]")
    b.put(*plane_pos("z", TX0, a, P + 2, 2, inward), f"dark_oak_door[facing=west,half=upper,hinge={hinge}]")
for a in (CZ - 2, CZ + 1, CZ + 2):
    for y in range(P + 1, P + 12):
        b.put(*plane_pos("z", TX0, a, y, 2, inward), "dark_oak_planks" if (y > P + 2 or a != CZ + 1) else None)
wimperg("z", TX0 - 2, "west", CZ - 7, CZ + 7, P + 17)
gothic_window("z", TX0, "east", CZ - 3, 7, P + 27, P + 36, depth=TB)
# side windows of the tower's lower stage (north and south)
for zp, inw in ((WZ0, "south"), (WZ1, "north")):
    gothic_window("x", zp, inw, TCX - 1, 3, P + 28, P + 35, depth=TB)
# clock stage
for axis, plane, out in (("z", TX0, "west"), ("x", WZ0, "north"), ("x", WZ1, "south"), ("z", TX1, "east")):
    clock(axis, plane, out, CZ if axis == "z" else TCX, P + 60, 3)
# second stage: tall paired windows on every face
for axis, plane, inw in (("z", TX0, "east"), ("z", TX1, "west"), ("x", WZ0, "south"), ("x", WZ1, "north")):
    cen = CZ if axis == "z" else TCX
    for a0 in (cen - 4, cen + 2):
        gothic_window(axis, plane, inw, a0, 3, P + 40, P + 50, depth=TB)
# belfry: paired tall openings with louvres on every face, each pair under a wimperg breaking the parapet
for axis, plane, inw, out in (("z", TX0, "east", "west"), ("z", TX1, "west", "east"),
                              ("x", WZ0, "south", "north"), ("x", WZ1, "north", "south")):
    cen = CZ if axis == "z" else TCX
    for a0 in (cen - 4, cen + 2):
        gothic_window(axis, plane, inw, a0, 3, P + 66, P + 79, glass=None, depth=TB, recess=1, mullions=False)
        for a in range(a0, a0 + 3):
            for y in range(P + 66, P + 80):
                if y % 2 == 0:
                    b.put(*plane_pos(axis, plane, a, y, 1, inw), "dark_oak_slab[type=top]")
                else:
                    b.put(*plane_pos(axis, plane, a, y, 1, inw), None)
    wimperg(axis, plane, out, cen - 7, cen + 7, P + 84)
    for a in (cen - 8, cen + 8):
        px_, py_, pz_ = plane_pos(axis, plane, a, P + 84, -1, inw)
        pinnacle(px_, py_, pz_, 5)
    for a in (cen - 5, cen + 5):
        px_, py_, pz_ = plane_pos(axis, plane, a, P + 57, -1, inw)
        if b.get(px_, py_, pz_) is None:
            pinnacle(px_, py_, pz_, 3)
# bells
for x, z in ((TCX - 2, CZ - 2), (TCX + 2, CZ + 2), (TCX + 2, CZ - 2)):
    b.put(x, P + 76, z, "dark_oak_planks"); b.put(x, P + 75, z, "bell[attachment=ceiling,facing=north]")
for x in range(TX0 + TB, TX1 - TB + 1):
    b.put(x, P + 77, CZ - 2, "dark_oak_log[axis=x]"); b.put(x, P + 77, CZ + 2, "dark_oak_log[axis=x]")
# top: corbelled pierced parapet
for x, z in b.outer_row(TX0 - 1, TX1 + 1, WZ0 - 1, WZ1 + 1):
    b.put(x, P + 89, z, stairs(TRIM_ST, toward(x, z, TCX, CZ), "top"))
    b.put(x, P + 90, z, TRIM)
    b.put(x, P + 91, z, "stone_brick_wall[up=true]" if (x + z) % 2 else TRIM)
b.box(TX0, TX1, P + 90, P + 90, WZ0, WZ1, "polished_andesite")
# the great octagonal spire with lucarnes and ribs
SPIRE_TOP = octa_spire(TCX, CZ, P + 91, 7.4, 82, lucarne_levels=((P + 96, 7), (P + 120, 5), (P + 142, 3)))
for dx, dz in ((-6, -6), (6, -6), (-6, 6), (6, 6)):     # pinnacle cluster round the spire base
    pinnacle(TCX + dx, P + 91, CZ + dz, 9, size=3)
# tower arch into the nave (open the east wall of the tower at ground level)
for z in range(CZ - 4, CZ + 5):
    for y in range(P + 1, P + 20):
        for x in range(TX1 - TB + 1, NX0 + 1):
            b.put(x, y, z, None)
b.round_arch if False else None

# ---------------------------------------------------------------- plinth + base mouldings all round
# (decide every cell from a snapshot taken first: deciding cell by cell lets each new moulding count as
#  "wall" for its neighbour, and the moulding floods the whole churchyard)
WALLISH = ("stone_bricks", "andesite", "tuff_bricks", "cracked_stone", "mossy_stone", "polished_andesite", "stone")
todo = []
for x in range(TX0 - 6, AC + 14):
    for z in range(TRN - 6, TRS + 7):
        if b.get(x, P + 1, z) is None and b.get(x, P, z) == "grass_block[snowy=false]":
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = b.get(x + dx, P + 1, z + dz) or ""
                if nb.startswith(WALLISH) and "stairs" not in nb and "slab" not in nb and "wall[" not in nb:
                    todo.append((x, z, {(1, 0): "east", (-1, 0): "west", (0, 1): "south", (0, -1): "north"}[(dx, dz)]))
                    break
for x, z, f in todo:
    b.put(x, P + 1, z, stairs("polished_andesite", f))

# ====================================================================== INTERIOR FURNISHING
# pews in the nave: two blocks with a central aisle; ends as trapdoor panels
for x in range(NX0 + 9, NX1 - 4, 2):
    for z in list(range(WZ0 + 3, CZ - 1)) + list(range(CZ + 2, WZ1 - 2)):
        b.put(x, P + 1, z, "dark_oak_stairs[facing=west,half=bottom,shape=straight]")
    for z, f in ((WZ0 + 2, "south"), (CZ - 1, "north"), (CZ + 1, "south"), (WZ1 - 2, "north")):
        if b.get(x, P + 1, z) is None:
            b.put(x, P + 1, z, f"dark_oak_trapdoor[facing={f},half=bottom,open=true]")
# red runner up the central aisle
for x in range(NX0 + 2, QX1):
    if b.get(x, P + 1, CZ) is None:
        b.put(x, P + 1, CZ, "red_carpet")
# pulpit on a nave pier, with stair and sounding board
PX, PZ = 77, WZ1 - 3
b.put(PX, P + 1, PZ, TRIM); b.put(PX, P + 2, PZ, "andesite_wall[up=true]"); b.put(PX, P + 3, PZ, "andesite_wall[up=true]")
for dx in (-1, 0, 1):
    for dz in (-1, 0):
        b.put(PX + dx, P + 4, PZ + dz, "dark_oak_planks")
        b.put(PX + dx, P + 5, PZ + dz, "dark_oak_trapdoor[facing=north,half=bottom,open=true]" if dz == -1 else None)
for dx in (-1, 0, 1):
    b.put(PX + dx, P + 8, PZ, "dark_oak_slab[type=top]"); b.put(PX + dx, P + 8, PZ - 1, "dark_oak_slab[type=top]")
for i in range(3):
    b.put(PX + 2 + i, P + 3 - i, PZ, "dark_oak_stairs[facing=west,half=bottom,shape=straight]")
# font under the tower
b.put(TCX, P + 1, CZ, "polished_andesite"); b.put(TCX, P + 2, CZ, "water_cauldron[level=3]")
for dx, dz, f in ((-1, 0, "east"), (1, 0, "west"), (0, -1, "south"), (0, 1, "north")):
    b.put(TCX + dx, P + 1, CZ + dz, stairs("polished_andesite", f))
# organ loft over the west end of the nave with the organ against the tower arch
for x in range(NX0 + 1, NX0 + 6):
    for z in range(WZ0 + 2, WZ1 - 1):
        b.put(x, P + 16, z, "dark_oak_planks")
    for z in (WZ0 + 2, WZ1 - 2):
        for y in range(P + 1, P + 16):
            if x in (NX0 + 1, NX0 + 5):
                b.put(x, y, z, "dark_oak_log[axis=y]")
for z in range(WZ0 + 2, WZ1 - 1):
    b.put(NX0 + 6, P + 17, z, "dark_oak_fence")
    b.put(NX0 + 6, P + 16, z, "dark_oak_stairs[facing=west,half=top,shape=straight]")
for z in range(WZ0 + 3, WZ1 - 2):
    hgt = 7 + int(4 * math.cos((z - CZ) / 4.5)) + (2 if z == CZ else 0)
    for y in range(P + 17, P + 17 + hgt):
        b.put(NX0 + 1, y, z, "dark_oak_planks" if y < P + 19 else ("iron_bars[north=true,south=true]" if z % 2 else "chain[axis=y]"))
    b.put(NX0 + 1, P + 17 + hgt, z, "lightning_rod[facing=up]")
    b.put(NX0 + 2, P + 17, z, "dark_oak_planks"); b.put(NX0 + 2, P + 18, z, "dark_oak_slab[type=bottom]")
# crossing: lectern and a raised step to the choir
b.put(XX0 + 3, P + 1, CZ - 3, "lectern[facing=west,has_book=true]")
for z in range(WZ0 + 2, WZ1 - 1):
    b.put(XX1, P + 1, z, stairs("polished_andesite", "east"))
    for x in range(QX0, AC + 8):
        if b.get(x, P + 1, z) is None and octdist(x - AC, z - CZ) < 6.5 or (QX0 <= x < AC and b.get(x, P + 1, z) is None):
            b.put(x, P + 1, z, "polished_andesite_slab[type=bottom]" if x < QX1 - 4 else "polished_andesite")
# choir stalls with canopies
for x in range(QX0 + 1, QX1 - 6):
    for z, f, cz2 in ((WZ0 + 3, "north", WZ0 + 2), (WZ1 - 3, "south", WZ1 - 2)):
        b.put(x, P + 2, z, f"dark_oak_stairs[facing={f},half=bottom,shape=straight]")
        for y in range(P + 2, P + 6):
            b.put(x, y, cz2, "dark_oak_planks" if y < P + 5 else f"dark_oak_trapdoor[facing={'south' if f == 'north' else 'north'},half=top,open=false]")
        if x % 2 == 0:
            b.put(x, P + 7, cz2, "dark_oak_fence")
# high altar on three steps, reredos with pinnacles, candles, gold
AX = AC + 1
for k in range(3):
    for z in range(CZ - 4 + k, CZ + 5 - k):
        b.put(AX - 3 + k, P + 2 + k, z, stairs("polished_andesite", "west"))
        for x in range(AX - 2 + k, AX + 4):
            b.put(x, P + 2 + k, z, "polished_andesite" if x > AX - 3 + k else b.get(x, P + 2 + k, z))
for z in range(CZ - 2, CZ + 3):
    b.put(AX + 1, P + 5, z, "calcite"); b.put(AX + 1, P + 6, z, "smooth_quartz_slab[type=bottom]")
b.put(AX + 1, P + 6, CZ - 2, "candle[candles=4,lit=true]"); b.put(AX + 1, P + 6, CZ + 2, "candle[candles=4,lit=true]")
for z in range(CZ - 3, CZ + 4):
    for y in range(P + 5, P + 13):
        b.put(AX + 3, y, z, "chiseled_stone_bricks" if (y + z) % 3 else "gold_block" if y == P + 10 and z == CZ else TRIM)
for z in (CZ - 3, CZ, CZ + 3):
    pinnacle(AX + 3, P + 13, z, 3)
b.put(AX + 2, P + 9, CZ, "gold_block"); b.put(AX + 2, P + 10, CZ, "gold_block"); b.put(AX + 2, P + 11, CZ, "gold_block")
b.put(AX + 2, P + 10, CZ - 1, "gold_block"); b.put(AX + 2, P + 10, CZ + 1, "gold_block")
# side altars in the transept arms
for z, f in ((TRS - 4, "north"), (TRN + 4, "south")):
    b.box(104 - 2, 104 + 2, P + 1, P + 1, z, z, "polished_andesite")
    b.put(104, P + 2, z, "candle[candles=3,lit=true]")
    for y in range(P + 2, P + 8):
        b.put(104, y, z + (1 if f == "north" else -1), "chiseled_stone_bricks")
# chandeliers: chains from the vault bosses, a ring of lanterns and candles
for bays in (BAYS_N, BAYS_Q):
    for bx0, bx1 in zip(bays, bays[1:]):
        c = (bx0 + bx1) // 2
        top = None
        for y in range(EAVE + 1, P + 14, -1):
            if b.get(c, y, CZ) is None:
                top = y
                break
        if top is None:
            continue
        for y in range(P + 19, top + 1):
            b.put(c, y, CZ, "chain[axis=y]")
        for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            b.put(c + dx, P + 18, CZ + dz, "lantern[hanging=true]")
            b.put(c + dx, P + 19, CZ + dz, "dark_oak_slab[type=top]")
        b.put(c, P + 18, CZ, "dark_oak_fence")
# tomb slabs in the aisles, banners of colour on the arcade (wool hangings)
for x in range(NX0 + 6, NX1, 8):
    b.put(x, P, SA0 + 2, "chiseled_stone_bricks"); b.put(x + 1, P, SA0 + 2, "chiseled_stone_bricks")
    b.put(x, P, NA1 - 2, "chiseled_stone_bricks"); b.put(x + 1, P, NA1 - 2, "chiseled_stone_bricks")

# ---------------------------------------------------------------- more furnishing
# confessionals in the north aisle: dark oak boxes with a door, a grille and a cornice
for cx_ in (NX0 + 20, NX0 + 44):
    for x in range(cx_ - 1, cx_ + 2):
        for z in (NA0 + 2, NA0 + 3):
            for y in range(P + 1, P + 4):
                b.put(x, y, z, "dark_oak_planks")
        b.put(x, P + 4, NA0 + 2, "dark_oak_slab[type=bottom]"); b.put(x, P + 4, NA0 + 3, "dark_oak_stairs[facing=north,half=bottom,shape=straight]")
    b.clear(cx_, cx_, P + 1, P + 2, NA0 + 2, NA0 + 2)
    b.put(cx_, P + 1, NA0 + 3, "dark_oak_door[facing=south,half=lower,hinge=left]")
    b.put(cx_, P + 2, NA0 + 3, "dark_oak_door[facing=south,half=upper,hinge=left]")
    for x in (cx_ - 1, cx_ + 1):
        b.put(x, P + 2, NA0 + 3, "dark_oak_trapdoor[facing=south,half=bottom,open=true]")
    b.put(cx_, P + 5, NA0 + 2, "dark_oak_fence")
# hangings on the nave piers (wool banners), facing the nave
for bx in BAYS_N[1:-1]:
    for z in (WZ0 + 2, WZ1 - 2):
        for dx in (-1, 1):
            # wall banners hung on the piers (real banners in-game; the preview renderer can't draw them)
            if b.get(bx + dx, P + 10, z) is None:
                b.put(bx + dx, P + 10, z, f"red_wall_banner[facing={'south' if z == WZ0 + 2 else 'north'}]")
# altar rail across the choir step, with a gap in the middle
for z in range(WZ0 + 2, WZ1 - 1):
    if abs(z - CZ) > 1:
        b.put(QX1 - 5, P + 2, z, "polished_andesite_wall[up=true]" if z in (WZ0 + 2, WZ1 - 2) else "dark_oak_fence")
# candle stands round the altar
for z in (CZ - 4, CZ + 4):
    for x in (AX - 1, AX + 2):
        b.put(x, P + 5, z, "dark_oak_fence"); b.put(x, P + 6, z, "candle[candles=1,lit=true]")
# star medallion in the crossing floor
for x in range(XX0 + 2, XX1 - 1):
    for z in range(WZ0 + 2, WZ1 - 1):
        dx_, dz_ = x - 101, z - CZ
        d = math.hypot(dx_, dz_)
        ang = math.atan2(dz_, dx_)
        star = d <= 3.2 + 2.6 * abs(math.cos(4 * ang)) ** 6
        if d < 1.2:
            b.put(x, P, z, "gold_block")
        elif star and d < 6.2:
            b.put(x, P, z, "calcite" if (int(d) % 2 == 0) else "polished_deepslate")
        elif 6.2 <= d < 7.0:
            b.put(x, P, z, "polished_deepslate")
# side chapel altar
CHX = (CH0 + CH1) // 2
b.box(CHX - 1, CHX + 1, P + 1, P + 1, CHZ1 - 2, CHZ1 - 2, "polished_andesite")
b.put(CHX, P + 2, CHZ1 - 2, "candle[candles=2,lit=true]")
for y in range(P + 2, P + 7):
    b.put(CHX, y, CHZ1 - 1, "chiseled_stone_bricks" if y != P + 5 else "gold_block")
for x in range(CHX - 2, CHX + 3):
    b.put(x, P + 1, CHZ1 - 4, "dark_oak_stairs[facing=north,half=bottom,shape=straight]")
# holy water stoups by the doors
for x, z in ((TX1 - TB, CZ - 4), (TX1 - TB, CZ + 4), (XX0 + 3, TRS - 3), (XX0 + 3, TRN + 3)):
    b.put(x, P + 1, z, "andesite_wall[up=true]"); b.put(x, P + 2, z, "water_cauldron[level=2]")


# ====================================================================== CHURCHYARD + LANDSCAPE
# churchyard wall with coping, gates; gravel paths; graveyard; yews; lamps; benches
CY0, CY1, CYZ0, CYZ1 = 4, 158, 16, 104
for x, z in b.outer_row(CY0, CY1, CYZ0, CYZ1):
    g = gy(x, z)
    gate = (x == CY0 and abs(z - CZ) <= 2) or (z == CYZ1 and abs(x - 70) <= 2)
    if gate:
        continue
    b.put(x, g + 1, z, STONE); b.put(x, g + 2, z, STONE)
    b.put(x, g + 3, z, "stone_brick_slab[type=bottom]")
for z in (CZ - 3, CZ + 3):                                  # gate piers with lanterns
    for y in range(gy(CY0, z) + 1, gy(CY0, z) + 5):
        b.put(CY0, y, z, TRIM)
    b.put(CY0, gy(CY0, z) + 5, z, "lantern[hanging=false]")
GRAVEL = Mix({"gravel": 4, "cobblestone": 1, "andesite": 1, "coarse_dirt": 1}, seed=8)
for x in range(CY0, TX0 - 6):
    for z in range(CZ - 2, CZ + 3):
        b.put(x, gy(x, z), z, GRAVEL)
for x in range(TX0 - 6, TX0):
    for z in range(CZ - 3, CZ + 4):
        b.put(x, P, z, "stone_bricks" if (x + z) % 2 else "polished_andesite")
for x in range(TX0 - 6, AC + 13):                            # path round the church
    for z in (TRN - 5, TRS + 5):
        for dz in (-1, 0, 1):
            if b.get(x, P, z + dz) == "grass_block[snowy=false]":
                b.put(x, P, z + dz, GRAVEL)
for z in range(TRS + 4, CYZ1 + 1):
    for x in range(68, 73):
        b.put(x, gy(x, z), z, GRAVEL)
# graveyard north-east: rows of headstones and crosses, little flower posies
for x in range(116, 154, 3):
    for z in range(20, 36, 4):
        if rng.random() < 0.85:
            g = gy(x, z)
            kind = rng.random()
            if kind < 0.45:
                b.put(x, g + 1, z, "stone_brick_wall[up=true]"); b.put(x, g + 2, z, "stone_brick_slab[type=bottom]")
            elif kind < 0.75:
                b.put(x, g + 1, z, "chiseled_stone_bricks")
            else:
                b.put(x, g + 1, z, "andesite_wall[up=true]"); b.put(x, g + 2, z, "andesite_wall[up=true]")
            b.put(x, g, z + 1, "coarse_dirt"); b.put(x, g, z + 2, "podzol[snowy=false]")
            if rng.random() < 0.3:
                b.put(x, g + 1, z + 1, rng.choice(["poppy", "oxeye_daisy", "lily_of_the_valley", "cornflower"]))


def yew(x, z):
    g = gy(x, z)
    for y in range(g + 1, g + 3):
        b.put(x, y, z, "spruce_log[axis=y]")
    for dx in range(-2, 3):
        for dz in range(-2, 3):
            for dy in range(0, 5):
                if math.sqrt(dx * dx + dz * dz + ((dy - 2) * 0.9) ** 2) <= 2.4 and b.get(x + dx, g + 2 + dy, z + dz) is None:
                    b.put(x + dx, g + 2 + dy, z + dz, "spruce_leaves[distance=1,persistent=true,waterlogged=false]")


for x, z in ((10, 50), (10, 70), (112, 24), (150, 40), (60, 96), (84, 96), (150, 90), (14, 96), (30, 22)):
    yew(x, z)
for x in range(TX0 - 4, CY0, -6):
    for z in (CZ - 4, CZ + 4):
        g = gy(x, z)
        b.put(x, g + 1, z, "dark_oak_fence"); b.put(x, g + 2, z, "dark_oak_fence"); b.put(x, g + 3, z, "lantern[hanging=false]")
for x in (40, 60, 80):
    for dx in range(2):
        b.put(x + dx, P + 1, TRS + 7, "spruce_stairs[facing=south,half=bottom,shape=straight]")
    b.put(x - 1, P + 1, TRS + 7, "spruce_trapdoor[facing=west,half=bottom,open=true]")
    b.put(x + 2, P + 1, TRS + 7, "spruce_trapdoor[facing=east,half=bottom,open=true]")

# road down the valley to a stone bridge over the river
for i in range(0, 60):
    x = 70 + int(6 * math.sin(i / 9))
    z = CYZ1 + 1 + i
    if z >= Z:
        break
    for dx in range(-2, 3):
        g = gy(x + dx, z)
        cur = b.get(x + dx, g, z) or ""
        if "water" not in cur:
            b.put(x + dx, g, z, GRAVEL if abs(dx) < 2 else "coarse_dirt")
BRZ = int(150 + 7 * math.sin(70 / 27.0) + 3 * math.sin(70 / 11.0 + 1.3))
for z in range(BRZ - 9, BRZ + 10):
    t = (z - BRZ) / 9
    deck = WL + 4 + int(round(2 * (1 - t * t)))
    for x in range(67, 74):
        edge = x in (67, 73)
        b.put(x, deck, z, STONE if edge else "cobblestone")
        if edge:
            b.put(x, deck + 1, z, "cobblestone_wall[up=true]")
        # arch underneath: solid spandrels, open arch over the water
        for y in range(WL - 2, deck):
            arch_r = math.hypot((z - BRZ) / 1.0, (y - (WL - 2)) * 1.0)
            if arch_r > 6.5 or abs(z - BRZ) > 6:
                b.put(x, y, z, STONE)

# forests: species by height and slope, undergrowth and leaf litter; kept off the churchyard and roads
for _ in range(1100):
    x, z = rng.randrange(X), rng.randrange(Z)
    if CY0 - 3 <= x <= CY1 + 3 and CYZ0 - 3 <= z <= CYZ1 + 3:
        continue
    if abs(x - 70) <= 4 and z > CYZ1:
        continue
    g = gy(x, z)
    if slope[x, z] >= 3 or dr[x, z] < 7 or g <= WL + 1:
        continue
    dens = n2[x, z]
    if rng.random() > dens * 1.4 - 0.25:
        continue
    kind = "spruce" if g > P + 14 and rng.random() < 0.6 else rng.choice(["oak", "oak", "oak", "birch", "birch", "dark_oak"])
    clear = all(b.get(x + dx, gy(x + dx, z + dz) + 1, z + dz) is None for dx in (-1, 0, 1) for dz in (-1, 0, 1))
    if clear:
        b.tree(x, z, kind=kind)
        for _ in range(6):
            lx, lz = x + rng.randint(-3, 3), z + rng.randint(-3, 3)
            if 0 <= lx < X and 0 <= lz < Z and (b.get(lx, gy(lx, lz), lz) or "").startswith("grass"):
                b.put(lx, gy(lx, lz), lz, rng.choice(["podzol[snowy=false]", "coarse_dirt", "rooted_dirt", "moss_block"]))
for _ in range(9000):
    x, z = rng.randrange(X), rng.randrange(Z)
    g = gy(x, z)
    if b.get(x, g + 1, z) is None and (b.get(x, g, z) or "").startswith(("grass", "podzol", "moss")):
        rr_ = rng.random()
        if CY0 <= x <= CY1 and CYZ0 <= z <= CYZ1 and rr_ < 0.7:
            continue
        b.put(x, g + 1, z, "short_grass" if rr_ < 0.62 else "fern" if rr_ < 0.74 else
              rng.choice(["dandelion", "poppy", "oxeye_daisy", "cornflower", "azure_bluet", "allium"]) if rr_ < 0.82
              else "sweet_berry_bush[age=2]" if rr_ < 0.86 else "oak_leaves[distance=1,persistent=true,waterlogged=false]")
# boulders on rocky slopes
for _ in range(140):
    x, z = rng.randrange(2, X - 2), rng.randrange(2, Z - 2)
    if slope[x, z] >= 2 and not (CY0 <= x <= CY1 and CYZ0 <= z <= CYZ1):
        g = gy(x, z)
        for dx in range(-1, 2):
            for dz in range(-1, 2):
                for dy in range(0, 2):
                    if rng.random() < 0.6 - dy * 0.25:
                        b.put(x + dx, g + 1 + dy, z + dz, rng.choice(["andesite", "stone", "cobblestone", "mossy_cobblestone", "tuff"]))
# reeds and lily pads along the river
for _ in range(500):
    x, z = rng.randrange(X), rng.randrange(Z)
    if 5 <= dr[x, z] < 8 and b.get(x, gy(x, z) + 1, z) is None and gy(x, z) <= WL + 1:
        b.put(x, gy(x, z) + 1, z, rng.choice(["short_grass", "fern", "sugar_cane[age=0]"]))
    elif dr[x, z] < 4 and b.get(x, WL + 1, z) is None and rng.random() < 0.15:
        b.put(x, WL + 1, z, "lily_pad")


def main():
    n = b.save(OUT / "st_nikolai")
    print(f"{n:,} blocks, {len(b.palette)} block states, {X}x{Y}x{Z}; spire top y={SPIRE_TOP} (P={P}) -> {OUT}")


if __name__ == "__main__":
    main()
