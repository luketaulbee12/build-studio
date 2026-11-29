"""A hand-designed gothic castle, written directly as code (no picture, no 3D model): a reference for what
deliberate, builder-style Minecraft geometry looks like, and a test of how far "write the build as a program"
gets.

Parts: moat + drawbridge, curtain wall (battered plinth, machicolations, crenellations, ivy), four round corner
towers with steep conical roofs, a twin-towered gatehouse with a pointed arch and portcullis, a buttressed great
hall with lancet windows, rose windows and a steep slate roof with a fleche, and a tall bell tower with corner
turrets and a spire. Walls mix stone bricks with cracked/mossy/cobble/andesite, mossier near the ground.

Output (out/castle/): gothic_castle.schem (Sponge v2, paste with WorldEdit / Litematica / Axiom),
gothic_castle.npz (corpus format), and renders from several angles.
Run: python scripts/demo_castle.py
"""
import gzip
import math
import random
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "castle"
rng = random.Random(7)

X, Y, Z = 92, 72, 96
grid = np.full((X, Y, Z), -1, np.int32)
palette, index = [], {}


def sid(state):
    if not state.startswith("minecraft:"):
        state = "minecraft:" + state
    if state not in index:
        index[state] = len(palette)
        palette.append(state)
    return index[state]


def put(x, y, z, state):
    if 0 <= x < X and 0 <= y < Y and 0 <= z < Z:
        grid[x, y, z] = -1 if state is None else sid(state)


def get(x, y, z):
    if 0 <= x < X and 0 <= y < Y and 0 <= z < Z and grid[x, y, z] >= 0:
        return palette[grid[x, y, z]]
    return None


def box(x0, x1, y0, y1, z0, z1, state):
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            for z in range(z0, z1 + 1):
                put(x, y, z, state() if callable(state) else state)


# ---------------------------------------------------------------------------------------- materials

def stone(y=10):
    """Weathered wall stone: mostly stone bricks, mossier and rougher near the ground."""
    r = rng.random()
    moss = 0.16 if y < 5 else 0.07 if y < 10 else 0.03
    if r < moss:
        return rng.choice(["mossy_stone_bricks", "mossy_cobblestone"])
    r -= moss
    if r < 0.09:
        return "cracked_stone_bricks"
    if r < 0.15:
        return "cobblestone" if y < 8 else "andesite"
    if r < 0.19:
        return "tuff_bricks"
    return "stone_bricks"


def base_stone():
    return rng.choice(["cobbled_deepslate", "cobbled_deepslate", "polished_deepslate", "deepslate_bricks"])


def stairs(mat, facing, half="bottom"):
    return f"{mat}_stairs[facing={facing},half={half},shape=straight]"


def toward(x, z, cx, cz):
    dx, dz = cx - x, cz - z
    if abs(dx) >= abs(dz):
        return "east" if dx > 0 else "west"
    return "south" if dz > 0 else "north"


def away(x, z, cx, cz):
    return {"east": "west", "west": "east", "north": "south", "south": "north"}[toward(x, z, cx, cz)]


OPP = {"east": "west", "west": "east", "north": "south", "south": "north"}


def pane(axis, kind="gray_stained_glass_pane"):
    """Glass pane joined along a wall running along x ('x') or z ('z')."""
    return f"{kind}[east=true,west=true]" if axis == "x" else f"{kind}[north=true,south=true]"


# ---------------------------------------------------------------------------------------- ground + moat
GROUND = 0
for x in range(X):
    for z in range(Z):
        put(x, GROUND, z, "grass_block[snowy=false]")
# curtain wall outer box (with plinth) and the moat around it
CX0, CX1, CZ0, CZ1 = 16, 75, 18, 73          # curtain wall outer faces
MOAT = (CX0 - 8, CX1 + 8, CZ0 - 8, CZ1 + 12)
for x in range(X):
    for z in range(Z):
        out = max(CX0 - 4 - x, x - CX1 - 4, CZ0 - 4 - z, z - CZ1 - 8, 0)
        inside_moat = MOAT[0] <= x <= MOAT[1] and MOAT[2] <= z <= MOAT[3]
        if inside_moat and out > 0:
            put(x, GROUND, z, "water[level=0]")
# moat banks: a stone lip on the inner edge
for x in range(MOAT[0], MOAT[1] + 1):
    for z in range(MOAT[2], MOAT[3] + 1):
        if get(x, GROUND, z) == "minecraft:grass_block[snowy=false]":
            if any(get(x + dx, GROUND, z + dz) == "minecraft:water[level=0]" for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                put(x, GROUND, z, rng.choice(["mossy_cobblestone", "cobblestone", "stone"]))

# ---------------------------------------------------------------------------------------- curtain wall
WALL_TOP = 13  # walkway level


def curtain_segment(x0, x1, z0, z1, outward):
    """Wall from (x0,z0) to (x1,z1), 3 thick, outer face toward `outward` (n/s/e/w)."""
    box(x0, x1, 1, WALL_TOP, z0, z1, lambda: None)
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            for y in range(1, WALL_TOP + 1):
                put(x, y, z, base_stone() if y <= 2 else stone(y))
    ox, oz = {"south": (0, 1), "north": (0, -1), "east": (1, 0), "west": (-1, 0)}[outward]
    face = [(x, z) for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)
            if get(x + ox, 5, z + oz) is None]
    for x, z in face:
        px, pz = x + ox, z + oz
        # battered plinth + sloped top
        for y in range(1, 4):
            put(px, y, pz, base_stone())
        put(px, 4, pz, stairs("cobbled_deepslate", OPP[outward]))
        # machicolations: corbels carrying a projecting parapet
        put(px, WALL_TOP - 1, pz, stairs("stone_brick", OPP[outward], "top"))
        put(px, WALL_TOP, pz, stone(WALL_TOP))
        put(px, WALL_TOP + 1, pz, stone(WALL_TOP))
        if (x + z) % 2 == 0:
            put(px, WALL_TOP + 2, pz, stone(WALL_TOP))
            put(px, WALL_TOP + 3, pz, "stone_brick_slab[type=bottom]")
    # inner edge: a low wall along the walkway
    ix, iz = -ox, -oz
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            if get(x + ix, 5, z + iz) is None and 0 <= x + ix < X and 0 <= z + iz < Z:
                put(x, WALL_TOP + 1, z, "stone_brick_wall[up=true]")


curtain_segment(CX0 + 1, CX1 - 1, CZ1 - 3, CZ1 - 1, "south")
curtain_segment(CX0 + 1, CX1 - 1, CZ0 + 1, CZ0 + 3, "north")
curtain_segment(CX0 + 1, CX0 + 3, CZ0 + 1, CZ1 - 1, "west")
curtain_segment(CX1 - 3, CX1 - 1, CZ0 + 1, CZ1 - 1, "east")
# walkway floor
for x in range(X):
    for z in range(Z):
        if get(x, WALL_TOP, z) and not get(x, WALL_TOP + 1, z) and grid[x, 5, z] >= 0:
            pass


# ---------------------------------------------------------------------------------------- cones / spires

def cone(cx, cz, y0, r0, mat="deepslate_tile", step=2, tip=4, square=False):
    """Steep conical (or square pyramid) roof: radius shrinks by one every `step` layers."""
    y = y0
    r = r0
    while r >= 0:
        for k in range(step):
            for x in range(int(cx - r - 1), int(cx + r + 2)):
                for z in range(int(cz - r - 1), int(cz + r + 2)):
                    d = max(abs(x - cx), abs(z - cz)) if square else math.hypot(x - cx, z - cz)
                    if d <= r + 0.5:
                        last = k == step - 1 and d > r - 0.5
                        put(x, y, z, stairs(mat, toward(x, z, cx, cz)) if last and r > 0 else f"{mat}s")
            y += 1
        r -= 1
    for k in range(tip):
        put(int(round(cx)), y + k, int(round(cz)), "dark_oak_fence")
    put(int(round(cx)), y + tip, int(round(cz)), "lightning_rod[facing=up]")
    return y + tip


# ---------------------------------------------------------------------------------------- round towers

def round_tower(cx, cz, r, top):
    for y in range(1, top + 1):
        for x in range(int(cx - r - 2), int(cx + r + 3)):
            for z in range(int(cz - r - 2), int(cz + r + 3)):
                d = math.hypot(x - cx, z - cz)
                if d <= r + 0.5:
                    if d > r - 1.7 or y in (1, top):
                        put(x, y, z, base_stone() if y <= 2 else stone(y))
                    else:
                        put(x, y, z, None if y > 1 else "spruce_planks")
                elif y <= 3 and d <= r + 1.5:
                    put(x, y, z, base_stone())
                elif y == 4 and d <= r + 1.5:
                    put(x, y, z, stairs("cobbled_deepslate", toward(x, z, cx, cz)))
    # arrow slits
    for level in (6, 14):
        for a in range(8):
            ang = a * math.pi / 4 + math.pi / 8
            sx, sz = int(round(cx + math.cos(ang) * r)), int(round(cz + math.sin(ang) * r))
            ix, iz = int(round(cx + math.cos(ang) * (r - 1))), int(round(cz + math.sin(ang) * (r - 1)))
            for y in range(level, level + 3):
                put(sx, y, sz, None)
                put(ix, y, iz, None)
    # corbelled crenellated top
    for x in range(int(cx - r - 3), int(cx + r + 4)):
        for z in range(int(cz - r - 3), int(cz + r + 4)):
            d = math.hypot(x - cx, z - cz)
            if r + 0.5 < d <= r + 1.5:
                put(x, top - 1, z, stairs("stone_brick", toward(x, z, cx, cz), "top"))
                put(x, top, z, stone(top))
                put(x, top + 1, z, stone(top))
                if (x * 3 + z) % 2 == 0:
                    put(x, top + 2, z, stone(top))
    cone(cx, cz, top + 1, r - 0.5, step=3, tip=3)


TR = 6
TOWER_TOP = 24
for cx, cz in ((CX0 + 2, CZ0 + 2), (CX1 - 2, CZ0 + 2), (CX0 + 2, CZ1 - 2), (CX1 - 2, CZ1 - 2)):
    round_tower(cx, cz, TR, TOWER_TOP)


# ---------------------------------------------------------------------------------------- gatehouse

def square_tower(x0, x1, z0, z1, top, roof=True):
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            edge = x in (x0, x1) or z in (z0, z1)
            for y in range(1, top + 1):
                if edge or y in (1, top) or y % 7 == 0:
                    put(x, y, z, base_stone() if y <= 2 else stone(y))
                else:
                    put(x, y, z, None)
    # corner quoins of lighter stone
    for x, z in ((x0, z0), (x0, z1), (x1, z0), (x1, z1)):
        for y in range(3, top + 1, 2):
            put(x, y, z, "polished_andesite")
    # corbels + crenellations
    for x in range(x0 - 1, x1 + 2):
        for z in range(z0 - 1, z1 + 2):
            if x in (x0 - 1, x1 + 1) or z in (z0 - 1, z1 + 1):
                cxm, czm = (x0 + x1) / 2, (z0 + z1) / 2
                put(x, top - 1, z, stairs("stone_brick", toward(x, z, cxm, czm), "top"))
                put(x, top, z, stone(top))
                put(x, top + 1, z, stone(top))
                if (x + z) % 2 == 0:
                    put(x, top + 2, z, stone(top))
    if roof:
        cone((x0 + x1) / 2, (z0 + z1) / 2, top + 1, (x1 - x0) / 2 - 0.5, step=3, tip=3, square=True)


GX = (CX0 + CX1) // 2  # gate centre x
GT = 21
square_tower(GX - 11, GX - 4, CZ1 - 6, CZ1 + 3, GT)
square_tower(GX + 4, GX + 11, CZ1 - 6, CZ1 + 3, GT)
# gate block between the towers
box(GX - 3, GX + 3, 1, GT - 4, CZ1 - 6, CZ1 + 2, lambda: stone(10))
for x in range(GX - 4, GX + 5):
    put(x, GT - 4, CZ1 + 3, stairs("stone_brick", "north", "top"))
    put(x, GT - 3, CZ1 + 3, stone(GT))
    if x % 2 == 0:
        put(x, GT - 2, CZ1 + 3, stone(GT))
# pointed arch passage through gate + curtain
for z in range(CZ1 - 7, CZ1 + 4):
    for x in range(GX - 2, GX + 3):
        for y in range(1, 8):
            put(x, y, z, None)
    for x in range(GX - 1, GX + 2):
        put(x, 8, z, None)
    put(GX, 9, z, None)
    for x in range(GX - 2, GX + 3):
        put(x, 0, z, rng.choice(["cobblestone", "stone_bricks", "gravel"]))
# arch voussoirs on the outer face
for x, y in [(GX - 3, 7), (GX - 3, 8), (GX - 2, 8), (GX - 2, 9), (GX - 1, 9), (GX - 1, 10), (GX, 10),
             (GX + 1, 9), (GX + 1, 10), (GX + 2, 8), (GX + 2, 9), (GX + 3, 7), (GX + 3, 8)]:
    put(x, y, CZ1 + 3, "polished_andesite")
# half-raised portcullis
for x in range(GX - 2, GX + 3):
    for y in range(4, 9):
        if get(x, y, CZ1 + 1) is None:
            put(x, y, CZ1 + 1, "iron_bars[east=true,west=true]")
# drawbridge over the moat, and lanterns
for z in range(CZ1 + 4, MOAT[3] + 2):
    for x in range(GX - 2, GX + 3):
        put(x, 1 if get(x, 0, z) == "minecraft:water[level=0]" else 0, z,
            "spruce_planks" if x not in (GX - 2, GX + 2) else "stripped_spruce_log[axis=z]")
for x in (GX - 3, GX + 3):
    put(x, 11, CZ1 + 4, "lantern[hanging=false]")

# ---------------------------------------------------------------------------------------- great hall
HX0, HX1, HZ0, HZ1 = 26, 65, 27, 44    # hall walls (outer)
HT = 22                               # eaves height


def lancet(axis, fixed, a0, y0, y1, w=3):
    """Pointed window: w wide (along the wall), from y0 to y1, glazed with leaded panes."""
    c = a0 + w // 2
    for a in range(a0, a0 + w):
        for y in range(y0, y1 + 1):
            pos = (a, y, fixed) if axis == "x" else (fixed, y, a)
            put(*pos, pane(axis, "gray_stained_glass_pane" if (a + y) % 4 else "black_stained_glass_pane"))
    for k, y in enumerate((y1 + 1, y1 + 2)):
        for a in range(c - (w // 2 - k), c + (w // 2 - k) + 1):
            if k == 0 or a == c:
                pos = (a, y, fixed) if axis == "x" else (fixed, y, a)
                put(*pos, pane(axis))
    # sill and hood mould
    for a in range(a0 - 1, a0 + w + 1):
        pos = (a, y0 - 1, fixed) if axis == "x" else (fixed, y0 - 1, a)
        put(*pos, "polished_andesite")


# walls
for x in range(HX0, HX1 + 1):
    for z in range(HZ0, HZ1 + 1):
        edge = x in (HX0, HX0 + 1, HX1 - 1, HX1) or z in (HZ0, HZ0 + 1, HZ1 - 1, HZ1)
        for y in range(1, HT + 1):
            if edge:
                put(x, y, z, base_stone() if y <= 2 else stone(y))
            elif y == 1:
                put(x, y, z, "dark_oak_planks")
            else:
                put(x, y, z, None)
# string course at the base of the windows
for x in range(HX0 - 1, HX1 + 2):
    for z in (HZ0 - 1, HZ1 + 1):
        put(x, 5, z, "polished_andesite")
# buttresses and lancets along both long walls
for i, bx in enumerate(range(HX0 + 2, HX1, 6)):
    for z_out, dz, facing in ((HZ0, -1, "south"), (HZ1, 1, "north")):
        for x in (bx, bx + 1):
            for d in (1, 2):
                h = HT - 6 if d == 2 else HT - 2
                for y in range(1, h + 1):
                    put(x, y, z_out + dz * d, base_stone() if y <= 2 else stone(y))
                put(x, h + 1, z_out + dz * d, stairs("stone_brick", facing))
            # pinnacle on the buttress
            for y in range(HT + 1, HT + 4):
                put(x, y, z_out + dz, "stone_brick_wall[up=true]")
            put(x, HT + 4, z_out + dz, "lightning_rod[facing=up]")
        if bx + 5 < HX1 - 1:
            lancet("x", z_out, bx + 2, 7, 16)
            lancet("x", HZ0, bx + 2, 7, 16)
# main door: pointed doorway in the south wall
DX = GX
for x in range(DX - 2, DX + 3):
    for y in range(1, 7):
        for z in (HZ1, HZ1 - 1):
            put(x, y, z, None)
for z in (HZ1, HZ1 - 1):
    for x in range(DX - 1, DX + 2):
        put(x, 7, z, None)
    put(DX, 8, z, None)
for x in range(DX - 2, DX + 3):
    put(x, 1, HZ1, "dark_oak_planks")
    put(x, 0, HZ1 + 1, "stone_bricks")
for x in (DX - 2, DX + 2):
    for y in range(2, 6):
        put(x, y, HZ1, f"dark_oak_door[facing=south,half={'lower' if y < 3 else 'upper'},hinge=left,open=false,powered=false]"
            if y < 4 else "dark_oak_planks")

# steep slate roof: ridge along x, two blocks up per block in
RISE = 2
half_w = (HZ1 - HZ0) // 2 + 1
for k in range(half_w + 1):
    y0 = HT + 1 + RISE * k
    for x in range(HX0 - 1, HX1 + 2):
        for z, facing in ((HZ0 - 1 + k, "south"), (HZ1 + 1 - k, "north")):
            if z > (HZ0 + HZ1) / 2 + 0.5 and facing == "south" or z < (HZ0 + HZ1) / 2 - 0.5 and facing == "north":
                continue
            put(x, y0, z, "deepslate_tiles")
            put(x, y0 + 1, z, stairs("deepslate_tile", facing))
            # gable end walls follow the roof
            if x in (HX0, HX0 + 1, HX1 - 1, HX1):
                for y in range(HT + 1, y0):
                    put(x, y, z, stone(y))
RIDGE_Y = HT + 1 + RISE * half_w + 1
for x in range(HX0 - 1, HX1 + 2):
    put(x, RIDGE_Y, (HZ0 + HZ1) // 2, "deepslate_tile_slab[type=bottom]")
    put(x, RIDGE_Y, (HZ0 + HZ1) // 2 + 1, "deepslate_tile_slab[type=bottom]")
# gable copings
for x, outward in ((HX0 - 1, "east"), (HX1 + 1, "west")):
    pass


def rose(xw, axis_out):
    """Rose window on a gable wall at x = xw (wall plane is constant x)."""
    cy, cz = HT + 6, (HZ0 + HZ1) / 2 + 0.5
    for z in range(HZ0 + 2, HZ1 - 1):
        for y in range(HT - 2, HT + 14):
            d = math.hypot(z - cz, y - cy)
            if d <= 4.6:
                ang = math.atan2(y - cy, z - cz)
                spoke = min(abs((ang / (math.pi / 4)) - round(ang / (math.pi / 4))), 1) < 0.13 and d > 1.3
                ring = 1.6 < d < 2.3 or d > 4.0
                put(xw, y, z, "polished_andesite" if (spoke or ring) else
                    pane("z", "orange_stained_glass_pane" if d < 1.4 else "light_blue_stained_glass_pane"
                         if int(d * 3 + ang * 2) % 3 else "purple_stained_glass_pane"))


rose(HX1, "east")
rose(HX0, "west")
# fleche: slender spire on the ridge
FX, FZ = (HX0 + HX1) // 2 + 6, (HZ0 + HZ1) // 2
box(FX - 1, FX + 2, RIDGE_Y - 2, RIDGE_Y + 5, FZ - 1, FZ + 2, "dark_oak_planks")
for y in range(RIDGE_Y + 1, RIDGE_Y + 5):
    for x, z in ((FX - 1, FZ), (FX + 2, FZ + 1)):
        put(x, y, z, pane("z", "black_stained_glass_pane"))
cone(FX + 0.5, FZ + 0.5, RIDGE_Y + 6, 2, step=4, tip=3, square=True)

# ---------------------------------------------------------------------------------------- bell tower
BX0, BX1, BZ0, BZ1 = 18, 28, 26, 36
BT = 44
for x in range(BX0, BX1 + 1):
    for z in range(BZ0, BZ1 + 1):
        edge = x in (BX0, BX0 + 1, BX1 - 1, BX1) or z in (BZ0, BZ0 + 1, BZ1 - 1, BZ1)
        for y in range(1, BT + 1):
            if edge or y % 9 == 0:
                put(x, y, z, base_stone() if y <= 2 else stone(y))
            else:
                put(x, y, z, None)
# clasping corner buttresses, stepping back as they rise
for x0, z0, sx, sz in ((BX0, BZ0, -1, -1), (BX1, BZ0, 1, -1), (BX0, BZ1, -1, 1), (BX1, BZ1, 1, 1)):
    for y in range(1, BT - 3):
        depth = 2 if y < 18 else 1
        for d in range(1, depth + 1):
            put(x0 + sx * d, y, z0, stone(y))
            put(x0, y, z0 + sz * d, stone(y))
            put(x0 + sx * d, y, z0 + sz, stone(y))
            put(x0 + sx, y, z0 + sz * d, stone(y))
# windows: lancets on every face at two levels, louvred belfry openings at the top
for y0, y1 in ((10, 15), (22, 28)):
    lancet("x", BZ0, BX0 + 4, y0, y1)
    lancet("x", BZ1, BX0 + 4, y0, y1)
    lancet("z", BX0, BZ0 + 4, y0, y1)
    lancet("z", BX1, BZ0 + 4, y0, y1)
for y in range(33, 41):
    for a in range(BX0 + 3, BX1 - 2):
        put(a, y, BZ0, "spruce_trapdoor[facing=north,half=bottom,open=true]" if y % 2 else None)
        put(a, y, BZ1, "spruce_trapdoor[facing=south,half=bottom,open=true]" if y % 2 else None)
    for a in range(BZ0 + 3, BZ1 - 2):
        put(BX0, y, a, "spruce_trapdoor[facing=west,half=bottom,open=true]" if y % 2 else None)
        put(BX1, y, a, "spruce_trapdoor[facing=east,half=bottom,open=true]" if y % 2 else None)
put((BX0 + BX1) // 2, 38, (BZ0 + BZ1) // 2, "bell[attachment=ceiling,facing=north]")
for x in range((BX0 + BX1) // 2 - 1, (BX0 + BX1) // 2 + 2):
    put(x, 39, (BZ0 + BZ1) // 2, "dark_oak_planks")
# parapet with corbels
for x in range(BX0 - 1, BX1 + 2):
    for z in range(BZ0 - 1, BZ1 + 2):
        if x in (BX0 - 1, BX1 + 1) or z in (BZ0 - 1, BZ1 + 1):
            put(x, BT - 1, z, stairs("stone_brick", toward(x, z, (BX0 + BX1) / 2, (BZ0 + BZ1) / 2), "top"))
            put(x, BT, z, stone(BT))
            put(x, BT + 1, z, "stone_brick_wall[up=true]" if (x + z) % 2 else stone(BT))
# corner turrets and the central spire
for tx, tz in ((BX0, BZ0), (BX1, BZ0), (BX0, BZ1), (BX1, BZ1)):
    box(tx - 1, tx + 1, BT + 1, BT + 4, tz - 1, tz + 1, lambda: stone(BT))
    cone(tx, tz, BT + 5, 1, step=3, tip=2, square=True)
cone((BX0 + BX1) / 2, (BZ0 + BZ1) / 2, BT + 1, (BX1 - BX0) / 2 - 1.5, step=3, tip=4, square=True)

# ---------------------------------------------------------------------------------------- courtyard
for z in range(HZ1 + 2, CZ1 - 6):
    for x in range(GX - 2, GX + 3):
        put(x, 0, z, rng.choice(["cobblestone", "gravel", "stone_bricks", "cobblestone", "andesite"]))
# well
WX, WZ = GX + 12, (HZ1 + CZ1) // 2
for dx in range(-1, 2):
    for dz in range(-1, 2):
        put(WX + dx, 1, WZ + dz, "cobblestone" if (dx or dz) else "water[level=0]")
for dx, dz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
    put(WX + dx, 2, WZ + dz, "oak_fence")
    put(WX + dx, 3, WZ + dz, "oak_fence")
box(WX - 1, WX + 1, 4, 4, WZ - 1, WZ + 1, "spruce_slab[type=bottom]")
# trees
for tx, tz in ((CX0 + 12, CZ1 - 12), (CX1 - 13, CZ1 - 11), (CX1 - 10, HZ1 + 4)):
    h = rng.randint(5, 7)
    for y in range(1, h + 1):
        put(tx, y, tz, "oak_log[axis=y]")
    for x in range(tx - 3, tx + 4):
        for z in range(tz - 3, tz + 4):
            for y in range(h - 2, h + 3):
                if math.hypot(x - tx, (y - h) * 1.3, z - tz) <= 3.2 and get(x, y, z) is None and rng.random() < 0.88:
                    put(x, y, z, "oak_leaves[distance=1,persistent=true,waterlogged=false]")
# barrels, hay and lanterns along the inner walls
for i in range(10):
    x, z = rng.randint(CX0 + 9, CX1 - 9), CZ0 + 5
    if get(x, 1, z) is None:
        put(x, 1, z, rng.choice(["barrel[facing=up,open=false]", "hay_block[axis=y]"]))
for x in range(CX0 + 8, CX1 - 7, 8):
    put(x, WALL_TOP + 2, CZ1 - 3, "lantern[hanging=false]")

# ---------------------------------------------------------------------------------------- ivy
for _ in range(14):
    x = rng.randint(CX0, CX1)
    z = rng.choice([CZ1 + 1, CZ0 - 1])
    side = "north" if z > CZ0 else "south"
    h = rng.randint(4, 11)
    for xx in range(x - rng.randint(1, 3), x + rng.randint(1, 3)):
        for y in range(2, 2 + h - abs(xx - x) * 2):
            if get(xx, y, z) is None and get(xx, y, z + (-1 if side == "north" else 1)):
                put(xx, y, z, f"vine[{side}=true,up=false,east=false,west=false,south=false,north=false]".replace(
                    f",{side}=false", "") if False else f"vine[east=false,north={str(side == 'north').lower()},"
                    f"south={str(side == 'south').lower()},up=false,west=false]")


# ---------------------------------------------------------------------------------------- export

def write_schem(path):
    """Sponge schematic v2 (WorldEdit / Litematica / Axiom paste it)."""
    pal = ["minecraft:air"] + palette
    data = bytearray()
    for y in range(Y):
        for z in range(Z):
            for x in range(X):
                v = grid[x, y, z] + 1
                while True:
                    b = v & 0x7F
                    v >>= 7
                    data.append(b | (0x80 if v else 0))
                    if not v:
                        break

    def s(t):
        b = t.encode()
        return struct.pack(">H", len(b)) + b
    body = b""
    body += b"\x03" + s("Version") + struct.pack(">i", 2)
    body += b"\x03" + s("DataVersion") + struct.pack(">i", 3955)  # 1.21.1
    body += b"\x02" + s("Width") + struct.pack(">h", X)
    body += b"\x02" + s("Height") + struct.pack(">h", Y)
    body += b"\x02" + s("Length") + struct.pack(">h", Z)
    body += b"\x0b" + s("Offset") + struct.pack(">i", 3) + struct.pack(">3i", 0, 0, 0)
    body += b"\x03" + s("PaletteMax") + struct.pack(">i", len(pal))
    p = b"".join(b"\x03" + s(n) + struct.pack(">i", i) for i, n in enumerate(pal)) + b"\x00"
    body += b"\x0a" + s("Palette") + p
    body += b"\x07" + s("BlockData") + struct.pack(">i", len(data)) + bytes(data)
    body += b"\x00"
    Path(path).write_bytes(gzip.compress(b"\x0a" + s("Schematic") + body))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "gothic_castle.npz", blocks=grid, palette=np.array(palette), source="demo_castle")
    write_schem(OUT / "gothic_castle.schem")
    n = int((grid >= 0).sum())
    print(f"{n:,} blocks, {len(palette)} block states, {X}x{Y}x{Z} -> {OUT}")
    # renders
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from render_pairs import Renderer, SKIES, ground, mesh
    from PIL import Image
    R = Renderer(768)
    solid, trans = mesh(grid, palette, R.blocks)
    g = ground(X, Z, 120, R.atlas)
    g = g.reshape(-1, 4, 8)
    cx_, cz_ = g[:, :, 0].mean(1), g[:, :, 2].mean(1)
    g = g[~((cx_ > 0) & (cx_ < X) & (cz_ > 0) & (cz_ < Z))].reshape(-1, 8)  # leave a hole where the castle's own ground is
    g[:, 1] += 1.0  # the castle sits on its own grass layer (y 0..1): raise the plane to meet it
    solid = np.concatenate([solid, g])
    centre = np.array([X / 2, 18, Z / 2])
    views = [("front", 200, 18, 50, 0.62), ("corner", 140, 24, 50, 0.6), ("back", 330, 22, 50, 0.62),
             ("aerial", 165, 50, 50, 0.62), ("gate", 180, 4, 62, 0.42)]
    radius = 0.5 * math.sqrt(X * X + Y * Y + Z * Z)
    tiles = []
    for name, az, el, fov, k in views:
        dist = radius / math.sin(math.radians(fov / 2)) * k
        d = np.array([math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el)),
                      math.cos(math.radians(el)) * math.cos(math.radians(az))])
        eye = centre + d * dist
        eye[1] = max(eye[1], 2.5)
        img = R.render(solid, trans, eye, centre, fov, dist * 2.5, *SKIES[0])
        img.save(OUT / f"castle_{name}.jpg", quality=92)
        tiles.append(img)
    sheet = Image.new("RGB", (768 * 2, 768 * 2), "white")
    for i, im in enumerate(tiles[:4]):
        sheet.paste(im, ((i % 2) * 768, (i // 2) * 768))
    sheet.save(OUT / "castle_sheet.jpg", quality=90)


if __name__ == "__main__":
    main()
