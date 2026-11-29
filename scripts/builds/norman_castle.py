"""Norman castle from the user's inspiration picture (a Rochester-style great keep behind a curtain wall).

SEEN in the picture (built to match):
  - great square keep, ~21 wide and ~34 tall to the parapet, four corner turrets rising a storey above it,
    flat pilaster strips on the faces, small slit/round-headed windows in regular storeys, crenellations
  - dark timber hoarding (covered wooden fighting gallery) high on the keep between the turrets
  - lower crenellated forebuilding on the keep's left side
  - thick crenellated curtain wall in front, 2-wide merlons, darker and rougher stone than the keep
  - square mural tower on the wall (right), with a string course and slits; flags on poles
  - a hall with a brown (spruce) pitched roof just inside the wall, left of the keep
  - wooded hill; ruined wall stubs going down the slope on the right; a big tree behind the keep
INVENTED (unseen, in the same style):
  - the rest of the bailey wall with corner and mural towers, and a twin-towered gatehouse on the far side
  - bailey buildings: kitchen with chimney, chapel with apse, stables + smithy lean-to, well, garden, carts
  - keep interior: Rochester-like cross wall, basement stores, entrance hall, double-height great hall with an
    arcade in the cross wall, chamber floor, spiral stair in a turret, lead roof inside the parapet;
    external stair up to the forebuilding
Run: python scripts/builds/norman_castle.py  -> out/norman_castle/
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from buildkit import Build, Mix, slab, stairs, toward, pane  # noqa: E402

OUT = ROOT / "out" / "norman_castle"
rng = random.Random(3)
X, Y, Z = 126, 76, 118
b = Build(X, Y, Z, seed=3)
P = 9  # bailey ground level (top of the plateau)

# ------------------------------------------------------------------ materials (vanilla reading of the picture)
# curtain wall: dark, rough, weathered; keep: lighter, more even ashlar
CURTAIN = Mix({"stone_bricks": 5, "cobblestone": 3, "andesite": 2, "cracked_stone_bricks": 2, "tuff": 1,
               "mossy_stone_bricks": 1}, low={"mossy_cobblestone": 2, "mossy_stone_bricks": 2, "cobblestone": 1},
              low_height=8, base_y=2, seed=1)
KEEP = Mix({"stone_bricks": 8, "cracked_stone_bricks": 1, "andesite": 1, "polished_andesite": 1,
            "tuff_bricks": 1}, low={"mossy_stone_bricks": 1, "cobblestone": 1}, low_height=6, base_y=P, seed=2)
DRESSED = "polished_andesite"          # quoins, string courses, arch trim
TIMBER = "dark_oak"
ROOFWOOD = "spruce"

# ------------------------------------------------------------------ terrain: a wooded hill with a flat bailey
WX0, WX1, WZ0, WZ1 = 14, 104, 14, 88    # curtain wall outer faces


def height(x, z):
    d = max(WX0 - x, x - WX1, WZ0 - z, z - WZ1, 0)
    n = 1.3 * math.sin(x * 0.21) * math.cos(z * 0.17) + 0.8 * math.sin((x + z) * 0.11)
    if d == 0:
        return P
    return max(2, P - 0.45 * d + n * min(1, d / 4))


b.terrain(height)
b.mark_terrain()

# ------------------------------------------------------------------ curtain wall
WALL_H = P + 10          # walkway level
THICK = 3


def curtain(x0, z0, x1, z1, outward, merlon_phase=0):
    cells = b.wall_run(x0, z0, x1, z1, WALL_H, THICK, CURTAIN, outward)
    ox, oz = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}[outward]
    # outer face row (ordered) for the parapet
    if z0 == z1:
        row = [(x, z0) for x in range(min(x0, x1), max(x0, x1) + 1)]
    else:
        row = [(x0, z) for z in range(min(z0, z1), max(z0, z1) + 1)]
    for x, z in row:
        b.put(x, WALL_H + 1, z, CURTAIN)
    b.crenellate(row, WALL_H + 2, CURTAIN, merlon=2, gap=2, height=2, slits=0.35, phase=merlon_phase)
    # inner edge: low parapet of walls, walkway of stone
    inner = [(x - ox * (THICK - 1), z - oz * (THICK - 1)) for x, z in row]
    for x, z in inner:
        b.put(x, WALL_H + 1, z, "cobblestone_wall[up=true]")
    # base batter on the outer face where the wall stands on the slope
    for x, z in row:
        px, pz = x + ox, z + oz
        g = b.gy(px, pz)
        for y in range(g, min(g + 3, WALL_H)):
            b.put(px, y, pz, CURTAIN)
        b.put(px, min(g + 3, WALL_H), pz, stairs("cobblestone", toward(px, pz, x, z)))
    # putlog holes / drainage holes along the face (small dark dots of real walls)
    for i, (x, z) in enumerate(row):
        if i % 7 == 3:
            b.put(x, WALL_H - 3, z, None)
    return row


south = curtain(WX0, WZ1, WX1, WZ1, "south")
north = curtain(WX0, WZ0, WX1, WZ0, "north")
west = curtain(WX0, WZ0, WX0, WZ1, "west")
east = curtain(WX1, WZ0, WX1, WZ1, "east")


def square_tower(x0, x1, z0, z1, top, mat=CURTAIN, floors=(), string_y=None, slits=True, door_side=None):
    """Hollow square tower from the ground to `top`, crenellated, with floors, string course and slits."""
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            g = b.gy(x, z)
            edge = x in (x0, x1) or z in (z0, z1)
            for y in range(min(g, P), top + 1):
                if edge or y <= P or y in floors:
                    b.put(x, y, z, mat)
                elif y > P:
                    b.put(x, y, z, None)
    for x, z in ((x0, z0), (x0, z1), (x1, z0), (x1, z1)):  # dressed quoins
        for y in range(P + 2, top + 1, 2):
            b.put(x, y, z, DRESSED)
    if string_y:
        for x in range(x0 - 1, x1 + 2):
            for z in range(z0 - 1, z1 + 2):
                if x in (x0 - 1, x1 + 1) or z in (z0 - 1, z1 + 1):
                    b.put(x, string_y, z, stairs("stone_brick", toward(x, z, (x0 + x1) / 2, (z0 + z1) / 2), "top"))
    row = b.outer_row(x0, x1, z0, z1)
    b.crenellate(row, top + 1, mat, merlon=2, gap=1, height=2, slits=0.3)
    b.box(x0 + 1, x1 - 1, top, top, z0 + 1, z1 - 1, slab("stone_brick"))
    if slits:
        for y in range(P + 4, top - 2, 6):
            for a in range(x0 + 2, x1 - 1, 3):
                b.slit(a, y, z0, 2, inward="south", depth=1)
                b.slit(a, y, z1, 2, inward="north", depth=1)
            for a in range(z0 + 2, z1 - 1, 3):
                b.slit(x0, y, a, 2, inward="east", depth=1)
                b.slit(x1, y, a, 2, inward="west", depth=1)
    return row


# mural tower on the south wall (right of the keep in the picture), projecting out past the wall
MT = (76, 86, WZ1 - 6, WZ1 + 4)
square_tower(MT[0], MT[1], MT[2], MT[3], P + 19, floors=(WALL_H, P + 15), string_y=P + 16)
b.clear(MT[0] + 4, MT[0] + 6, P + 9, P + 12, MT[3], MT[3])          # the dark doorway-like opening
b.clear(MT[0], MT[0], WALL_H + 1, WALL_H + 3, WZ1 - 1, WZ1 - 1)       # wall-walk doors through the tower
b.clear(MT[1], MT[1], WALL_H + 1, WALL_H + 3, WZ1 - 1, WZ1 - 1)
b.flag(MT[1] - 1, P + 22, MT[3] - 1, h=6, colour="red", axis="x")
# corner towers
square_tower(WX0 - 3, WX0 + 5, WZ1 - 5, WZ1 + 3, P + 14, floors=(WALL_H,))            # SW (left in picture)
square_tower(WX1 - 5, WX1 + 3, WZ1 - 5, WZ1 + 3, P + 14, floors=(WALL_H,))            # SE
square_tower(WX0 - 3, WX0 + 5, WZ0 - 3, WZ0 + 5, P + 14, floors=(WALL_H,))            # NW (unseen)
square_tower(WX1 - 5, WX1 + 3, WZ0 - 3, WZ0 + 5, P + 14, floors=(WALL_H,))            # NE (unseen)
square_tower(WX0 - 4, WX0 + 4, 46, 56, P + 15, floors=(WALL_H,))                       # west mural (unseen)
square_tower(WX1 - 4, WX1 + 4, 40, 50, P + 15, floors=(WALL_H,))                       # east mural (unseen)

# ------------------------------------------------------------------ gatehouse on the far (north) side - unseen
GX = 62
square_tower(GX - 9, GX - 3, WZ0 - 6, WZ0 + 5, P + 18, floors=(WALL_H, P + 14), string_y=P + 15)
square_tower(GX + 3, GX + 9, WZ0 - 6, WZ0 + 5, P + 18, floors=(WALL_H, P + 14), string_y=P + 15)
b.box(GX - 2, GX + 2, P + 1, P + 16, WZ0 - 6, WZ0 + 5, CURTAIN)              # block over the passage
b.crenellate([(x, WZ0 - 6) for x in range(GX - 2, GX + 3)], P + 17, CURTAIN, 2, 1, 2)
for z in range(WZ0 - 7, WZ0 + 6):                                         # passage
    b.clear(GX - 2, GX + 2, b.gy(GX, z) + 1 if z < WZ0 - 6 else P + 1, P + 5, z, z)
b.round_arch("x", WZ0 - 6, GX - 2, GX + 2, P + 1, P + 5, depth=12, inward="south", trim=DRESSED)
for x in range(GX - 2, GX + 3):
    for y in range(P + 4, P + 8):
        if b.get(x, y, WZ0 - 3) is None:
            b.put(x, y, WZ0 - 3, "iron_bars[east=true,west=true]")       # raised portcullis
# road down the hill from the gate
for z in range(0, WZ0 - 6):
    for x in range(GX - 2, GX + 3):
        b.put(x, b.gy(x, z), z, rng.choice(["dirt_path", "coarse_dirt", "gravel", "dirt_path"]))
b.flag(GX - 9, P + 21, WZ0 - 6, h=5, colour="red")

# ------------------------------------------------------------------ the great keep
KX0, KX1, KZ0, KZ1 = 34, 54, 50, 70     # 21 x 21; just behind the south wall, as in the picture
KTOP = P + 34                           # wall-walk / parapet base
TT = P + 40                             # corner turret tops
WT = 3                                  # wall thickness
FLOORS = {"basement": P + 1, "entrance": P + 10, "hall": P + 19, "chamber": P + 28, "roof": P + 33}
CROSS_X = (KX0 + KX1) // 2              # cross wall runs north-south

# plinth (battered base)
for x in range(KX0 - 1, KX1 + 2):
    for z in range(KZ0 - 1, KZ1 + 2):
        if x in (KX0 - 1, KX1 + 1) or z in (KZ0 - 1, KZ1 + 1):
            for y in range(P - 2, P + 2):
                b.put(x, y, z, KEEP)
            b.put(x, P + 2, z, stairs("stone_brick", toward(x, z, (KX0 + KX1) / 2, (KZ0 + KZ1) / 2)))
# walls, floors, cross wall
for x in range(KX0, KX1 + 1):
    for z in range(KZ0, KZ1 + 1):
        wall = min(x - KX0, KX1 - x, z - KZ0, KZ1 - z) < WT
        for y in range(P - 2, KTOP + 1):
            if wall or abs(x - CROSS_X) <= 0 and y < FLOORS["roof"]:
                b.put(x, y, z, KEEP)
            elif y in FLOORS.values() or y <= P:
                b.put(x, y, z, "spruce_planks" if y not in (P, FLOORS["roof"]) else
                      ("stone_bricks" if y == P else "smooth_stone"))
            else:
                b.put(x, y, z, None)
# corner turrets: 5x5, standing 1 proud of both faces, rising a storey above the parapet
TURRETS = [(KX0 - 1, KZ0 - 1), (KX1 - 3, KZ0 - 1), (KX0 - 1, KZ1 - 3), (KX1 - 3, KZ1 - 3)]
for tx, tz in TURRETS:
    for x in range(tx, tx + 5):
        for z in range(tz, tz + 5):
            edge = x in (tx, tx + 4) or z in (tz, tz + 4)
            for y in range(P - 2, TT + 1):
                if edge or y > KTOP:
                    b.put(x, y, z, KEEP if edge else None)
    for x, z in ((tx, tz), (tx + 4, tz), (tx, tz + 4), (tx + 4, tz + 4)):
        for y in range(P + 3, TT + 1, 3):
            b.put(x, y, z, DRESSED)
    b.crenellate(b.outer_row(tx, tx + 4, tz, tz + 4), TT + 1, KEEP, merlon=2, gap=1, height=2)
    b.box(tx + 1, tx + 3, TT, TT, tz + 1, tz + 3, slab("stone_brick"))
    for y in range(KTOP - 6, TT - 1, 5):                                   # turret slits
        b.slit(tx + 2, y, tz, 2, inward="south", depth=1)
        b.slit(tx + 2, y, tz + 4, 2, inward="north", depth=1)
        b.slit(tx, y, tz + 2, 2, inward="east", depth=1)
        b.slit(tx + 4, y, tz + 2, 2, inward="west", depth=1)
# pilaster strips in the middle of each face
cxm, czm = (KX0 + KX1) // 2, (KZ0 + KZ1) // 2
for y in range(P + 1, KTOP + 1):
    for d in (-1, 0, 1):
        b.put(cxm + d, y, KZ0 - 1, KEEP)
        b.put(cxm + d, y, KZ1 + 1, KEEP)
        b.put(KX0 - 1, y, czm + d, KEEP)
        b.put(KX1 + 1, y, czm + d, KEEP)
# parapet on the walls between the turrets
for row in ([(x, KZ0) for x in range(KX0 + 4, KX1 - 3)], [(x, KZ1) for x in range(KX0 + 4, KX1 - 3)],
            [(KX0, z) for z in range(KZ0 + 4, KZ1 - 3)], [(KX1, z) for z in range(KZ0 + 4, KZ1 - 3)]):
    b.crenellate(row, KTOP + 1, KEEP, merlon=2, gap=1, height=2)
# string courses marking the storeys
for y in (FLOORS["entrance"] - 1, FLOORS["hall"] - 1):
    for x in range(KX0 - 1, KX1 + 2):
        for z in (KZ0 - 1, KZ1 + 1):
            if b.get(x, y, z) is None:
                b.put(x, y, z, stairs("stone_brick", "south" if z == KZ0 - 1 else "north", "top"))
    for z in range(KZ0 - 1, KZ1 + 2):
        for x in (KX0 - 1, KX1 + 1):
            if b.get(x, y, z) is None:
                b.put(x, y, z, stairs("stone_brick", "east" if x == KX0 - 1 else "west", "top"))


# windows: slits low down, round-headed pairs at the hall, small windows at the chamber floor
def keep_windows(axis, face, inward, a_positions):
    for a in a_positions:
        for (y, h) in ((FLOORS["basement"] + 3, 2), (FLOORS["entrance"] + 3, 3), (FLOORS["chamber"] + 2, 2)):
            pos = (a, y, face) if axis == "x" else (face, y, a)
            b.slit(*pos, h=h, inward=inward, depth=WT)
        # hall: tall round-headed windows, splayed inside
        if axis == "x":
            b.round_arch("x", face, a - 1, a, FLOORS["hall"] + 2, FLOORS["hall"] + 5, depth=WT, inward=inward,
                         trim=DRESSED)
        else:
            b.round_arch("z", face, a - 1, a, FLOORS["hall"] + 2, FLOORS["hall"] + 5, depth=WT, inward=inward,
                         trim=DRESSED)


wins = [KX0 + 7, KX1 - 6]
keep_windows("x", KZ0 - 1 + 1, "south", wins)
keep_windows("x", KZ1, "north", wins)
keep_windows("z", KX0, "east", [KZ0 + 7, KZ1 - 6])
keep_windows("z", KX1, "west", [KZ0 + 7, KZ1 - 6])

# timber hoarding between the turrets on the two faces seen in the picture (south and east)
HY = KTOP - 2          # right under the battlements, as in the picture


def hoarding(axis, face_out, outward, a0, a1):
    ox, oz = {"south": (0, 1), "north": (0, -1), "east": (1, 0), "west": (-1, 0)}[outward]
    for a in range(a0, a1 + 1):
        for d in (1, 2):
            x, z = (a, face_out + oz * d) if axis == "x" else (face_out + ox * d, a)
            b.put(x, HY - 1, z, slab(TIMBER, "top"))
            for y in range(HY, HY + 3):
                b.put(x, y, z, f"{TIMBER}_planks" if d == 2 else None)
            b.put(x, HY + 3, z, stairs(ROOFWOOD, toward(x, z, (KX0 + KX1) / 2, (KZ0 + KZ1) / 2)) if d == 2
                  else f"{ROOFWOOD}_planks")
        # brackets every 3 blocks, slits in the boarding
        x, z = (a, face_out + oz) if axis == "x" else (face_out + ox, a)
        if a % 3 == 0:
            b.put(x, HY - 2, z, stairs(TIMBER, toward(x, z, (KX0 + KX1) / 2, (KZ0 + KZ1) / 2), "top"))
        x2, z2 = (a, face_out + oz * 2) if axis == "x" else (face_out + ox * 2, a)
        if a % 4 == 1:
            b.put(x2, HY + 1, z2, None)


hoarding("x", KZ1, "south", KX0 + 4, KX1 - 4)
hoarding("z", KX1, "east", KZ0 + 4, KZ1 - 4)
# low lead roof inside the parapet (seen as the dark mass at the top)
b.gable_roof(KX0 + WT, KX1 - WT, KZ0 + WT, KZ1 - WT, FLOORS["roof"] + 1, "deepslate_tile", along="x", overhang=0)
b.flag(KX0 + 1, TT + 3, KZ0 + 1, h=7, colour="red")

# ------------------------------------------------------------------ forebuilding (left of the keep) + stair
FX0, FX1, FZ0, FZ1 = KX0 - 11, KX0 - 1, KZ0 + 6, KZ1 - 2
for x in range(FX0, FX1 + 1):
    for z in range(FZ0, FZ1 + 1):
        edge = x in (FX0, FX1) or z in (FZ0, FZ1)
        for y in range(P - 2, P + 21):
            if edge or y in (P, FLOORS["entrance"], P + 20):
                b.put(x, y, z, KEEP)
            else:
                b.put(x, y, z, None)
b.crenellate(b.outer_row(FX0, FX1, FZ0, FZ1), P + 21, KEEP, merlon=2, gap=1, height=2)
for x, z in ((FX0, FZ0), (FX0, FZ1), (FX1, FZ1)):
    for y in range(P + 2, P + 21, 2):
        b.put(x, y, z, DRESSED)
for a in (FZ0 + 3, FZ1 - 3):
    b.slit(FX0, P + 13, a, 3, inward="east", depth=1)
b.slit(FX0 + 5, P + 13, FZ1, 3, inward="north", depth=1)
# entrance arch from the forebuilding into the keep at entrance level
b.round_arch("z", KX0 - 1, KZ0 + 11, KZ0 + 13, FLOORS["entrance"] + 1, FLOORS["entrance"] + 3, depth=WT + 2,
             inward="east", trim=None)
# external stair along the forebuilding's south side up to its door
for i in range(FLOORS["entrance"] - P):
    x = FX1 - 1 - i
    for z in (FZ1 + 1, FZ1 + 2, FZ1 + 3):
        for y in range(P, P + i + 1):
            b.put(x, y, z, KEEP)
        b.put(x, P + i + 1, z, stairs("stone_brick", "east"))
    b.put(x, P + i + 2, FZ1 + 3, "cobblestone_wall[up=true]")
b.round_arch("x", FZ1, FX0 + 2, FX0 + 3, FLOORS["entrance"] + 1, FLOORS["entrance"] + 3, depth=1, inward="north",
             trim=DRESSED)
b.box(FX0 + 1, FX0 + 4, FLOORS["entrance"], FLOORS["entrance"], FZ1 + 1, FZ1 + 3, KEEP)  # landing

# ------------------------------------------------------------------ keep interior (invented)
mid_z = (KZ0 + KZ1) // 2
# arcade in the cross wall at hall level: three round arches
for a0 in (KZ0 + 4, mid_z - 1, KZ1 - 6):
    b.round_arch("z", CROSS_X, a0, a0 + 2, FLOORS["hall"] + 1, FLOORS["hall"] + 5, depth=1, inward="east",
                 trim=DRESSED)
# doorways through the cross wall on other floors
for f in ("basement", "entrance", "chamber"):
    b.round_arch("z", CROSS_X, mid_z - 1, mid_z, FLOORS[f] + 1, FLOORS[f] + 2, depth=1, inward="east")
# the great hall floor (double height): open the chamber floor over the east half as a gallery
b.clear(CROSS_X + 1, KX1 - WT - 2, FLOORS["chamber"], FLOORS["chamber"], KZ0 + WT, KZ1 - WT)
for z in range(KZ0 + WT, KZ1 - WT + 1):
    b.put(KX1 - WT - 1, FLOORS["chamber"] + 1, z, "dark_oak_fence")
# hall furniture: long table, benches, fireplace, banners of wool, hanging lanterns
HY0 = FLOORS["hall"]
for x in range(CROSS_X + 3, KX1 - WT - 1):
    b.put(x, HY0 + 1, mid_z, "dark_oak_fence")
    b.put(x, HY0 + 2, mid_z, slab("spruce", "bottom"))
    for z in (mid_z - 1, mid_z + 1):
        b.put(x, HY0 + 1, z, stairs("spruce", "north" if z < mid_z else "south"))
    if x % 4 == 0:
        b.put(x, HY0 + 3, mid_z, "candle[candles=3,lit=true]")
fx = KX1 - WT
b.box(fx, fx, HY0 + 1, HY0 + 3, mid_z - 1, mid_z + 1, None)
b.put(fx, HY0 + 1, mid_z, "campfire[facing=west,lit=true,signal_fire=false]")
b.box(fx - 1, fx - 1, HY0 + 4, HY0 + 4, mid_z - 2, mid_z + 2, stairs("stone_brick", "east", "top"))
for z in range(KZ0 + WT + 2, KZ1 - WT - 1, 4):
    for k in range(3):
        b.put(KX1 - WT, HY0 + 6 - k, z, "red_wool" if k < 2 else "yellow_wool")
for x in range(CROSS_X + 4, KX1 - WT - 1, 5):
    for y in range(FLOORS["chamber"] - 2, FLOORS["chamber"]):
        b.put(x, y, mid_z, "chain[axis=y]")
    b.put(x, FLOORS["chamber"] - 3, mid_z, "lantern[hanging=true]")
# west half of the hall level: the lord's solar / chapel side, with a dais and throne
for x in range(KX0 + WT, CROSS_X):
    for z in range(KZ0 + WT, KZ0 + WT + 3):
        b.put(x, HY0 + 1, z, slab("polished_andesite", "bottom"))
b.put(KX0 + WT + 4, HY0 + 2, KZ0 + WT + 1, stairs("dark_oak", "north"))
for x in range(KX0 + WT, CROSS_X):
    b.put(x, HY0 + 1, KZ1 - WT, "red_carpet")
# entrance floor: guard hall with weapon racks (fences), barrels; basement: stores
for z in range(KZ0 + WT + 1, KZ1 - WT, 2):
    b.put(KX1 - WT, FLOORS["entrance"] + 1, z, "barrel[facing=up,open=false]")
    b.put(KX0 + WT, FLOORS["basement"] + 1, z, "barrel[facing=west,open=false]")
    b.put(KX0 + WT, FLOORS["basement"] + 2, z, "barrel[facing=up,open=false]")
    b.put(KX1 - WT, FLOORS["basement"] + 1, z, "hay_block[axis=y]" if z % 4 else "barrel[facing=up,open=false]")
# chamber floor: beds (wool on planks), wardrobes
for i, x in enumerate(range(KX0 + WT + 1, CROSS_X - 1, 4)):
    b.put(x, FLOORS["chamber"] + 1, KZ1 - WT - 1, "white_wool")
    b.put(x, FLOORS["chamber"] + 1, KZ1 - WT - 2, "red_wool")
    b.put(x, FLOORS["chamber"] + 1, KZ0 + WT, "barrel[facing=south,open=false]")
# spiral stair in the NE turret, all the way up
tx, tz = TURRETS[1]
cx, cz = tx + 2, tz + 2
ring = [(cx - 1, cz - 1), (cx, cz - 1), (cx + 1, cz - 1), (cx + 1, cz), (cx + 1, cz + 1), (cx, cz + 1),
        (cx - 1, cz + 1), (cx - 1, cz)]
for y in range(P + 1, TT + 1):
    b.put(cx, y, cz, KEEP)  # newel
    x, z = ring[(y - P) % 8]
    b.put(x, y, z, slab("stone_brick", "bottom" if y % 2 else "top"))
    for yy in (y + 1, y + 2):
        if b.get(*ring[(y - P) % 8][:1], yy, z) is not None:
            pass
# openings from the turret stair into each floor
for f in FLOORS.values():
    b.clear(tx, tx, f + 1, f + 2, tz + 2, tz + 2)
    b.clear(tx + 2, tx + 2, f + 1, f + 2, tz + 4, tz + 4)

# ------------------------------------------------------------------ bailey buildings
# the hall inside the south wall (brown roof in the picture)
HX0, HX1, HZ0, HZ1 = WX0 + 6, KX0 - 3, WZ1 - 15, WZ1 - 4
b.shell(HX0, HX1, P + 1, P + 7, HZ0, HZ1, CURTAIN)
b.box(HX0 + 1, HX1 - 1, P, P, HZ0 + 1, HZ1 - 1, "spruce_planks")
b.gable_roof(HX0, HX1, HZ0, HZ1, P + 8, ROOFWOOD, along="x", overhang=1, gable=CURTAIN)
for a in range(HX0 + 3, HX1 - 1, 4):
    b.round_arch("x", HZ0, a, a, P + 3, P + 4, depth=1, inward="south")
b.round_arch("x", HZ0, (HX0 + HX1) // 2 - 1, (HX0 + HX1) // 2, P + 1, P + 2, depth=1, inward="south", trim=DRESSED)
b.box(HX1 - 2, HX1 - 1, P + 8, P + 15, HZ0 + 5, HZ0 + 6, CURTAIN)         # chimney
for x in range(HX0 + 2, HX1 - 2):
    b.put(x, P + 1, (HZ0 + HZ1) // 2, "dark_oak_fence")
    b.put(x, P + 2, (HZ0 + HZ1) // 2, slab("spruce"))
# kitchen (unseen) next to the hall, with a big chimney
KH = (KX0 + 2, KX0 + 12, WZ1 - 14, WZ1 - 5)
b.shell(KH[0], KH[1], P + 1, P + 5, KH[2], KH[3], CURTAIN)
b.gable_roof(KH[0], KH[1], KH[2], KH[3], P + 6, ROOFWOOD, along="z", overhang=1, gable=CURTAIN)
b.box(KH[1] - 2, KH[1], P + 1, P + 14, KH[2] + 3, KH[2] + 5, CURTAIN)
b.put(KH[1] - 1, P + 15, KH[2] + 4, "campfire[facing=north,lit=true,signal_fire=false]")
b.round_arch("z", KH[0], KH[2] + 3, KH[2] + 4, P + 1, P + 2, depth=1, inward="east", trim=DRESSED)
# chapel with an apse (unseen), east part of the bailey
CH = (78, 94, 24, 34)       # north-east corner: the picture shows a big tree right of the keep, not a building
b.shell(CH[0], CH[1], P + 1, P + 9, CH[2], CH[3], KEEP)
b.box(CH[0] + 1, CH[1] - 1, P, P, CH[2] + 1, CH[3] - 1, "polished_andesite")
b.gable_roof(CH[0], CH[1], CH[2], CH[3], P + 10, "deepslate_tile", along="x", overhang=1, rise=2, gable=KEEP)
acx, acz, ar = CH[1], (CH[2] + CH[3]) / 2, 5
for x in range(CH[1], CH[1] + 7):
    for z in range(CH[2], CH[3] + 1):
        d = math.hypot(x - acx, z - acz)
        if d <= ar + 0.5 and x > CH[1]:
            for y in range(P + 1, P + 8):
                b.put(x, y, z, KEEP if d > ar - 0.6 else None)
            b.put(x, P + 8, z, slab("deepslate_tile"))
for a in range(CH[0] + 3, CH[1] - 1, 4):
    for face, inward in ((CH[2], "south"), (CH[3], "north")):
        b.round_arch("x", face, a, a, P + 3, P + 6, depth=1, inward=inward, trim=DRESSED)
        for y in range(P + 3, P + 7):
            if b.get(a, y, face) is None:
                b.put(a, y, face, pane("light_blue_stained_glass_pane", "x"))
b.round_arch("z", CH[0], int(acz) - 1, int(acz) + 1, P + 1, P + 4, depth=1, inward="east", trim=DRESSED)
b.box(CH[0] + 1, CH[0] + 2, P + 16, P + 18, int(acz), int(acz), KEEP)       # bellcote
b.put(CH[0] + 1, P + 17, int(acz), "bell[attachment=floor,facing=north]")
# stables + smithy: timber lean-to along the inside of the north wall (unseen)
SX0, SX1, SZ0, SZ1 = WX0 + 8, GX - 12, WZ0 + 3, WZ0 + 9
for x in range(SX0, SX1 + 1):
    for z in range(SZ0, SZ1 + 1):
        y = P + 6 - (z - SZ0) // 2
        b.put(x, y, z, stairs(ROOFWOOD, "north"))
    if (x - SX0) % 4 == 0:
        for y in range(P + 1, P + 4):
            b.put(x, y, SZ1, f"{ROOFWOOD}_log[axis=y]")
    elif (x - SX0) % 4 == 2:
        b.put(x, P + 1, SZ1 - 2, "hay_block[axis=x]")
for x in range(SX1 - 6, SX1):
    b.put(x, P + 1, SZ0 + 1, "cobblestone")
b.put(SX1 - 4, P + 2, SZ0 + 1, "campfire[facing=south,lit=true,signal_fire=false]")
b.put(SX1 - 2, P + 1, SZ0 + 3, "anvil[facing=north]")
b.put(SX1 - 6, P + 1, SZ0 + 3, "grindstone[face=floor,facing=north]")
# well, garden, cart, trees
WLx, WLz = 62, 70
b.box(WLx - 1, WLx + 1, P + 1, P + 1, WLz - 1, WLz + 1, "cobblestone")
b.put(WLx, P + 1, WLz, "water[level=0]")
for dx, dz in ((-1, -1), (1, 1)):
    b.put(WLx + dx, P + 2, WLz + dz, "oak_fence")
    b.put(WLx + dx, P + 3, WLz + dz, "oak_fence")
b.box(WLx - 1, WLx + 1, P + 4, P + 4, WLz - 1, WLz + 1, slab("spruce"))
for x in range(62, 74):
    for z in range(36, 44):
        b.put(x, P, z, "farmland[moisture=7]" if x % 3 else "water[level=0]")
        if x % 3:
            b.put(x, P + 1, z, rng.choice(["wheat[age=7]", "carrots[age=7]", "potatoes[age=7]"]))
for x in range(WX0 + 4, WX1 - 3):
    for z in range(WZ0 + 4, WZ1 - 3):
        if b.get(x, P, z) == "grass_block[snowy=false]" and b.get(x, P + 1, z) is None and abs(x - GX) > 2:
            if rng.random() < 0.04:
                b.put(x, P + 1, z, rng.choice(["short_grass", "short_grass", "fern", "dandelion", "poppy"]))
# road from the gate to the keep stair
for z in range(WZ0 + 1, FZ0):
    for x in range(GX - 1, GX + 2):
        b.put(x, P, z, rng.choice(["dirt_path", "gravel", "coarse_dirt"]))
# the big tree behind the keep (right of it in the picture) and trees on the slopes
b.oak_tree(KX1 + 10, KZ0 + 10, h=12, r=6.0, log="dark_oak_log", leaves="dark_oak_leaves")
# the hill is densely wooded below the walls (the picture's dark canopy): trees, then bushes between them
for _ in range(260):
    x, z = rng.randrange(X), rng.randrange(Z)
    on_road = abs(x - GX) <= 5 and z < WZ0
    if not on_road and not (WX0 - 7 <= x <= WX1 + 7 and WZ0 - 7 <= z <= WZ1 + 7) and b.get(x, b.gy(x, z), z) == "grass_block[snowy=false]":
        b.oak_tree(x, z, h=rng.randint(4, 9), r=rng.uniform(2.2, 4.0), log=rng.choice(["oak_log", "dark_oak_log", "spruce_log"]),
                   leaves=rng.choice(["oak_leaves", "dark_oak_leaves", "dark_oak_leaves", "azalea_leaves"]))
for _ in range(900):
    x, z = rng.randrange(X), rng.randrange(Z)
    if not (WX0 - 4 <= x <= WX1 + 4 and WZ0 - 4 <= z <= WZ1 + 4) and not (abs(x - GX) <= 3 and z < WZ0):
        g = b.gy(x, z)
        if b.get(x, g + 1, z) is None and b.get(x, g, z) == "grass_block[snowy=false]":
            leaf = rng.choice(["oak_leaves", "dark_oak_leaves", "azalea_leaves", "spruce_leaves"])
            b.put(x, g + 1, z, f"{leaf}[distance=1,persistent=true,waterlogged=false]" if rng.random() < 0.6
                  else rng.choice(["short_grass", "fern", "sweet_berry_bush[age=3]"]))

# ------------------------------------------------------------------ ruined outer wall down the slope (right)
RUIN = Mix({"cobblestone": 3, "mossy_cobblestone": 3, "mossy_stone_bricks": 2, "stone_bricks": 1, "andesite": 1},
           seed=9)
for i, x in enumerate(range(WX1 + 6, X - 4)):
    z = WZ1 - 6 + i // 3
    g = b.gy(x, z)
    h = max(0, int(5 + 3 * math.sin(i * 0.9) - (i % 5 == 0) * 4 + rng.randint(-1, 1)))
    for y in range(g, g + h):
        for t in range(2):
            b.put(x, y, z + t, RUIN)
    if rng.random() < 0.3:  # fallen stones
        fx, fz = x + rng.randint(-2, 2), z + rng.randint(2, 4)
        b.put(fx, b.gy(fx, fz) + 1, fz, RUIN)


def main():
    n = b.save(OUT / "norman_castle")
    print(f"{n:,} blocks, {len(b.palette)} block states, {X}x{Y}x{Z} -> {OUT}")


if __name__ == "__main__":
    main()
