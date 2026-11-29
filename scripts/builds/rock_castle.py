"""Castle on a rock, from the user's illustrated inspiration picture (high view looking north).

Read from the picture, south (bottom, near) to north (top, far):
  village   thatched cottages, white plaster between dark timbers, stone chimneys, fenced gardens, plowed
            fields bottom-left, dirt roads; autumn trees
  outer ward on the lower part of a grey limestone rock: a long courtyard, timber lean-to sheds along both
            walls, crenellated walls with a wide pale wall-walk; a round-arched gate bottom-right reached by a
            plank bridge; three square towers topped by a yellow timber hoarding stage and steep grey-green
            slate pyramid roofs with flared eaves
  cross wall crenellated, with the inner gate arch (wooden gate, stair up through the rock) and small arched
            doorways at its ends
  upper ward paved courtyard; hall (right) with slate gable roof, chimney, two pointed windows, arched door
            with steps; big hipped-roof building (left) with small windows and a wooden latrine box hanging
            off its wall, outside stair; tall keep with an arched corbel table, a yellow hoarding band and a
            very tall slate pyramid; a second hoarded tower behind it
  site      cliffs with bushes on the ledges, woods all around, a road leaving to the north-east
Builder techniques used (see docs/picture-to-build-notes.md): material mixes per role with weathering, depth
on every face, partial blocks for detail, textured roofs with hips/kicks/eaves, arched corbels, hoardings,
recessed windows with sills and shutters, timber framing, chimneys with smoke, layered terrain, hand-shaped
trees and bushes, worn paths, props.
Run: python scripts/builds/rock_castle.py -> out/rock_castle/
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from buildkit import Build, Mix, OPP, full_block, pane, slab, stairs, toward  # noqa: E402

OUT = ROOT / "out" / "rock_castle"
rng = random.Random(11)
X, Y, Z = 116, 84, 206
b = Build(X, Y, Z, seed=11)
G, L, U = 5, 18, 27            # ground, outer-ward level, upper-ward level (a tall outcrop, as drawn)

# ------------------------------------------------------------------ palettes (each part by its role)
# warm tan castle stone, rougher and greener at the foot of the walls
# one tone, low contrast (a wall mix that jumps in brightness reads as camouflage, not masonry)
WALL = Mix({"mud_bricks": 6, "packed_mud": 3, "dripstone_block": 1},
           low={"cobblestone": 2, "mossy_cobblestone": 2, "mossy_stone_bricks": 1}, low_height=4, base_y=G, seed=1)
WALL_STAIR = ["stone_brick", "andesite", "tuff", "stone_brick"]
TRIM = "smooth_sandstone"                     # the paler dressed stone of arches and sills
QUOIN = "packed_mud"                          # corner stones: one step lighter than the wall, continuous
ROCK = Mix({"stone": 4, "andesite": 3, "tuff": 2, "calcite": 1, "cobblestone": 1, "diorite": 1}, seed=2)
SLATE = ["tuff", "tuff_brick", "polished_tuff", "andesite", "mossy_stone_brick", "tuff"]   # grey-green slate
SHED_ROOF = ["oak", "spruce", "oak", "dark_oak", "birch"]
THATCH = ["bamboo_mosaic", "birch", "birch", "bamboo_mosaic", "oak", "stripped_birch"] if False else \
    ["bamboo_mosaic", "bamboo_mosaic", "bamboo_mosaic", "birch"]
YARD = Mix({"dirt_path": 6, "coarse_dirt": 3, "packed_mud": 1}, seed=3)
PAVING = Mix({"smooth_stone": 3, "stone": 2, "polished_andesite": 2, "andesite": 1, "stone_bricks": 1}, seed=4)
WALK = Mix({"smooth_stone_slab[type=bottom]": 3, "stone_slab[type=bottom]": 2, "mud_brick_slab[type=bottom]": 1}, seed=5)
BOARDS = Mix({"stripped_oak_log[axis=y]": 3, "oak_planks": 2, "stripped_birch_log[axis=y]": 2}, seed=6)


# ------------------------------------------------------------------ terrain: meadow + limestone rock
def noise(x, z, s=1.0):
    return (math.sin(x * 0.23 * s + z * 0.11) + 0.8 * math.sin(z * 0.29 * s - x * 0.07) +
            0.6 * math.sin((x + z) * 0.13 * s) + 0.4 * math.sin(x * 0.61 - z * 0.53))


def rect_dist(x, z, x0, x1, z0, z1):
    return math.hypot(max(x0 - x, 0, x - x1), max(z0 - z, 0, z - z1))


UPPER = (24, 76, 60, 106)
LOWER = (30, 70, 104, 155)


def height(x, z):
    h = G + 0.6 * noise(x, z, 0.5)
    du = rect_dist(x, z, *UPPER) - 1.6 * noise(x, z)
    dl = rect_dist(x, z, *LOWER) - 1.6 * noise(x + 40, z)
    db = math.hypot(x - 25, z - 135) - 9 - 1.5 * noise(x, z + 9)      # rocky bulge west of the outer ward
    hu = U if du <= 0 else U - du * 1.9 + 0.7 * math.sin(du * 2.1)
    hl = L if dl <= 0 else L - dl * 1.6 + 0.7 * math.sin(dl * 1.9)
    hb = L - 3 if db <= 0 else L - 3 - db * 1.4
    return max(h, hu, hl, hb)


H = [[int(round(height(x, z))) for z in range(Z)] for x in range(X)]
b.ground = __import__("numpy").array(H)
for x in range(X):
    for z in range(Z):
        h = H[x][z]
        nb = [H[min(max(x + dx, 0), X - 1)][min(max(z + dz, 0), Z - 1)] for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        steep = max(abs(h - n) for n in nb) >= 2
        rocky = h >= G + 3
        for y in range(0, h):
            b.put(x, y, z, ROCK if (rocky and y >= G - 1) else ("dirt" if y >= h - 3 else "stone"))
        if rocky and steep:
            top = ROCK
        elif rocky:
            top = rng.choice(["grass_block[snowy=false]"] * 3 + ["moss_block", "coarse_dirt", "stone"])
        else:
            top = rng.choice(["grass_block[snowy=false]"] * 60 + ["coarse_dirt", "podzol[snowy=false]"])
        b.put(x, h, z, top)
        # rock faces: moss and hanging vines on north-ish faces, the odd boulder on ledges
        if rocky and steep and rng.random() < 0.05:
            b.put(x, h + 1, z, "moss_carpet")


b.mark_terrain()


def found(x, z, top, mat=WALL):
    """Fill a column from below the ground to `top` (walls stand on the rock, not on air)."""
    for y in range(min(b.gy(x, z), top) - 1, top + 1):
        b.put(x, y, z, mat)


# ------------------------------------------------------------------ shared parts
def tower(x0, x1, z0, z1, top, hoard_h=3, roof_rise=2, slits=(), door=None):
    """Square stone tower: battered foot, quoins, slits, hoarding stage, steep flared slate pyramid."""
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            edge = x in (x0, x1) or z in (z0, z1)
            g = b.gy(x, z)
            for y in range(g - 1, top + 1):
                b.put(x, y, z, WALL if edge or y <= g + 1 else None)
    for x, z in ((x0, z0), (x0, z1), (x1, z0), (x1, z1)):
        for y in range(b.gy(x, z) + 2, top + 1):
            b.put(x, y, z, QUOIN)
    # battered (sloped) foot
    for x, z in b.outer_row(x0 - 1, x1 + 1, z0 - 1, z1 + 1):
        g = b.gy(x, z)
        if b.get(x, g + 1, z) is None:
            b.put(x, g + 1, z, WALL)
            b.put(x, g + 2, z, stairs(b.pick(WALL_STAIR), toward(x, z, (x0 + x1) / 2, (z0 + z1) / 2)))
    for y in slits:
        for a in range((x0 + x1) // 2, (x0 + x1) // 2 + 1):
            b.slit(a, y, z0, 2, inward="south", depth=1)
            b.slit(a, y, z1, 2, inward="north", depth=1)
        b.slit(x0, y, (z0 + z1) // 2, 2, inward="east", depth=1)
        b.slit(x1, y, (z0 + z1) // 2, 2, inward="west", depth=1)
    b.box(x0 + 1, x1 - 1, top, top, z0 + 1, z1 - 1, "spruce_planks")
    b.hoarding(x0, x1, z0, z1, top + 1, h=hoard_h, boards=BOARDS)
    return b.hip_roof(x0 - 1, x1 + 1, z0 - 1, z1 + 1, top + 1 + hoard_h, SLATE, rise=roof_rise, overhang=1, kick=True,
                      finial=["dark_oak_fence", "dark_oak_fence", "lightning_rod[facing=up]"])


def curtain_run(cells, top, outward, merlon=2, gap=1, walk_inside=True):
    """Curtain wall over a list of (x, z) cells (2 thick, ordered along the outer face first row)."""
    ox, oz = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}[outward]
    for x, z in cells:
        for t in range(2):
            found(x - ox * t, z - oz * t, top)
    b.crenellate(cells, top + 1, WALL, merlon=merlon, gap=gap, height=2, slits=0.25)
    for x, z in cells:                        # wall-walk: pale slabs, plus a corbelled extra width inside
        b.put(x - ox, top + 1, z - oz, WALK)
        if walk_inside:
            ix, iz = x - ox * 2, z - oz * 2
            if b.get(ix, top, iz) is None:
                b.put(ix, top, iz, WALK)
                b.put(ix, top - 1, iz, stairs(b.pick(WALL_STAIR), outward, "top"))
    for i, (x, z) in enumerate(cells):        # putlog holes
        if i % 6 == 2:
            b.put(x, top - 3, z, None)


# ------------------------------------------------------------------ OUTER WARD
OX0, OX1, OZ0, OZ1 = 36, 66, 111, 152          # outer faces of the outer-ward walls
OT = L + 7                                      # wall-walk level
curtain_run([(OX0, z) for z in range(OZ0, OZ1 + 1)], OT, "west")
curtain_run([(OX1, z) for z in range(OZ0, OZ1 + 1)], OT, "east")
curtain_run([(x, OZ1) for x in range(OX0, OX1 + 1)], OT, "south")
# courtyard floor
for x in range(OX0 + 2, OX1 - 1):
    for z in range(OZ0, OZ1 - 1):
        b.box(x, x, L, L, z, z, YARD)
        b.clear(x, x, L + 1, L + 12, z, z)
        for y in range(b.gy(x, z), L):
            b.put(x, y, z, ROCK)
# south gate (bottom-right in the picture): round arch, pale voussoirs, gate leaves open, plank bridge
GX0, GX1 = 55, 59
b.round_arch("x", OZ1, GX0, GX1, L + 1, L + 3, depth=2, inward="north", trim=TRIM)
for x in (GX0, GX1):
    for y in range(L + 1, L + 4):
        b.put(x, y, OZ1 - 2, "spruce_trapdoor[facing=east,half=bottom,open=true]" if x == GX0 else
              "spruce_trapdoor[facing=west,half=bottom,open=true]")
for x in range(GX0 - 1, GX1 + 2):           # gate-tower block over the arch, a little proud of the wall
    for y in range(L + 6, OT + 4):
        if b.get(x, y, OZ1 + 1) is None:
            b.put(x, y, OZ1 + 1, WALL)
    b.put(x, L + 5, OZ1 + 1, stairs(b.pick(WALL_STAIR), "north", "top"))
b.crenellate([(x, OZ1 + 1) for x in range(GX0 - 1, GX1 + 2)], OT + 4, WALL, 1, 1, 1)
# bridge: planks on log trestles stepping down to the road
for i, z in enumerate(range(OZ1 + 1, OZ1 + 11)):
    yb = L - (i // 2) if i else L
    for x in range(GX0, GX1 + 1):
        b.put(x, yb, z, "spruce_planks" if i % 2 == 0 or i == 0 else stairs("spruce", "north"))
        if i % 2 == 1:
            b.put(x, yb, z, stairs("spruce", "north"))
    for x in (GX0, GX1):
        b.put(x, yb + 1, z, "spruce_fence")
        if i % 3 == 0:
            for y in range(b.gy(x, z) + 1, yb):
                b.put(x, y, z, "stripped_spruce_log[axis=y]")
# towers on the outer ward: bottom-left (SW), left-middle (W), right (E)
tower(30, 36, 146, 152, L + 12, slits=(L + 4, L + 9))
tower(30, 36, 121, 127, L + 13, slits=(L + 4, L + 9))
tower(66, 72, 113, 119, L + 12, slits=(L + 4, L + 9))
for (x, z, face) in ((36, 149, "x"), (36, 124, "x"), (66, 116, "x")):   # wall-walk doors into the towers
    b.clear(x, x, OT + 1, OT + 2, z, z)


# lean-to sheds along both long walls
def lean_to(x_back, x_front, z0, z1, y_top, roof, facing_high, front_kind):
    """Shed against the wall: half-step slab/stair roof falling from the wall, timber front."""
    main = rng.choice(roof)
    roof = [main] * 6 + [rng.choice(roof)]
    step = 1 if x_front > x_back else -1
    n = abs(x_front - x_back) + 2
    for i in range(n):
        x = x_back + step * i
        y = y_top - i // 2
        for z in range(z0 - 1, z1 + 2):
            if i % 2 == 0:
                b.put(x, y, z, stairs(b.pick(roof), facing_high))
            else:
                b.put(x, y, z, slab(b.pick(roof), "bottom"))
    fx = x_front
    for z in range(z0, z1 + 1):
        post = (z - z0) % 3 == 0 or z == z1
        top = y_top - (abs(fx - x_back)) // 2 - 1
        for y in range(L + 1, top + 1):
            if post:
                b.put(fx, y, z, "spruce_log[axis=y]")
            elif y == top:
                b.put(fx, y, z, "stripped_spruce_log[axis=z]")
            elif front_kind == "plaster" and y >= L + 3:
                b.put(fx, y, z, "white_terracotta")
            elif front_kind == "planks" and y >= L + 2:
                b.put(fx, y, z, "spruce_planks" if (z + y) % 4 else "spruce_trapdoor[facing=east,half=top,open=false]")
            elif front_kind == "stall" and y == L + 1:
                b.put(fx, y, z, "spruce_fence")
    # side walls
    for z in (z0, z1):
        for x in range(min(x_back, fx), max(x_back, fx) + 1):
            top = y_top - abs(x - x_back) // 2 - 1
            for y in range(L + 1, top + 1):
                b.put(x, y, z, "spruce_planks" if front_kind != "plaster" else "white_terracotta")


west_units = [(114, 120, "plaster"), (122, 128, "stall"), (130, 138, "planks"), (140, 146, "plaster")]
east_units = [(122, 129, "planks"), (131, 137, "stall"), (139, 147, "plaster")]
for i, (z0, z1, kind) in enumerate(west_units):
    lean_to(OX0 + 2, OX0 + 8, z0, z1, L + 7 - (i % 2), SHED_ROOF, "west", kind)
for i, (z0, z1, kind) in enumerate(east_units):
    lean_to(OX1 - 2, OX1 - 8, z0, z1, L + 7 - (i % 2), SHED_ROOF, "east", kind)
# shed contents and yard props
props = [(40, 116, "hay_block[axis=x]"), (41, 117, "hay_block[axis=y]"), (40, 124, "anvil[facing=north]"),
         (41, 126, "blast_furnace[facing=east,lit=true]"), (40, 125, "campfire[facing=east,lit=true,signal_fire=false]"),
         (40, 133, "barrel[facing=up,open=false]"), (41, 133, "barrel[facing=up,open=false]"),
         (40, 134, "barrel[facing=east,open=false]"), (41, 142, "composter[level=4]"), (40, 144, "crafting_table"),
         (62, 124, "barrel[facing=up,open=false]"), (62, 125, "barrel[facing=up,open=false]"),
         (61, 133, "hay_block[axis=z]"), (62, 133, "hay_block[axis=y]"), (62, 141, "smoker[facing=west,lit=true]"),
         (62, 143, "cauldron"), (51, 132, "hay_block[axis=y]"), (52, 132, "hay_block[axis=x]"),
         (49, 140, "barrel[facing=up,open=false]"), (56, 120, "composter[level=6]")]
for x, z, s in props:
    b.put(x, L + 1, z, s)
# a cart in the yard: plank bed, trapdoor wheels, fence shafts
for x in range(52, 55):
    for z in range(124, 126):
        b.put(x, L + 2, z, "spruce_slab[type=bottom]")
for x in (52, 54):
    for z, f in ((123, "north"), (126, "south")):
        b.put(x, L + 1, z, f"dark_oak_trapdoor[facing={f},half=bottom,open=true]")
b.put(55, L + 1, 124, "spruce_fence"); b.put(55, L + 1, 125, "spruce_fence")
# pen with fence and a gate
for x in range(48, 53):
    for z in (143, 147):
        b.put(x, L + 1, z, "oak_fence")
for z in range(143, 148):
    b.put(48, L + 1, z, "oak_fence"); b.put(52, L + 1, z, "oak_fence" if z != 145 else "oak_fence_gate[facing=east,open=false]")
for x in range(49, 52):
    for z in range(144, 147):
        b.put(x, L, z, "coarse_dirt")
        if rng.random() < 0.4:
            b.put(x, L + 1, z, "short_grass")
for i in range(18):                                  # puddles and mud in the cart tracks
    x, z = rng.randint(50, 58), rng.randint(114, 150)
    if b.get(x, L + 1, z) is None:
        b.put(x, L, z, rng.choice(["mud", "mud", "packed_mud"]))
for z in range(117, 150, 9):                         # lanterns hung from the shed fronts' beams
    if b.get(OX0 + 8, L + 5, z):
        b.put(OX0 + 8, L + 4, z, "lantern[hanging=true]")

# ------------------------------------------------------------------ CROSS WALL + inner gate
CZ0, CZ1 = 107, 110                                  # cross wall (south face at CZ1 faces the outer ward)
for x in range(OX0, OX1 + 1):
    for z in range(CZ0, CZ1 + 1):
        found(x, z, U)
b.crenellate([(x, CZ1) for x in range(OX0, OX1 + 1)], U + 1, WALL, 2, 1, 2, slits=0.2)
for x in range(OX0, OX1 + 1):
    b.put(x, U + 1, CZ1 - 1, WALK)
    b.put(x, L + 7, CZ1 + 1, stairs(b.pick(WALL_STAIR), "north", "top")) if (x % 3 == 0) else None
# inner gate: arch with wooden gate leaves, a stair climbing north through the rock to the upper ward
IG0, IG1 = 54, 58
b.round_arch("x", CZ1, IG0, IG1, L + 1, L + 4, depth=4, inward="north", trim=TRIM)
for i, z in enumerate(range(CZ1, CZ0 - 6, -1)):
    yf = min(U, L + 1 + i)
    for x in range(IG0 + 1, IG1):
        b.put(x, yf, z, stairs("stone_brick", "north") if yf < U else PAVING)
        b.clear(x, x, yf + 1, yf + 5, z, z)
        for y in range(b.gy(x, z), yf):
            b.put(x, y, z, ROCK)
    for x in (IG0, IG1):
        if z < CZ0:
            for y in range(yf, U + 1):
                b.put(x, y, z, WALL)
            b.put(x, U + 1, z, "stone_brick_wall[up=true]")
b.put(IG0 + 1, L + 1, CZ1 + 1, "spruce_trapdoor[facing=south,half=bottom,open=true]")
b.put(IG1 - 1, L + 1, CZ1 + 1, "spruce_trapdoor[facing=south,half=bottom,open=true]")
for x in range(IG0, IG1 + 1):                        # the raised wooden gate seen in the arch
    b.put(x, L + 5, CZ1 - 1, "spruce_planks")
# small arched doorways at both ends of the cross wall, from the outer wall-walks
for x0 in (OX0 + 1, OX1 - 2):
    b.round_arch("x", CZ1, x0, x0 + 1, OT + 1, OT + 2, depth=2, inward="north", trim=TRIM)

# ------------------------------------------------------------------ UPPER WARD
# courtyard paving
for x in range(49, 70):
    for z in range(93, CZ0):
        if b.get(x, U, z) is not None or True:
            b.put(x, U, z, PAVING)
            b.clear(x, x, U + 1, U + 14, z, z)
            for y in range(b.gy(x, z), U):
                b.put(x, y, z, ROCK)
# east curtain of the upper ward (right edge of the courtyard)
curtain_run([(72, z) for z in range(78, CZ1 + 1)], U + 2, "east")
for z in range(78, CZ1):
    for x in (70, 71):
        found(x, z, U + 2)
# north curtain behind the hall, and the walls linking keep, back tower and west building
curtain_run([(x, 70) for x in range(48, 73)], U + 3, "north")
curtain_run([(x, 82) for x in range(26, 37)], U + 3, "north", walk_inside=False)
curtain_run([(26, z) for z in range(69, 84)], U + 3, "west", walk_inside=False)

# hall (right): two storeys, slate gable roof, chimney, pointed windows, arched door with steps
HX0, HX1, HZ0, HZ1 = 50, 70, 77, 92
for x in range(HX0, HX1 + 1):
    for z in range(HZ0, HZ1 + 1):
        edge = min(x - HX0, HX1 - x, z - HZ0, HZ1 - z) < 2
        g = b.gy(x, z)
        for y in range(min(g, U) - 1, U + 10):
            if edge:
                b.put(x, y, z, WALL)
            elif y <= U:
                b.put(x, y, z, "spruce_planks" if y == U else ROCK)
            elif y == U + 5:
                b.put(x, y, z, "spruce_planks")
            else:
                b.put(x, y, z, None)
for x, z in ((HX0, HZ0), (HX0, HZ1), (HX1, HZ0), (HX1, HZ1)):
    for y in range(U + 1, U + 10):
        b.put(x, y, z, QUOIN)
for x in range(HX0 - 1, HX1 + 2):                     # string course between the floors
    for z, f in ((HZ0 - 1, "south"), (HZ1 + 1, "north")):
        b.put(x, U + 5, z, stairs("stone_brick", f, "top"))
b.gable_roof(HX0, HX1, HZ0, HZ1, U + 10, SLATE, along="x", overhang=1, rise=1, gable=WALL,
             eave="spruce")
b.chimney(HX1 - 5, HZ0 + 6, U + 6, U + 22, WALL, cap=slab("stone_brick", "top"))
b.chimney(HX0 + 3, HZ0 + 6, U + 10, U + 20, WALL, cap=slab("stone_brick", "top"))
# south facade: arched double door, steps; two pointed windows above; small shuttered windows below
b.door("x", HZ1, "south", 59, U + 1, kind="spruce", width=2, step="stone_brick")
b.round_arch("x", HZ1, 58, 61, U + 3, U + 3, depth=0, inward="north", trim=TRIM)
for x in range(58, 62):
    b.put(x, U + 3, HZ1, "spruce_planks" if 58 < x < 61 else TRIM)
for wx in (54, 65):
    b.window("x", HZ1, "south", wx, U + 6, w=1, h=3, glass="light_gray_stained_glass_pane", recess=1,
             sill="stone_brick", shutters=None)
    b.put(wx - 1, U + 8, HZ1, stairs("stone_brick", "west", "top"))
    b.put(wx + 1, U + 8, HZ1, stairs("stone_brick", "east", "top"))
    b.put(wx, U + 9, HZ1, TRIM)
for wx in (52, 67):
    b.window("x", HZ1, "south", wx, U + 2, w=1, h=2, glass="glass_pane", sill="spruce", shutters="spruce")
for wz in (81, 86):                                    # gable-end windows
    b.window("z", HX1, "east", wz, U + 7, w=1, h=2, glass="glass_pane", sill="spruce", shutters="spruce")
    b.window("z", HX0, "west", wz, U + 7, w=1, h=2, glass="glass_pane", sill="spruce", shutters="spruce")

# west building (left): big hipped slate roof, small windows, latrine box, outside stair
WX0, WX1, WZ0, WZ1 = 28, 48, 84, 106
for x in range(WX0, WX1 + 1):
    for z in range(WZ0, WZ1 + 1):
        edge = min(x - WX0, WX1 - x, z - WZ0, WZ1 - z) < 2
        g = b.gy(x, z)
        for y in range(min(g, U) - 1, U + 11):
            if edge:
                b.put(x, y, z, WALL)
            elif y <= U:
                b.put(x, y, z, "spruce_planks" if y == U else ROCK)
            elif y == U + 6:
                b.put(x, y, z, "spruce_planks")
            else:
                b.put(x, y, z, None)
for x, z in ((WX0, WZ0), (WX0, WZ1), (WX1, WZ0), (WX1, WZ1)):
    for y in range(b.gy(x, z), U + 11):
        b.put(x, y, z, QUOIN)
b.hip_roof(WX0, WX1, WZ0, WZ1, U + 11, SLATE, rise=1, overhang=1, kick=True)
b.chimney(WX0 + 5, WZ0 + 6, U + 14, U + 24, WALL, cap=slab("stone_brick", "top"))
for wx in range(WX0 + 3, WX1 - 1, 5):                  # south face windows (two rows)
    b.window("x", WZ1, "south", wx, U + 2, w=1, h=2, glass="glass_pane", sill="spruce", shutters="spruce")
    b.window("x", WZ1, "south", wx + 2, U + 8, w=1, h=2, glass="glass_pane", sill="spruce", shutters="spruce")
for wz in range(WZ0 + 3, WZ1 - 1, 5):                  # west face (over the cliff): slits and small windows
    b.slit(WX0, U + 3, wz, 2, inward="east", depth=2)
    b.window("z", WX0, "west", wz + 2, U + 8, w=1, h=2, glass="glass_pane", sill="spruce", shutters="spruce")
# latrine box hanging off the west wall, on brackets
for z in range(94, 97):
    for x in (WX0 - 1, WX0 - 2):
        for y in range(U + 6, U + 9):
            b.put(x, y, z, "spruce_planks" if (x == WX0 - 2 or z in (94, 96)) else None)
        b.put(x, U + 9, z, slab("spruce", "bottom"))
        b.put(x, U + 5, z, "spruce_trapdoor[facing=west,half=top,open=false]")
    b.put(WX0 - 1, U + 4, z, stairs("spruce", "east", "top"))
b.put(WX0 - 2, U + 7, 95, "spruce_trapdoor[facing=west,half=bottom,open=true]")
# outside stair up the east face of the west building, with a wall railing and a landing + door
for i, z in enumerate(range(WZ1, WZ1 - 8, -1)):
    yb = U + 1 + i
    for x in (WX1 + 1, WX1 + 2):
        for y in range(U, yb):
            b.put(x, y, z, WALL)
        b.put(x, yb, z, stairs("stone_brick", "north"))
    b.put(WX1 + 3, yb + 1, z, "stone_brick_wall[up=true]")
    for y in range(U + 1, yb + 1):
        b.put(WX1 + 3, y, z, WALL)
for z in range(WZ1 - 11, WZ1 - 7):
    for x in (WX1 + 1, WX1 + 2):
        for y in range(U, U + 9):
            b.put(x, y, z, WALL)
    b.put(WX1 + 3, U + 9, z, "stone_brick_wall[up=true]")
b.door("z", WX1, "east", WZ1 - 10, U + 9, kind="spruce")
b.door("z", WX1, "east", 100 - 12, U + 1, kind="spruce")

# the keep: tall square tower, arched corbel table, hoarding band, very tall flared slate pyramid
KX0, KX1, KZ0, KZ1 = 37, 47, 69, 79
KT = U + 19
for x in range(KX0, KX1 + 1):
    for z in range(KZ0, KZ1 + 1):
        edge = min(x - KX0, KX1 - x, z - KZ0, KZ1 - z) < 2
        g = b.gy(x, z)
        for y in range(g - 1, KT + 1):
            b.put(x, y, z, WALL if edge else (None if y > U else ROCK))
        for f in (U + 6, U + 12):
            if not edge:
                b.put(x, f, z, "spruce_planks")
for x, z in ((KX0, KZ0), (KX0, KZ1), (KX1, KZ0), (KX1, KZ1)):
    for y in range(b.gy(x, z), KT + 1):
        b.put(x, y, z, QUOIN)
for x, z in b.outer_row(KX0 - 1, KX1 + 1, KZ0 - 1, KZ1 + 1):     # battered plinth
    g = b.gy(x, z)
    for y in range(g, U + 2):
        b.put(x, y, z, WALL)
    b.put(x, U + 2, z, stairs(b.pick(WALL_STAIR), toward(x, z, (KX0 + KX1) / 2, (KZ0 + KZ1) / 2)))
b.corbel_table(KX0, KX1, KZ0, KZ1, KT, WALL_STAIR)
for x, z in b.outer_row(KX0 - 1, KX1 + 1, KZ0 - 1, KZ1 + 1):    # projecting parapet on the corbels
    b.put(x, KT + 1, z, WALL)
b.box(KX0, KX1, KT + 1, KT + 1, KZ0, KZ1, "spruce_planks")
b.hoarding(KX0, KX1, KZ0, KZ1, KT + 2, h=3, boards=BOARDS)
b.hip_roof(KX0 - 1, KX1 + 1, KZ0 - 1, KZ1 + 1, KT + 5, SLATE, rise=2, overhang=1, kick=True,
           finial=["dark_oak_fence", "dark_oak_fence", "dark_oak_fence", "lightning_rod[facing=up]"])
for y in (U + 3, U + 9, U + 15):                                  # slits and small arched windows
    b.slit((KX0 + KX1) // 2, y, KZ1, 3, inward="north", depth=2)
    b.slit(KX0, y, (KZ0 + KZ1) // 2, 3, inward="east", depth=2)
    b.slit(KX1, y, (KZ0 + KZ1) // 2, 3, inward="west", depth=2)
b.round_arch("x", KZ1, KX0 + 2, KX0 + 3, U + 13, U + 15, depth=2, inward="north", trim=TRIM)
b.round_arch("x", KZ1, KX1 - 3, KX1 - 2, U + 13, U + 15, depth=2, inward="north", trim=TRIM)
# the second hoarded tower behind the keep (back left)
tower(27, 33, 62, 68, U + 15, slits=(U + 4, U + 10))

# ------------------------------------------------------------------ cliffs: bushes on ledges, vines, roots
for _ in range(220):
    x, z = rng.randrange(14, 90), rng.randrange(50, 165)
    g = b.gy(x, z)
    if g >= G + 3 and b.get(x, g + 1, z) is None and (b.get(x, g, z) or "").startswith(("grass", "moss")):
        if rng.random() < 0.5:
            b.bush(x, z, r=rng.uniform(1.0, 1.8), leaves=rng.choice(["oak_leaves", "azalea_leaves", "dark_oak_leaves"]))
        else:
            b.put(x, g + 1, z, rng.choice(["short_grass", "fern", "sweet_berry_bush[age=1]", "moss_carpet"]))
for _ in range(260):                                              # vines and hanging roots on rock faces
    x, z = rng.randrange(14, 90), rng.randrange(50, 165)
    g = b.gy(x, z)
    if g < G + 3:
        continue
    for dx, dz, side in ((1, 0, "west"), (-1, 0, "east"), (0, 1, "north"), (0, -1, "south")):
        nx, nz = x + dx, z + dz
        if 0 <= nx < X and 0 <= nz < Z and b.gy(nx, nz) < g - 2:
            for y in range(g - rng.randint(1, 4), g + 1):
                if b.get(nx, y, nz) is None:
                    b.put(nx, y, nz, f"vine[{side}=true]")
            break

# ------------------------------------------------------------------ roads
b.path([(57, 162), (62, 168), (68, 178), (71, 190), (72, 205)], width=6)       # from the gate south
b.path([(60, 165), (46, 161), (30, 168), (14, 175), (0, 181)], width=5)          # branch west
b.path([(74, 96), (82, 80), (88, 60), (92, 40), (96, 20), (100, 0)], width=5)    # north-east road
b.path([(GX0 + 2, OZ1 + 11), (57, 162)], width=6)

# ------------------------------------------------------------------ VILLAGE
PLASTER = "white_terracotta"
FRAME = "dark_oak_log"
PLINTH = Mix({"cobblestone": 3, "mossy_cobblestone": 1, "stone": 1, "andesite": 1}, seed=7)


def cottage(x0, x1, z0, z1, ridge, walls="timber", chim=None, door=None):
    """Village cottage: stone plinth, timber-framed or rubble walls, steep thatch with thick eaves, chimney."""
    gy = max(b.gy(x, z) for x in range(x0, x1 + 1) for z in range(z0, z1 + 1))
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            for y in range(b.gy(x, z), gy + 1):
                b.put(x, y, z, PLINTH)
    wall_top = gy + 4
    if walls == "timber":
        b.timber_wall("x", z0, x0, x1, gy + 1, wall_top, frame=FRAME, infill=PLASTER)
        b.timber_wall("x", z1, x0, x1, gy + 1, wall_top, frame=FRAME, infill=PLASTER)
        b.timber_wall("z", x0, z0, z1, gy + 1, wall_top, frame=FRAME, infill=PLASTER)
        b.timber_wall("z", x1, z0, z1, gy + 1, wall_top, frame=FRAME, infill=PLASTER)
        gable = PLASTER
    else:
        b.shell(x0, x1, gy + 1, wall_top, z0, z1, PLINTH)
        gable = PLINTH
    b.box(x0 + 1, x1 - 1, gy, gy, z0 + 1, z1 - 1, "spruce_planks")
    b.clear(x0 + 1, x1 - 1, gy + 1, wall_top, z0 + 1, z1 - 1)
    b.gable_roof(x0, x1, z0, z1, wall_top + 1, THATCH, along=ridge, overhang=1, rise=1, gable=gable,
                 ridge="hay_block[axis=x]" if ridge == "x" else "hay_block[axis=z]")
    # thick thatch eaves: a hay course under the lowest roof course
    if ridge == "x":
        for x in range(x0 - 1, x1 + 2):
            b.put(x, wall_top, z0 - 1, "hay_block[axis=x]"); b.put(x, wall_top, z1 + 1, "hay_block[axis=x]")
    else:
        for z in range(z0 - 1, z1 + 2):
            b.put(x0 - 1, wall_top, z, "hay_block[axis=z]"); b.put(x1 + 1, wall_top, z, "hay_block[axis=z]")
    if chim:
        cx, cz = chim
        b.chimney(cx, cz, gy + 1, wall_top + (x1 - x0) // 2 + 4, PLINTH, cap=False, w=1)
    if door:
        axis, face, out, a = door
        b.door(axis, face, out, a, gy + 1, kind="spruce", step="cobblestone")
    # windows with shutters on the long sides
    if ridge == "z":
        for z in range(z0 + 2, z1 - 1, 4):
            b.window("z", x0, "west", z, gy + 2, glass="glass_pane", sill="spruce", shutters="spruce", recess=0)
            b.window("z", x1, "east", z, gy + 2, glass="glass_pane", sill="spruce", shutters="spruce", recess=0)
    else:
        for x in range(x0 + 2, x1 - 1, 4):
            b.window("x", z0, "north", x, gy + 2, glass="glass_pane", sill="spruce", shutters="spruce", recess=0)
            b.window("x", z1, "south", x, gy + 2, glass="glass_pane", sill="spruce", shutters="spruce", recess=0)
    return gy


cottage(45, 53, 166, 176, "z", walls="timber", chim=(49, 175), door=("z", 53, "east", 170))
cottage(54, 64, 182, 190, "x", walls="stone", chim=(63, 186), door=("z", 64, "east", 186))
cottage(20, 28, 186, 196, "z", walls="timber", chim=(24, 195), door=("x", 186, "north", 24))
cottage(36, 46, 197, 204, "x", walls="timber", chim=(37, 200), door=("x", 197, "north", 41))
# garden with a wattle fence, vegetable rows, a hen house and a haystack
gx0, gx1, gz0, gz1 = 38, 50, 178, 192
for x in range(gx0, gx1 + 1):
    for z in range(gz0, gz1 + 1):
        y = b.gy(x, z)
        if x in (gx0, gx1) or z in (gz0, gz1):
            b.put(x, y + 1, z, "spruce_fence" if (x, z) != (gx1, 182) else "spruce_fence_gate[facing=east,open=true]")
        elif z < 184 and x % 2 == 0:
            b.put(x, y, z, "farmland[moisture=7]")
            b.put(x, y + 1, z, rng.choice(["carrots[age=7]", "beetroots[age=3]", "potatoes[age=7]"]))
        elif z < 184:
            b.put(x, y, z, "coarse_dirt")
for x in range(42, 45):
    for z in range(186, 189):
        b.put(x, b.gy(x, z) + 1, z, "spruce_planks" if z != 186 else "spruce_fence")
    b.put(x, b.gy(x, 186) + 2, 187, slab("spruce", "bottom"))
b.put(48, b.gy(48, 187) + 1, 187, "hay_block[axis=y]"); b.put(48, b.gy(48, 187) + 2, 187, "hay_block[axis=y]")
b.put(47, b.gy(47, 187) + 1, 187, "hay_block[axis=x]")
# fields bottom-left: plowed strips, crops and a hedge between plots (plowed rows run diagonally)
for x in range(0, 38):
    for z in range(150, 206):
        if x + (z - 150) * 0.35 > 36 or b.gy(x, z) > G + 1:
            continue
        y = b.gy(x, z)
        band = int((x * 0.7 + z * 0.7) // 7)
        if (x * 0.7 + z * 0.7) % 7 < 0.8:
            b.put(x, y + 1, z, "oak_leaves[distance=1,persistent=true,waterlogged=false]" if rng.random() < 0.7 else None)
            continue
        row = int(x * 0.7 - z * 0.7) % 2
        if band % 3 == 0:
            b.put(x, y, z, "farmland[moisture=7]")
            if row:
                b.put(x, y + 1, z, "wheat[age=7]")
        elif band % 3 == 1:
            b.put(x, y, z, "coarse_dirt" if row else "rooted_dirt")
        else:
            b.put(x, y, z, "farmland[moisture=0]" if row else "dirt")

# ------------------------------------------------------------------ woods: dense, mixed, some autumn birch
KINDS = ["oak"] * 5 + ["birch"] * 3 + ["dark_oak"] * 2 + ["spruce"]


def free(x, z, r):
    g = b.gy(x, z)
    if g > G + 2:
        return False
    for dx in range(-r, r + 1):
        for dz in range(-r, r + 1):
            xx, zz = x + dx, z + dz
            if 0 <= xx < X and 0 <= zz < Z:
                top = b.get(xx, b.gy(xx, zz), zz) or ""
                if not top.startswith(("grass", "podzol", "coarse", "rooted")) or b.get(xx, b.gy(xx, zz) + 1, zz):
                    return False
    return True


zones = [(0, 116, 0, 44, 0.020), (0, 22, 40, 150, 0.030), (86, 116, 60, 175, 0.028), (76, 116, 0, 60, 0.02),
         (0, 50, 145, 165, 0.02), (74, 116, 175, 206, 0.02)]
for x0, x1, z0, z1, dens in zones:
    for _ in range(int((x1 - x0) * (z1 - z0) * dens)):
        x, z = rng.randrange(x0, x1), rng.randrange(z0, z1)
        if free(x, z, 1):
            b.tree(x, z, kind=rng.choice(KINDS))
for _ in range(1400):                                            # undergrowth
    x, z = rng.randrange(X), rng.randrange(Z)
    g = b.gy(x, z)
    if g <= G + 2 and b.get(x, g + 1, z) is None and (b.get(x, g, z) or "").startswith("grass"):
        r = rng.random()
        b.put(x, g + 1, z, "short_grass" if r < 0.6 else "fern" if r < 0.75 else
              rng.choice(["dandelion", "poppy", "oxeye_daisy", "cornflower", "azure_bluet"]) if r < 0.85 else
              "oak_leaves[distance=1,persistent=true,waterlogged=false]")


def main():
    n = b.save(OUT / "rock_castle")
    print(f"{n:,} blocks, {len(b.palette)} block states, {X}x{Y}x{Z} -> {OUT}")


if __name__ == "__main__":
    main()
