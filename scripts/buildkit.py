"""Build kit: write Minecraft builds as code from reusable parts.

This is the "model writes the build" route: a build is a short program that places parts (walls, towers,
crenellations, roofs, windows, terrain...) on a block grid. Parts encode builder technique - depth, trim,
weathered material mixes - so even a quickly written build looks deliberate, not blobby.

    from buildkit import Build, Mix
    b = Build(120, 80, 120)
    wall = Mix({"stone_bricks": 6, "cobblestone": 2, "mossy_stone_bricks": 1})
    b.box(0, 10, 0, 5, 0, 2, wall)
    b.save("out/x/name")            # .npz + .schem (Sponge v2: WorldEdit / Litematica / Axiom)
    b.render("out/x/name", views)   # screenshots with the game's textures

Coordinates: x east, y up, z south. Stairs `facing` = the side the tall back is on.
"""
import gzip
import math
import random
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIRS = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}
OPP = {"east": "west", "west": "east", "north": "south", "south": "north"}


def ns(s):
    return s if s.startswith("minecraft:") else "minecraft:" + s


def stairs(mat, facing, half="bottom"):
    return f"{mat}_stairs[facing={facing},half={half},shape=straight]"


WOODS = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak")


def full_block(mat):
    """The full block that goes with a stairs/slab material: spruce -> spruce_planks, stone_brick -> stone_bricks."""
    if mat in WOODS:
        return mat + "_planks"
    if mat.endswith(("brick", "tile")):
        return mat + "s"
    return mat


def slab(mat, typ="bottom"):
    return f"{mat}_slab[type={typ}]"


def toward(x, z, cx, cz):
    """Horizontal direction from (x, z) toward (cx, cz)."""
    dx, dz = cx - x, cz - z
    if abs(dx) >= abs(dz):
        return "east" if dx > 0 else "west"
    return "south" if dz > 0 else "north"


def pane(kind, axis):
    """A glass pane / bars joined along a wall that runs along x ('x') or z ('z')."""
    return f"{kind}[east=true,west=true]" if axis == "x" else f"{kind}[north=true,south=true]"


class Mix:
    """Weighted random block choice - how builders texture a wall. `low` adds extra blocks near the ground
    (moss, rough stone), fading out by `low_height` blocks above `base_y`."""

    def __init__(self, weights, low=None, low_height=6, base_y=0, seed=None):
        self.w = list(weights.items())
        self.low = list((low or {}).items())
        self.low_height, self.base_y = low_height, base_y
        self.rng = random.Random(seed)

    def __call__(self, x=0, y=0, z=0):
        if self.low:
            t = 1 - min(1, max(0, (y - self.base_y) / self.low_height))
            if self.rng.random() < 0.45 * t:
                return self._pick(self.low)
        return self._pick(self.w)

    def _pick(self, items):
        r = self.rng.random() * sum(w for _, w in items)
        for k, w in items:
            r -= w
            if r <= 0:
                return k
        return items[-1][0]


class Build:
    def __init__(self, X, Y, Z, seed=1):
        self.X, self.Y, self.Z = X, Y, Z
        self.grid = np.full((X, Y, Z), -1, np.int32)
        self.palette, self.index = [], {}
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ basics
    def sid(self, state):
        state = ns(state)
        if state not in self.index:
            self.index[state] = len(self.palette)
            self.palette.append(state)
        return self.index[state]

    def inside(self, x, y, z):
        return 0 <= x < self.X and 0 <= y < self.Y and 0 <= z < self.Z

    def put(self, x, y, z, state):
        x, y, z = int(x), int(y), int(z)
        if self.inside(x, y, z):
            if callable(state):
                state = state(x, y, z)
            self.grid[x, y, z] = -1 if state is None else self.sid(state)

    def get(self, x, y, z):
        x, y, z = int(x), int(y), int(z)
        if self.inside(x, y, z) and self.grid[x, y, z] >= 0:
            return self.palette[self.grid[x, y, z]].replace("minecraft:", "")
        return None

    def solid(self, x, y, z):
        s = self.get(x, y, z)
        return s is not None and not any(t in s for t in ("water", "leaves", "grass[", "short_grass", "fern", "flower"))

    def box(self, x0, x1, y0, y1, z0, z1, state):
        for x in range(int(x0), int(x1) + 1):
            for y in range(int(y0), int(y1) + 1):
                for z in range(int(z0), int(z1) + 1):
                    self.put(x, y, z, state)

    def clear(self, x0, x1, y0, y1, z0, z1):
        self.box(x0, x1, y0, y1, z0, z1, None)

    def shell(self, x0, x1, y0, y1, z0, z1, state, t=1):
        """Hollow box walls `t` thick (no floor/ceiling)."""
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                if min(x - x0, x1 - x, z - z0, z1 - z) < t:
                    for y in range(y0, y1 + 1):
                        self.put(x, y, z, state)

    # ------------------------------------------------------------------ terrain
    def terrain(self, height, top="grass_block[snowy=false]", under="dirt", deep="stone"):
        """Fill the ground: height(x, z) -> surface y (top block sits at that y)."""
        self.ground = np.zeros((self.X, self.Z), int)
        for x in range(self.X):
            for z in range(self.Z):
                h = max(0, min(self.Y - 1, int(round(height(x, z)))))
                self.ground[x, z] = h
                for y in range(0, h):
                    self.put(x, y, z, under if y >= h - 3 else deep)
                self.put(x, h, z, top)

    def gy(self, x, z):
        """Ground surface y at (x, z)."""
        x, z = min(max(int(x), 0), self.X - 1), min(max(int(z), 0), self.Z - 1)
        return int(self.ground[x, z])

    # ------------------------------------------------------------------ parts
    def wall_run(self, x0, z0, x1, z1, y_top, thick, mat, outward, found_from_ground=True, y_base=None):
        """A straight wall from (x0,z0) to (x1,z1) (axis-aligned), `thick` deep going away from `outward`,
        from the ground (or y_base) up to y_top."""
        ox, oz = DIRS[outward]
        cells = []
        if z0 == z1:
            for x in range(min(x0, x1), max(x0, x1) + 1):
                for t in range(thick):
                    cells.append((x, z0 - oz * t))
        else:
            for z in range(min(z0, z1), max(z0, z1) + 1):
                for t in range(thick):
                    cells.append((x0 - ox * t, z))
        for x, z in cells:
            yb = (self.gy(x, z) if found_from_ground else y_base) if y_base is None else y_base
            for y in range(yb, y_top + 1):
                self.put(x, y, z, mat)
        return cells

    def crenellate(self, cells, y, mat, merlon=2, gap=2, height=2, slits=0.0, cap=None, phase=0):
        """Merlons along an ordered row of (x, z) cells: `merlon` wide, `gap` apart, `height` tall."""
        period = merlon + gap
        for i, (x, z) in enumerate(cells):
            if (i + phase) % period < merlon:
                for k in range(height):
                    self.put(x, y + k, z, mat)
                if cap:
                    self.put(x, y + height, z, cap)
                if slits and (i + phase) % period == 0 and self.rng.random() < slits:
                    self.put(x, y, z, None)

    def outer_row(self, x0, x1, z0, z1):
        """Perimeter cells of a rectangle, in order around it (for crenellations / parapets)."""
        cells = [(x, z0) for x in range(x0, x1 + 1)]
        cells += [(x1, z) for z in range(z0 + 1, z1 + 1)]
        cells += [(x, z1) for x in range(x1 - 1, x0 - 1, -1)]
        cells += [(x0, z) for z in range(z1 - 1, z0, -1)]
        return cells

    def slit(self, x, y, z, h=3, axis="x", depth=3, inward=None):
        """Arrow slit / narrow window: 1 wide, h tall, cut `depth` blocks through the wall."""
        dx, dz = DIRS[inward] if inward else (0, 0)
        for d in range(depth):
            for k in range(h):
                self.put(x + dx * d, y + k, z + dz * d, None)

    def round_arch(self, axis, fixed, a0, a1, y0, y_spring, depth=1, inward="north", trim=None):
        """Round (Norman) arch opening from a0..a1 along the wall, sides up to y_spring, semicircular head.
        Cuts `depth` blocks into the wall going `inward`; optional voussoir trim block around the head."""
        w = a1 - a0 + 1
        r = w / 2
        c = (a0 + a1) / 2
        dx, dz = DIRS[inward]
        for d in range(depth):
            for a in range(a0, a1 + 1):
                top = y_spring + int(math.floor(math.sqrt(max(0, r * r - (a - c) ** 2)) - 0.3))
                for y in range(y0, top + 1):
                    if axis == "x":
                        self.put(a, y, fixed + dz * d, None)
                    else:
                        self.put(fixed + dx * d, y, a, None)
        if trim:
            for a in range(a0 - 1, a1 + 2):
                top = y_spring + int(math.floor(math.sqrt(max(0, (r + 1) ** 2 - (a - c) ** 2)) - 0.3))
                if top >= y_spring:
                    pos = (a, top, fixed) if axis == "x" else (fixed, top, a)
                    if self.get(*pos) is not None:
                        self.put(*pos, trim)

    def pick(self, mat):
        """A material spec -> one material name: a string, a list (random choice) or a Mix."""
        if isinstance(mat, (list, tuple)):
            return self.rng.choice(mat)
        if isinstance(mat, Mix):
            return mat()
        return mat

    def gable_roof(self, x0, x1, z0, z1, y0, mat, along="x", overhang=1, rise=1, gable=None, ridge=None,
                   eave=None):
        """Pitched roof of `mat` stairs over the rectangle x0..x1, z0..z1, ridge along `along`.
        `mat` may be a list of stair materials (mixed per block: roof texture). The eave course sits at y0;
        each course steps in one block and up `rise` blocks (rise 2 = steep). `gable` fills the end walls;
        `ridge` caps the ridge (default: slabs); `eave` adds a course of upside-down stairs under the eaves."""
        if along == "x":
            lo, hi, q0, q1 = z0, z1, x0, x1
            faces = ("south", "north")
        else:
            lo, hi, q0, q1 = x0, x1, z0, z1
            faces = ("east", "west")

        def pos(q, y, p):
            return (q, y, p) if along == "x" else (p, y, q)
        k = 0
        while True:
            near, far = lo - overhang + k, hi + overhang - k
            y = y0 + k * rise
            if near > far:
                break
            for q in range(q0 - overhang, q1 + overhang + 1):
                if near == far:
                    self.put(*pos(q, y, near), ridge or slab(self.pick(mat), "bottom"))
                    continue
                for p, face in ((near, faces[0]), (far, faces[1])):
                    for r in range(rise - 1):
                        self.put(*pos(q, y + r, p), full_block(self.pick(mat)))
                    self.put(*pos(q, y + rise - 1, p), stairs(self.pick(mat), face))
                    if k == 0 and eave:
                        self.put(*pos(q, y - 1, p + (1 if p == near else -1)), stairs(eave, faces[1] if p == near else faces[0], "top"))
                if near + 1 == far:
                    self.put(*pos(q, y + rise, near), ridge or slab(self.pick(mat), "bottom"))
                    self.put(*pos(q, y + rise, far), ridge or slab(self.pick(mat), "bottom"))
            if gable is not None:
                for q in (q0, q1):
                    for p in range(max(near + 1, lo), min(far - 1, hi) + 1):
                        for yy in range(y, y + rise):
                            self.put(*pos(q, yy, p), gable)
            if near + 1 >= far:
                break
            k += 1
        return y0 + k * rise

    def oak_tree(self, x, z, h=None, r=3.2, log="oak_log", leaves="oak_leaves"):
        h = h or self.rng.randint(5, 8)
        y0 = self.gy(x, z) + 1
        for y in range(y0, y0 + h):
            self.put(x, y, z, f"{log}[axis=y]")
        cy = y0 + h - 1
        for dx in range(-int(r) - 1, int(r) + 2):
            for dz in range(-int(r) - 1, int(r) + 2):
                for dy in range(-int(r), int(r) + 2):
                    d = math.sqrt(dx * dx + (dy * 1.25) ** 2 + dz * dz)
                    if d <= r and self.get(x + dx, cy + dy, z + dz) is None and self.rng.random() < 0.9:
                        self.put(x + dx, cy + dy, z + dz, f"{leaves}[distance=1,persistent=true,waterlogged=false]")

    def flag(self, x, y, z, h=5, colour="red", length=3, axis="x"):
        for k in range(h):
            self.put(x, y + k, z, "dark_oak_fence")
        for i in range(1, length + 1):
            for k in (h - 2, h - 1):
                if axis == "x":
                    self.put(x + i, y + k, z, f"{colour}_wool" if (i + k) % 3 else "pink_wool")
                else:
                    self.put(x, y + k, z + i, f"{colour}_wool" if (i + k) % 3 else "pink_wool")

    # ------------------------------------------------------------------ output
    def mark_terrain(self):
        """Remember the grid as it is now as 'terrain': save() then also writes <name>_building.schem (only what was
        built after this point - what a survival builder has to place) and <name>_terrain.schem (the ground)."""
        self.terrain_grid = self.grid.copy()

    def save(self, stem):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(stem.with_suffix(".npz"), blocks=self.grid, palette=np.array(self.palette),
                            source="buildkit")
        self.write_schem(stem.with_suffix(".schem"))
        if getattr(self, "terrain_grid", None) is not None:
            # (placements only: a Sponge schematic can't tell "dig this out" from "nothing here")
            built = np.where(self.grid != self.terrain_grid, self.grid, -1)
            self.write_schem(stem.parent / (stem.name + "_building.schem"), grid=built)
            self.write_schem(stem.parent / (stem.name + "_terrain.schem"), grid=self.terrain_grid)
        return int((self.grid >= 0).sum())

    def write_schem(self, path, data_version=3955, grid=None):
        """Sponge schematic v2 (data version 3955 = 1.21.1)."""
        grid = self.grid if grid is None else grid
        X, Y, Z = grid.shape
        pal = ["minecraft:air"] + self.palette
        order = (grid.transpose(1, 2, 0).ravel() + 1).astype(np.int64)  # index = (y*Z + z)*X + x
        data = bytearray()
        for v in order:
            v = int(v)
            while True:
                b = v & 0x7F
                v >>= 7
                data.append(b | (0x80 if v else 0))
                if not v:
                    break

        def s(t):
            b = t.encode()
            return struct.pack(">H", len(b)) + b
        body = b"\x03" + s("Version") + struct.pack(">i", 2)
        body += b"\x03" + s("DataVersion") + struct.pack(">i", data_version)
        body += b"\x02" + s("Width") + struct.pack(">h", X)
        body += b"\x02" + s("Height") + struct.pack(">h", Y)
        body += b"\x02" + s("Length") + struct.pack(">h", Z)
        body += b"\x0b" + s("Offset") + struct.pack(">i", 3) + struct.pack(">3i", 0, 0, 0)
        body += b"\x03" + s("PaletteMax") + struct.pack(">i", len(pal))
        body += b"\x0a" + s("Palette") + b"".join(b"\x03" + s(n) + struct.pack(">i", i) for i, n in enumerate(pal)) + b"\x00"
        body += b"\x07" + s("BlockData") + struct.pack(">i", len(data)) + bytes(data)
        Path(path).write_bytes(gzip.compress(b"\x0a" + s("Schematic") + body + b"\x00"))

    def render(self, stem, views, size=768, grid=None, sky=0, ground_plane=True, sun=(-0.55, 1.0, 0.45),
               shadow=0.5, ao=True):
        """views: list of (name, eye (x,y,z), target (x,y,z), fov). Saves <stem>_<name>.jpg.
        Sun shadows (sun = direction toward the sun, None = flat) and ambient occlusion on by default."""
        sys.path.insert(0, str(HERE))
        from render_pairs import Renderer, SKIES, ground, mesh
        if not hasattr(Build, "_renderer"):
            Build._renderer = Renderer(size)
        R = Build._renderer
        g = self.grid if grid is None else grid
        solid, trans = mesh(g, self.palette, R.blocks, ao=ao)
        if ground_plane:
            gp = ground(self.X, self.Z, 160, R.atlas).reshape(-1, 4, 8)
            cx, cz = gp[:, :, 0].mean(1), gp[:, :, 2].mean(1)
            gp = gp[~((cx > 0) & (cx < self.X) & (cz > 0) & (cz < self.Z))].reshape(-1, 8)
            solid = np.concatenate([solid, gp])
        out = []
        for name, eye, target, fov in views:
            eye, target = np.array(eye, float), np.array(target, float)
            far = np.linalg.norm(eye - target) * 3
            sun_arg = None if sun is None else (sun, (self.X / 2, self.Y / 3, self.Z / 2),
                                                0.75 * float(np.linalg.norm([self.X, self.Y, self.Z])), shadow)
            img = R.render(solid, trans, eye, target, fov, far, *SKIES[sky], sun=sun_arg)
            p = Path(f"{stem}_{name}.jpg")
            img.save(p, quality=92)
            out.append(p)
        return out


# =====================================================================================================
# Detail parts: the techniques builders use to make a build read as real
# =====================================================================================================

def _hip_roof(self, x0, x1, z0, z1, y0, mat, rise=1, overhang=1, kick=True, hip=None, finial=None):
    """Hipped roof (or pyramid when square) over x0..x1, z0..z1: rings of stairs stepping in, full blocks on
    the hip lines (crisp hips), an optional bell-cast kick (slab ring flaring out at the eave) and a finial.
    `mat` may be a list for a textured roof. Returns the top y."""
    if kick:
        for x, z in self.outer_row(x0 - overhang - 1, x1 + overhang + 1, z0 - overhang - 1, z1 + overhang + 1):
            self.put(x, y0, z, slab(self.pick(mat), "bottom"))
    k = 0
    top = y0
    while True:
        ax0, ax1, az0, az1 = x0 - overhang + k, x1 + overhang - k, z0 - overhang + k, z1 + overhang - k
        if ax0 > ax1 or az0 > az1:
            break
        y = y0 + k * rise
        top = y + rise - 1
        if ax0 == ax1 and az0 == az1:
            self.put(ax0, y, az0, full_block(self.pick(mat)))
            top = y
            break
        for x, z in self.outer_row(ax0, ax1, az0, az1):
            for r in range(rise - 1):
                self.put(x, y + r, z, full_block(self.pick(mat)))
            corner = (x in (ax0, ax1)) and (z in (az0, az1))
            line = ax0 == ax1 or az0 == az1
            if corner or line:
                self.put(x, y + rise - 1, z, hip or full_block(self.pick(mat)))
            elif z == az0:
                self.put(x, y + rise - 1, z, stairs(self.pick(mat), "south"))
            elif z == az1:
                self.put(x, y + rise - 1, z, stairs(self.pick(mat), "north"))
            elif x == ax0:
                self.put(x, y + rise - 1, z, stairs(self.pick(mat), "east"))
            else:
                self.put(x, y + rise - 1, z, stairs(self.pick(mat), "west"))
        if ax1 - ax0 <= 1 or az1 - az0 <= 1:
            for x in range(ax0, ax1 + 1):
                for z in range(az0, az1 + 1):
                    self.put(x, y + rise, z, slab(self.pick(mat), "bottom"))
            top = y + rise
            break
        k += 1
    if finial:
        cx, cz = (x0 + x1) // 2, (z0 + z1) // 2
        for i, f in enumerate(finial):
            self.put(cx, top + 1 + i, cz, f)
    return top


def _corbel_table(self, x0, x1, z0, z1, y, mat_stair, console=None):
    """Arched corbel table (the little arches under a projecting parapet): one block outside the rect at y,
    pairs of upside-down stairs back to back form tiny arches; consoles below every other block."""
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    ring = self.outer_row(x0 - 1, x1 + 1, z0 - 1, z1 + 1)
    for i, (x, z) in enumerate(ring):
        corner = x in (x0 - 1, x1 + 1) and z in (z0 - 1, z1 + 1)
        if corner:
            self.put(x, y, z, full_block(self.pick(mat_stair)))
            continue
        along_x = z in (z0 - 1, z1 + 1)
        a = x if along_x else z
        if along_x:
            facing = "west" if a % 2 == 0 else "east"
        else:
            facing = "north" if a % 2 == 0 else "south"
        self.put(x, y, z, stairs(self.pick(mat_stair), facing, "top"))
        if a % 2 == 0:
            self.put(x, y - 1, z, console or stairs(self.pick(mat_stair), toward(x, z, cx, cz), "top"))


def _hoarding(self, x0, x1, z0, z1, y0, h=3, boards=None, post="stripped_spruce_log[axis=y]",
              bracket="spruce", gaps=4):
    """Timber hoarding (covered wooden gallery) one block outside the rect, y0..y0+h-1: vertical boards with
    posts, arrow gaps (dark open trapdoors), and brackets (upside-down stairs) underneath."""
    boards = boards or Mix({"stripped_oak_log[axis=y]": 3, "oak_planks": 2, "stripped_birch_log[axis=y]": 1})
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    ring = self.outer_row(x0 - 1, x1 + 1, z0 - 1, z1 + 1)
    for i, (x, z) in enumerate(ring):
        corner = x in (x0 - 1, x1 + 1) and z in (z0 - 1, z1 + 1)
        out = {"north": "south", "south": "north", "east": "west", "west": "east"}[toward(x, z, cx, cz)]
        for k in range(h):
            if corner or i % 3 == 0:
                self.put(x, y0 + k, z, post)
            elif k == 1 and i % gaps == 2:
                self.put(x, y0 + k, z, f"spruce_trapdoor[facing={out},half=bottom,open=true]")
            else:
                self.put(x, y0 + k, z, boards)
        self.put(x, y0 - 1, z, stairs(bracket, toward(x, z, cx, cz), "top") if i % 2 == 0 else slab(bracket, "top"))
    for x in range(x0, x1 + 1):  # gallery floor
        for z in range(z0, z1 + 1):
            if self.get(x, y0 - 1, z) is None:
                self.put(x, y0 - 1, z, f"{bracket}_planks")


def _window(self, axis, face, outward, a, y, w=1, h=2, glass="glass_pane", recess=1, sill="spruce",
            shutters="spruce", lintel=None, frame=None):
    """Recessed window in a wall whose outer surface is at `face` (z for axis 'x', x for axis 'z'):
    panes set `recess` blocks back, a stair sill outside, open trapdoor shutters, optional lintel/frame."""
    ox, oz = DIRS[outward]
    inward = OPP[outward]

    def at(aa, yy, d):
        return (aa, yy, face - oz * d) if axis == "x" else (face - ox * d, yy, aa)
    for aa in range(a, a + w):
        for yy in range(y, y + h):
            for d in range(recess):
                self.put(*at(aa, yy, d), None)
            self.put(*at(aa, yy, recess), pane(glass, axis) if glass else None)
        if sill:
            self.put(*at(aa, y - 1, -1), stairs(sill, inward, "top") if "_" not in sill else sill)
    if lintel:
        for aa in range(a - 1, a + w + 1):
            self.put(*at(aa, y + h, 0), lintel)
    if frame:
        for yy in range(y, y + h):
            self.put(*at(a - 1, yy, 0), frame)
            self.put(*at(a + w, yy, 0), frame)
    if shutters:
        for aa in (a - 1, a + w):
            for yy in range(y, y + h):
                self.put(*at(aa, yy, -1), f"{shutters}_trapdoor[facing={outward},half=bottom,open=true]")


def _door(self, axis, face, outward, a, y, kind="spruce", width=1, arch=None, step=None):
    """Door(s) set into a wall at `face`, with an optional round arch head of `arch` blocks and a step."""
    ox, oz = DIRS[outward]
    for i, aa in enumerate(range(a, a + width)):
        hinge = "left" if (i == 0) else "right"
        pos = lambda yy: (aa, yy, face) if axis == "x" else (face, yy, aa)
        self.put(*pos(y), f"{kind}_door[facing={outward},half=lower,hinge={hinge},open=false]")
        self.put(*pos(y + 1), f"{kind}_door[facing={outward},half=upper,hinge={hinge},open=false]")
        if step:
            sp = (aa, y - 1, face + oz) if axis == "x" else (face + ox, y - 1, aa)
            if self.get(*sp) is None or self.get(*sp).startswith(("grass", "dirt", "coarse")):
                self.put(*sp, stairs(step, OPP[outward]))
    if arch:
        for aa in range(a - 1, a + width + 1):
            pos = (aa, y + 2, face) if axis == "x" else (face, y + 2, aa)
            self.put(*pos, arch)
        if width >= 2:
            for aa, f in ((a, OPP.get(outward)), (a + width - 1, None)):
                pass


def _timber_wall(self, axis, face, a0, a1, y0, y1, frame="dark_oak_log", infill="white_terracotta",
                 post_every=3, rail=True, braces="dark_oak"):
    """Timber-framed wall in the plane `face`: posts every few blocks, sill/top beams, a mid rail, stair
    braces in some panels and plaster infill."""
    ax = "x" if axis == "x" else "z"
    for aa in range(a0, a1 + 1):
        for yy in range(y0, y1 + 1):
            pos = (aa, yy, face) if axis == "x" else (face, yy, aa)
            post = (aa - a0) % post_every == 0 or aa == a1
            if post:
                self.put(*pos, f"{frame}[axis=y]")
            elif yy in (y0, y1) or (rail and yy == (y0 + y1) // 2 + 1):
                self.put(*pos, f"{frame}[axis={ax}]")
            else:
                self.put(*pos, infill)
    if braces:
        for aa in range(a0, a1, post_every):
            if self.rng.random() < 0.6 and aa + 1 < a1:
                pos = (aa + 1, y0 + 1, face) if axis == "x" else (face, y0 + 1, aa + 1)
                f = ("west" if axis == "x" else "north")
                self.put(*pos, stairs(braces, f, "bottom"))


def _chimney(self, x, z, y0, y1, mat, cap=None, smoke=True, w=2):
    """Chimney stack w x w from y0 to y1, corbelled cap, a lit campfire inside for smoke."""
    for yy in range(y0, y1 + 1):
        for dx in range(w):
            for dz in range(w):
                self.put(x + dx, yy, z + dz, mat)
    if cap is not False:
        for dx in range(-1, w + 1):
            for dz in range(-1, w + 1):
                if dx in (-1, w) or dz in (-1, w):
                    self.put(x + dx, y1, z + dz, cap or slab("stone_brick", "top"))
    if smoke:
        self.put(x, y1, z, "campfire[facing=north,lit=true,signal_fire=false]")


def _bush(self, x, z, r=1.4, leaves="oak_leaves", y=None):
    y = self.gy(x, z) + 1 if y is None else y
    for dx in range(-2, 3):
        for dy in range(0, 3):
            for dz in range(-2, 3):
                if math.sqrt(dx * dx + (dy * 1.5) ** 2 + dz * dz) <= r and self.rng.random() < 0.85:
                    if self.get(x + dx, y + dy, z + dz) is None:
                        self.put(x + dx, y + dy, z + dz, f"{leaves}[distance=1,persistent=true,waterlogged=false]")


def _tree(self, x, z, kind="oak", h=None, r=None):
    """Hand-shaped trees: oak (round crown), birch (tall narrow), spruce (cone), dark_oak (wide, thick)."""
    g = self.gy(x, z) + 1
    if kind == "spruce":
        h = h or self.rng.randint(8, 12)
        for y in range(g, g + h):
            self.put(x, y, z, "spruce_log[axis=y]")
        for k in range(h - 2):
            rad = max(0.6, (h - 2 - k) / (h - 2) * 3.2) if k % 2 == 0 else max(0.5, (h - 2 - k) / (h - 2) * 2.4)
            yy = g + 2 + k
            for dx in range(-4, 5):
                for dz in range(-4, 5):
                    if math.hypot(dx, dz) <= rad and self.get(x + dx, yy, z + dz) is None:
                        self.put(x + dx, yy, z + dz, "spruce_leaves[distance=1,persistent=true,waterlogged=false]")
        self.put(x, g + h, z, "spruce_leaves[distance=1,persistent=true,waterlogged=false]")
        return
    h = h or {"birch": self.rng.randint(6, 9), "dark_oak": self.rng.randint(6, 8)}.get(kind, self.rng.randint(5, 8))
    r = r or {"birch": 2.3, "dark_oak": 4.2}.get(kind, 3.3)
    trunk = 2 if kind == "dark_oak" else 1
    for y in range(g, g + h):
        for dx in range(trunk):
            for dz in range(trunk):
                self.put(x + dx, y, z + dz, f"{kind}_log[axis=y]")
    # a couple of branches
    for _ in range(2 if kind != "birch" else 0):
        bx, bz = self.rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
        for k in range(1, 3):
            self.put(x + bx * k, g + h - 2 + k // 2, z + bz * k, f"{kind}_log[axis={'x' if bx else 'z'}]")
    cy = g + h - 1
    leaves = f"{kind}_leaves" if kind != "azalea" else "azalea_leaves"
    for dx in range(-int(r) - 2, int(r) + 3):
        for dz in range(-int(r) - 2, int(r) + 3):
            for dy in range(-int(r), int(r) + 2):
                stretch = 1.6 if kind == "birch" else 1.15
                d = math.sqrt(dx * dx + (dy / stretch) ** 2 * (1 if dy < 0 else 1.6) + dz * dz)
                lumpy = r + 0.6 * math.sin(dx * 1.7 + dz * 1.3 + dy)
                if d <= lumpy and self.rng.random() < 0.92 and self.get(x + dx, cy + dy, z + dz) is None:
                    self.put(x + dx, cy + dy, z + dz, f"{leaves}[distance=1,persistent=true,waterlogged=false]")


def _path(self, points, width=3, mix=None, edge=None):
    """A worn path along a polyline of (x, z): mixed path blocks on the ground, ragged edges."""
    mix = mix or Mix({"dirt_path": 5, "coarse_dirt": 2, "rooted_dirt": 1, "gravel": 1, "packed_mud": 1})
    edge = edge or Mix({"coarse_dirt": 2, "grass_block[snowy=false]": 3, "dirt_path": 1, "podzol[snowy=false]": 1})
    for (xa, za), (xb, zb) in zip(points, points[1:]):
        n = int(max(abs(xb - xa), abs(zb - za))) + 1
        for i in range(n):
            t = i / max(n - 1, 1)
            cx, cz = xa + (xb - xa) * t, za + (zb - za) * t
            for dx in range(-width, width + 1):
                for dz in range(-width, width + 1):
                    d = math.hypot(dx, dz)
                    x, z = int(round(cx + dx)), int(round(cz + dz))
                    if not (0 <= x < self.X and 0 <= z < self.Z):
                        continue
                    y = self.gy(x, z)
                    cur = self.get(x, y, z) or ""
                    if not cur.startswith(("grass_block", "dirt", "coarse", "podzol", "rooted", "packed_mud", "gravel")):
                        continue
                    if d <= width / 2:
                        self.put(x, y, z, mix)
                        if self.get(x, y + 1, z) and "leaves" not in self.get(x, y + 1, z):
                            self.put(x, y + 1, z, None)
                    elif d <= width / 2 + 1 and self.rng.random() < 0.5:
                        self.put(x, y, z, edge)


Build.hip_roof = _hip_roof
Build.corbel_table = _corbel_table
Build.hoarding = _hoarding
Build.window = _window
Build.door = _door
Build.timber_wall = _timber_wall
Build.chimney = _chimney
Build.bush = _bush
Build.tree = _tree
Build.path = _path
