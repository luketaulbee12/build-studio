"""Small test structures for the in-game auto-builder smoke test (each fits a survival inventory).

test_cottage   orientation + attachments: stair roof both ways, door, glass panes, wall torches, hanging lantern,
               ladder, trapdoor shutters, slab porch, fence posts, flower pot, carpet
test_bridge    reach + scaffolding: two towers joined by a high arched bridge, an overhanging balcony, a lantern
               hanging under the bridge (needs a dirt chain / pillar and clean-up)
Run: python scripts/builds/test_builds.py -> out/test_builds/*.schem
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from buildkit import Build, slab, stairs  # noqa: E402

OUT = ROOT / "out" / "test_builds"


def cottage():
    b = Build(13, 12, 11)
    # stone floor + plinth, spruce frame, oak plank walls
    b.box(1, 11, 0, 0, 1, 9, "cobblestone")
    for x in range(1, 12):
        for z in range(1, 10):
            if x in (1, 11) or z in (1, 9):
                for y in range(1, 5):
                    corner = x in (1, 11) and z in (1, 9)
                    b.put(x, y, z, "spruce_log[axis=y]" if corner else "oak_planks")
    b.box(2, 10, 0, 0, 2, 8, "spruce_planks")
    # door (front, z=9), windows with panes and trapdoor shutters
    b.put(6, 1, 9, "oak_door[facing=south,half=lower,hinge=left,open=false]")
    b.put(6, 2, 9, "oak_door[facing=south,half=upper,hinge=left,open=false]")
    for x in (3, 9):
        b.put(x, 2, 9, "glass_pane[east=true,west=true]"); b.put(x, 3, 9, "glass_pane[east=true,west=true]")
        b.put(x - 1, 3, 10, "spruce_trapdoor[facing=south,half=bottom,open=true]")
        b.put(x + 1, 3, 10, "spruce_trapdoor[facing=south,half=bottom,open=true]")
    for z in (3, 7):
        b.put(1, 2, z, "glass_pane[north=true,south=true]"); b.put(11, 2, z, "glass_pane[north=true,south=true]")
    # wall torches beside the door, lantern hanging from the porch roof beam
    b.put(5, 3, 10, "wall_torch[facing=south]"); b.put(7, 3, 10, "wall_torch[facing=south]")
    # porch: slab floor, fence posts, slab roof
    for x in range(4, 9):
        b.put(x, 0, 10, slab("spruce", "top"))
        b.put(x, 5, 10, slab("spruce", "bottom"))
    for x in (4, 8):
        for y in range(1, 5):
            b.put(x, y, 10, "spruce_fence")
    b.put(6, 4, 10, "lantern[hanging=true]")
    # interior: ladder up to a loft, carpet, flower pot, crafting table
    for y in range(1, 5):
        b.put(10, y, 2, "ladder[facing=west]")
    b.box(7, 10, 4, 4, 2, 4, "spruce_planks")
    b.put(3, 1, 3, "red_carpet"); b.put(4, 1, 3, "red_carpet")
    b.put(3, 1, 7, "crafting_table"); b.put(4, 1, 7, "flower_pot")
    # stair gable roof, both slopes, and a chimney
    b.gable_roof(1, 11, 1, 9, 5, "spruce", along="x", overhang=1, rise=1, gable="oak_planks")
    for y in range(1, 10):
        b.put(10, y, 6, "cobblestone") if y > 4 else None
    return b


def bridge():
    b = Build(22, 16, 9)
    for x0 in (1, 16):
        for x in range(x0, x0 + 5):
            for z in range(2, 7):
                edge = x in (x0, x0 + 4) or z in (2, 6)
                for y in range(0, 12):
                    if edge or y == 0:
                        b.put(x, y, z, "stone_bricks")
        for x in range(x0, x0 + 5):
            for z in (2, 6):
                b.put(x, 12, z, "stone_brick_wall[up=true]" if (x + z) % 2 else "stone_bricks")
    # arched bridge between the towers at y=9..10, nothing under it
    for x in range(6, 16):
        for z in range(3, 6):
            b.put(x, 9, z, "spruce_planks")
        b.put(x, 10, 3, "spruce_fence"); b.put(x, 10, 5, "spruce_fence")
        b.put(x, 8, 4, stairs("stone_brick", "west" if x < 11 else "east", "top"))
    b.put(10, 7, 4, "lantern[hanging=true]")
    # overhanging balcony on the east tower
    for x in range(16, 21):
        b.put(x, 6, 7, slab("spruce", "top"))
        b.put(x, 7, 8, "spruce_fence")
    # doors into the towers at bridge level
    for x, f in ((5, "east"), (16, "west")):
        b.put(x, 10, 4, f"spruce_door[facing={f},half=lower,hinge=left,open=false]")
        b.put(x, 11, 4, f"spruce_door[facing={f},half=upper,hinge=left,open=false]")
    return b


def main():
    for name, fn in (("test_cottage", cottage), ("test_bridge", bridge)):
        b = fn()
        n = b.save(OUT / name)
        print(f"{name}: {n} blocks, {len(b.palette)} states")


if __name__ == "__main__":
    main()
