"""Block-by-block accuracy of a generated build against the true build it was made from.

The benchmark renders a real build (render_pairs.py), runs the pipeline on that picture, and compares the
pipeline's build with the real one. Because the answer is known, the score is objective - no judging pictures.

Alignment: the generated build may come out turned, shifted or a little off in size. It is aligned over the
4 quarter turns (and a mirror), a uniform scale from the footprint ratio (+-10%) and small shifts, keeping
the best overlap. Size is scored separately ("size"), so a build that is right but 10% too big still gets
credit for shape and materials, while a build missing its top is not stretched to hide it.

Scores (0..1, higher is better):
  size       how close the bounding box is (1 = same size on every axis)
  shape      F1 of filled cells, counting a block as right if the other build has one in the same cell or
             a face-neighbour; strict block-exact IoU is reported as "iou" for reference
  surface    the same F1 for the outside surfaces only (walls/roof skin, ignores interiors)
  material   each true block vs the nearest generated block: same material family (oak / spruce / cobblestone
             / stone_brick ...)
  colour     same pairs: 1 - mean texture colour difference / 50 (Lab), so near-misses get credit
  kind       same pairs: same kind of block (full / stairs / slab / fence / glass / door ...)
  roof       roof type matches (flat / gable / hip / shed / other, from mine_shapes), minus pitch error
  overall    weighted mean

Run: python scripts/accuracy.py <generated.npz> <true.npz> [--json]
     python scripts/accuracy.py --selftest       (sanity checks on corpus builds)
"""
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_patterns import GROUND, base_name  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "studio" / "data" / "mc" / "textures" / "block"
# roof and surface weigh most: they are what a viewer sees, and a missing roof is only a few % of the blocks
WEIGHTS = {"size": 0.1, "shape": 0.1, "surface": 0.25, "material": 0.15, "colour": 0.1, "kind": 0.1, "roof": 0.2}
KINDS = (("stairs", "stairs"), ("slab", "slab"), ("fence_gate", "fence"), ("fence", "fence"), ("_wall", "wall"),
         ("trapdoor", "trapdoor"), ("door", "door"), ("pane", "glass"), ("glass", "glass"), ("leaves", "leaves"),
         ("button", "small"), ("torch", "small"), ("lantern", "small"), ("carpet", "carpet"))
MATERIAL_STRIP = ("_stairs", "_slab", "_wall", "_fence_gate", "_fence", "_trapdoor", "_door", "_button",
                  "_pressure_plate", "_pane", "_sign", "_wall_sign")


def kind(n):
    return next((k for t, k in KINDS if t in n), "full")


def material(n):
    """oak_stairs -> oak, stripped_spruce_log -> spruce, stone_brick_slab -> stone_brick, bricks -> brick."""
    m = n
    for s in MATERIAL_STRIP:
        if m.endswith(s):
            m = m[: -len(s)]
            break
    m = m.replace("stripped_", "")
    for s in ("_planks", "_log", "_wood", "_hyphae", "_stem"):
        if m.endswith(s):
            m = m[: -len(s)]
    if m.endswith("bricks"):
        m = m[:-1]
    if m.endswith("_block") and m not in ("grass_block",):
        m = m[: -len("_block")]
    return m


def _lab(rgb):
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


@lru_cache(maxsize=None)
def tex_lab(n):
    m = material(n)
    for cand in (n, n + "_side", m + "_planks", m + "_log", m, m + "s", m + "_block", n + "_top", m + "_top"):
        f = TEX / f"{cand}.png"
        if f.exists():
            px = np.asarray(Image.open(f).convert("RGBA")).astype(float)[:16]
            rgb = px[..., :3][px[..., 3] > 0]
            if len(rgb):
                return tuple(_lab(rgb).mean(0))
    return None


def load(path):
    d = np.load(path)
    blocks, palette = d["blocks"], [str(s) for s in d["palette"]]
    names = [base_name(s) for s in palette]
    # drop terrain: ground blocks and anything else below the lowest non-ground layer don't count
    ground = np.array([n in GROUND for n in names] + [True])
    b = np.where(ground[np.where(blocks >= 0, blocks, len(names))], -1, blocks)
    occ = np.argwhere(b >= 0)
    if not len(occ):
        return b, names
    lo, hi = occ.min(0), occ.max(0) + 1
    return b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], names


def transforms(b):
    """The 8 horizontal orientations (4 quarter turns, with and without a mirror) of a [x, y, z] grid."""
    out = []
    for mirror in (False, True):
        g = b[::-1] if mirror else b
        for k in range(4):
            out.append(((k, mirror), np.rot90(g, k, axes=(0, 2))))
    return out


def resize(b, shape):
    """Nearest-neighbour resize of a label grid to `shape`."""
    idx = [np.minimum((np.arange(n) * b.shape[i] / n).astype(int), b.shape[i] - 1) for i, n in enumerate(shape)]
    return b[np.ix_(*idx)]


def place(b, shape, off):
    """b in a grid of `shape`, shifted by off (x, z); y always starts at 0 (both sit on the ground)."""
    g = np.full(shape, -1, b.dtype)
    xs, zs = off
    sx, sy, sz = b.shape
    X, Y, Z = shape
    ax0, ax1 = max(0, xs), min(X, xs + sx)
    az0, az1 = max(0, zs), min(Z, zs + sz)
    ay1 = min(Y, sy)
    if ax1 > ax0 and az1 > az0:
        g[ax0:ax1, :ay1, az0:az1] = b[ax0 - xs:ax1 - xs, :ay1, az0 - zs:az1 - zs]
    return g


def surface(occ):
    pad = np.pad(occ, 1)
    lab, _ = ndimage.label(~pad)
    outside = (lab == lab[0, 0, 0])
    near_out = ndimage.binary_dilation(outside, ndimage.generate_binary_structure(3, 1))[1:-1, 1:-1, 1:-1]
    return occ & near_out


def align(pred, true):
    """Best orientation, uniform scale and shift of pred onto true's grid, by occupancy IoU.

    Scale is uniform (proportions kept), starting from the footprint ratio: a build that is the right size
    but missing its top stays missing its top instead of being stretched to fit."""
    T = true >= 0
    best = (-1, None, None)
    for key, p in transforms(pred):
        s0 = math.sqrt(true.shape[0] * true.shape[2] / max(p.shape[0] * p.shape[2], 1))
        for s in (s0 * 0.9, s0, s0 * 1.1):
            shp = tuple(max(1, round(n * s)) for n in p.shape)
            q = resize(p, shp) if shp != p.shape else p
            cx, cz = (true.shape[0] - q.shape[0]) // 2, (true.shape[2] - q.shape[2]) // 2
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    g = place(q, true.shape, (cx + dx, cz + dz))
                    P = g >= 0
                    iou = (P & T).sum() / max((P | T).sum(), 1)
                    if iou > best[0]:
                        best = (iou, g, key)
    return best


def roof_of(b, names):
    from mine_patterns import roles
    from mine_shapes import roof_stats
    pal = ["minecraft:" + n for n in names]
    try:
        _, R = roles(b, pal)
        wl = R["wall"] | R["corner"] | R["base"] | R["frame"]
        if not wl.any():
            return None
        ylow = int(np.argmax(wl.any((0, 2))))
        return roof_stats(b, names, R, b >= 0, ylow)
    except Exception:
        return None


def score(pred_path, true_path):
    tb, tn = load(true_path)
    pb, pn = load(pred_path)
    out = {}
    if (tb >= 0).sum() == 0 or (pb >= 0).sum() == 0:
        return {k: 0.0 for k in list(WEIGHTS) + ["overall"]}
    # size: compare sorted horizontal extents (orientation-free) and height
    th, ph = sorted((tb.shape[0], tb.shape[2])), sorted((pb.shape[0], pb.shape[2]))
    ratios = [min(a, b) / max(a, b) for a, b in zip(th + [tb.shape[1]], ph + [pb.shape[1]])]
    out["size"] = float(np.prod(ratios) ** (1 / 3))
    iou, g, key = align(pb, tb)
    out["iou"] = float(iou)  # strict, block-exact (diagnostic only)
    P, T = g >= 0, tb >= 0
    # tolerant: a block counts as right if the other build has one in the same cell or a face-neighbour
    TOL = 1.0
    dP, iP = ndimage.distance_transform_edt(~P, return_indices=True)
    dT = ndimage.distance_transform_edt(~T)
    rec = (dP[T] <= TOL).mean()
    prec = (dT[P] <= TOL).mean()
    out["shape"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    sp, st = surface(P), surface(T)
    dsp, dst = ndimage.distance_transform_edt(~sp), ndimage.distance_transform_edt(~st)
    prec = (dst[sp] <= TOL).mean() if sp.any() else 0.0
    rec = (dsp[st] <= TOL).mean() if st.any() else 0.0
    out["surface"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    # materials: every true block against the nearest generated block (if one is within reach)
    hit = T & (dP <= TOL)
    if hit.any():
        ti = tb[hit]
        near = tuple(ix[hit] for ix in iP)
        pi = g[near]
        out["material"] = float(np.mean([material(pn[a]) == material(tn[b]) for a, b in zip(pi, ti)]))
        out["kind"] = float(np.mean([kind(pn[a]) == kind(tn[b]) for a, b in zip(pi, ti)]))
        d = []
        for a, b in zip(pi, ti):
            la, lb = tex_lab(pn[a]), tex_lab(tn[b])
            if la is not None and lb is not None:
                d.append(math.dist(la, lb))
        out["colour"] = float(max(0.0, 1 - np.mean(d) / 50)) if d else 0.0
    else:
        out["material"] = out["kind"] = out["colour"] = 0.0
    rt, rp = roof_of(tb, tn), roof_of(pb, pn)
    if rt and rp:
        out["roof"] = float((rt["kind"] == rp["kind"]) * (1 - min(1, abs(rt["pitch"] - rp["pitch"]) / 2)))
        out["roof_kind"] = [rp["kind"], rt["kind"]]
    else:
        out["roof"] = 0.0
    out["overall"] = float(sum(w * out[k] for k, w in WEIGHTS.items()))
    out["orientation"] = list(key)
    return out


# ------------------------------------------------------------------------------------------- self-test

def _save(path, blocks, names):
    np.savez_compressed(path, blocks=blocks, palette=np.array(["minecraft:" + n for n in names]), source="test")


def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    good = (ROOT / "data" / "good_builds.txt").read_text().split()
    picks = [ROOT / "corpus" / "builds" / f"{s}.npz" for s in rng.choice(good, 5, replace=False)]
    tmp = Path(tempfile.mkdtemp())
    rows = []
    for f in picks:
        b, names = load(f)
        _save(tmp / "true.npz", b, names)
        cases = {"identical": (b, names),
                 "turned+mirrored": (np.rot90(b[::-1], 1, axes=(0, 2)).copy(), names),
                 "10% bigger": (resize(b, tuple(max(1, round(s * 1.1)) for s in b.shape)), names)}
        # swap every block for the spruce/stone version: materials wrong, shape right
        swap = [n.replace("oak", "spruce").replace("cobblestone", "stone_bricks").replace("birch", "dark_oak")
                for n in names]
        cases["materials swapped"] = (b, swap)
        # roof gone: cut everything above 60% of the height
        cut = b.copy(); cut[:, int(b.shape[1] * 0.6):] = -1
        cases["top 40% cut off"] = (cut, names)
        # solid box of the main block, same size: the 'no effort' baseline
        main = np.bincount(b[b >= 0]).argmax()
        cases["solid box"] = (np.full(b.shape, main, b.dtype), names)
        other = picks[(picks.index(f) + 1) % len(picks)]
        ob, on = load(other)
        cases["different build"] = (ob, on)
        for name, (bb, nn) in cases.items():
            _save(tmp / "pred.npz", bb, nn)
            s = score(tmp / "pred.npz", tmp / "true.npz")
            rows.append((name, s))
    keys = list(WEIGHTS) + ["overall"]
    print(f"{'case':20s} " + " ".join(f"{k[:8]:>8s}" for k in keys))
    for case in dict.fromkeys(n for n, _ in rows):
        vals = [s for n, s in rows if n == case]
        print(f"{case:20s} " + " ".join(f"{np.mean([v[k] for v in vals]):8.2f}" for k in keys))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        s = score(sys.argv[1], sys.argv[2])
        print(json.dumps(s, indent=1) if "--json" in sys.argv else
              "  ".join(f"{k} {v:.2f}" for k, v in s.items() if isinstance(v, float)))
