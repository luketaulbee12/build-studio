"""Learn the *shape* habits of real builders from the corpus (corpus/builds/*.npz), next to the block-choice
habits in mine_patterns.py. Per real building (same filter as mine_patterns):

  roof     type (flat / gable / hip / shed / other), pitch (blocks up per block across), ridge along the long
           side or not, overhang past the walls, what the roof surface is made of (stairs / slabs / full)
  windows  glass openings in the outside walls: width, height, sill (rows above the lowest wall row, the same
           y0 detail.py uses), gap between windows on one wall, margin to the wall end, storey height,
           how much of the wall is glass
  doors    how many, single or double, where along the wall, on the long wall or not, lintel block
  mixing   which other blocks builders mix into the main wall block, how much, and how (scattered noise,
           horizontal bands, or patches)
  tops     how wall tops are finished: battlements (merlon / gap widths), a rim of a different block, slabs,
           stairs, walls/fences, or nothing

Everything is bucketed by footprint (short side) where size matters. Saves data/learned_shapes.json.
Run: python scripts/mine_shapes.py [--limit N] [--good]   (--good: data/good_builds.txt only -> learned_shapes_good.json)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_patterns import GROUND, base_name, build_files, is_building, is_full, roles  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "learned_shapes.json"
SIZE_BUCKETS = ((0, 5, "tiny (<=5)"), (6, 8, "small (6-8)"), (9, 12, "medium (9-12)"), (13, 999, "large (13+)"))


def bucket(short):
    return next(lbl for lo, hi, lbl in SIZE_BUCKETS if lo <= short <= hi)


def runs(mask1d):
    """(start, length) of True runs."""
    m = np.concatenate([[False], mask1d, [False]]).astype(np.int8)
    d = np.diff(m)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(s, e - s))


def outside_air(solid):
    pad = np.pad(~solid, 1, constant_values=True)
    lab, _ = ndimage.label(pad)
    return (lab == lab[0, 0, 0])[1:-1, 1:-1, 1:-1]


def category(n, main):
    if n == main:
        return "same as wall"
    if "slab" in n:
        return "slab"
    if "stairs" in n:
        return "stairs"
    if n.endswith("_wall") or "fence" in n:
        return "wall/fence"
    if "trapdoor" in n:
        return "trapdoor"
    if is_full(n):
        return "other full block"
    return "other"


# ------------------------------------------------------------------------------------------------ roof

def roof_stats(blocks, names, R, solid, ylow):
    wallish = R["wall"] | R["corner"] | R["base"] | R["frame"]
    F = wallish.any(1)  # footprint columns
    if F.sum() < 9:
        return None
    xs, zs = np.nonzero(F)
    x0, x1, z0, z1 = xs.min(), xs.max(), zs.min(), zs.max()
    W, D = x1 - x0 + 1, z1 - z0 + 1
    # eave: typical top of the wall columns on the footprint boundary
    edge = F & ~ndimage.binary_erosion(F)
    wall_top = np.where(wallish.any(1), wallish.shape[1] - 1 - np.argmax(wallish[:, ::-1], 1), -1)
    # (low percentile: gable-end walls run up to the ridge and would lift a median)
    eave = int(np.percentile(wall_top[edge], 20))
    # heightmap over the footprint box, from building blocks only (no grass/ground, torches, flowers...)
    keep = np.array([(is_full(n) or "stairs" in n or "slab" in n) and n not in GROUND for n in names] + [False])
    roofy = keep[np.where(blocks >= 0, blocks, len(names))]
    top = np.where(roofy.any(1), roofy.shape[1] - 1 - np.argmax(roofy[:, ::-1], 1), -1)
    H = top[x0:x1 + 1, z0:z1 + 1].astype(float)
    Fm = F[x0:x1 + 1, z0:z1 + 1] & (H >= 0)
    H[~Fm] = np.nan
    if not Fm.any():
        return None
    in_fp = np.zeros_like(F)
    in_fp[x0:x1 + 1, z0:z1 + 1] = Fm
    tops_n = [names[blocks[x, top[x, z], z]] for x, z in zip(*np.nonzero(in_fp)) if top[x, z] > eave]
    stair_share = sum("stairs" in n for n in tops_n) / max(len(tops_n), 1)
    hmax = round(float(np.nanpercentile(H, 95)))  # not the max: chimneys and towers poke above the roof
    rise = hmax - eave
    # overhang: solid blocks above (eave - 1) whose column is outside the wall box
    above = roofy[:, max(eave - 1, 0):, :].any(1)
    oh = []
    for axis_cols, lo, hi in ((np.nonzero(above.any(1))[0], x0, x1), (np.nonzero(above.any(0))[0], z0, z1)):
        if len(axis_cols):
            oh += [max(0, lo - axis_cols.min()), max(0, axis_cols.max() - hi)]
    overhang = int(np.median(oh)) if oh else 0
    # shape: how the heightmap varies along x vs along z
    with np.errstate(all="ignore"):
        gx = np.nanmean(np.abs(np.diff(H, axis=0))) if W > 1 else 0.0
        gz = np.nanmean(np.abs(np.diff(H, axis=1))) if D > 1 else 0.0
    gx, gz = (0.0 if np.isnan(g) else g for g in (gx, gz))
    spread = np.nanmax(H) - np.nanmin(H)
    # share of neighbouring columns at the same height: ~1 for flat or stepped-flat roofs, ~0.5 for a gable
    # (level along the ridge), low for a hip
    pairs = np.concatenate([np.diff(H, axis=0).ravel(), np.diff(H, axis=1).ravel()])
    pairs = pairs[~np.isnan(pairs)]
    level = float(np.mean(pairs == 0)) if len(pairs) else 1.0
    # (spread over the wall footprint alone is not a test: a small roof's lowest stair ring overhangs it)
    if rise <= 1 or (level >= 0.75 and stair_share < 0.3) or (spread == 0 and stair_share < 0.3):
        kind, pitch, ridge_long = "flat", 0.0, None
    else:
        lo_g, hi_g = sorted((gx, gz))
        along = 0 if gx > gz else 1  # axis the height changes along (across the ridge)
        prof = np.nanmax(H, axis=1 - along)  # height profile across the ridge
        prof = prof[~np.isnan(prof)]
        peak = int(np.argmax(prof))
        n = len(prof)
        if lo_g < 0.25 * hi_g:
            kind = "shed" if peak in (0, n - 1) and abs(prof[0] - prof[-1]) >= 2 else "gable"
        elif lo_g > 0.5 * hi_g:
            kind = "hip"
        else:
            kind = "other"
        half = (n - 1) / (1 if kind == "shed" else 2)
        pitch = round(float(rise / max(half, 1)), 2)
        span_axis_len = W if along == 0 else D
        ridge_long = bool(span_axis_len == min(W, D)) if W != D else None
    # what the roof surface is made of: top solid block of footprint columns above the eave
    surf = Counter()
    for x, z in zip(*np.nonzero(F)):
        y = top[x, z]
        if y > eave:
            n_ = names[blocks[x, y, z]]
            surf["stairs" if "stairs" in n_ else "slab" if "slab" in n_ else "full" if is_full(n_) else "other"] += 1
    return {"kind": kind, "pitch": pitch, "rise": int(rise), "ridge_long": ridge_long, "overhang": overhang,
            "surface": surf, "short": int(min(W, D)), "long": int(max(W, D)), "eave": eave}


# --------------------------------------------------------------------------------------- windows/doors

def plane_of(comp):
    """(axis, coord) of the vertical plane a component lies in, or None. axis 0: constant x, 2: constant z."""
    xs, zs = comp[:, 0], comp[:, 2]
    if xs.min() == xs.max() and zs.max() > zs.min():
        return 0, int(xs[0])
    if zs.min() == zs.max() and xs.max() > xs.min():
        return 2, int(zs[0])
    if xs.min() == xs.max() and zs.min() == zs.max():
        return "pt", (int(xs[0]), int(zs[0]))
    return None


def window_door_stats(blocks, names, R, solid, outside, ylow, footprint):
    names_a = np.array(names + ["air"])
    nm = names_a[np.where(blocks >= 0, blocks, len(names))]
    glass = np.char.find(nm.astype(str), "glass") >= 0
    X, Y, Z = blocks.shape
    op = np.pad(outside, 1, constant_values=True)
    touch_out = np.zeros_like(glass)
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        touch_out |= op[1 + dx:1 + dx + X, 1:1 + Y, 1 + dz:1 + dz + Z]
    glass &= touch_out
    wallish = R["wall"] | R["corner"] | R["base"] | R["frame"]
    lab, n = ndimage.label(glass)
    wins = []
    for i in range(1, min(n, 400) + 1):
        c = np.argwhere(lab == i)
        pl = plane_of(c)
        if pl is None or len(c) > 60:
            continue
        horiz = (c[:, 2] if pl[0] == 0 else c[:, 0]) if pl[0] != "pt" else c[:, 0]
        if pl[0] == "pt":  # 1-wide window: find which plane from the wall blocks beside it
            x, z = pl[1]
            ax = 2 if (0 < x < X - 1 and wallish[x - 1, c[0, 1], z] and wallish[x + 1, c[0, 1], z]) else 0
            pl = (ax, z if ax == 2 else x)
            horiz = c[:, 0] if ax == 2 else c[:, 2]
        wins.append({"plane": pl, "lo": int(horiz.min()), "hi": int(horiz.max()), "w": int(horiz.max() - horiz.min() + 1),
                     "h": int(c[:, 1].max() - c[:, 1].min() + 1), "y": int(c[:, 1].min())})
    gaps, margins, storeys = [], [], []
    by_plane = defaultdict(list)
    for w in wins:
        by_plane[w["plane"]].append(w)
    for (ax, coord), ws in by_plane.items():
        rows = defaultdict(list)
        for w in ws:
            rows[w["y"]].append(w)
        ys = sorted(rows)
        storeys += [b - a for a, b in zip(ys, ys[1:]) if 3 <= b - a <= 8]
        for y, row in rows.items():
            row.sort(key=lambda w: w["lo"])
            gaps += [b["lo"] - a["hi"] - 1 for a, b in zip(row, row[1:]) if b["lo"] - a["hi"] - 1 >= 1]
            line = wallish[coord, y, :] if ax == 0 else wallish[:, y, coord]
            line = line | (glass[coord, y, :] if ax == 0 else glass[:, y, coord])
            occ = np.flatnonzero(line)
            if len(occ):
                margins += [row[0]["lo"] - occ.min(), occ.max() - row[-1]["hi"]]
    ground = [w for w in wins if w["y"] - ylow < 6]
    wall_out = (wallish & touch_out).sum()
    # doors: lower halves of door blocks touching outside air
    door = np.char.endswith(nm.astype(str), "_door") & touch_out
    dl, dn = ndimage.label(door)
    doors = []
    xs, zs = np.nonzero(footprint)
    if len(xs):
        x0, x1, z0, z1 = xs.min(), xs.max(), zs.min(), zs.max()
        for i in range(1, min(dn, 20) + 1):
            c = np.argwhere(dl == i)
            pl = plane_of(c)
            w = 1
            if pl is not None and pl[0] in (0, 2):
                horiz = c[:, 2] if pl[0] == 0 else c[:, 0]
                w = int(horiz.max() - horiz.min() + 1)
            cx, cz = c[:, 0].mean(), c[:, 2].mean()
            # which side of the box is it on; position along that side, 0 = centre, 1 = at the corner
            d_side = {"x0": abs(cx - x0), "x1": abs(cx - x1), "z0": abs(cz - z0), "z1": abs(cz - z1)}
            side = min(d_side, key=d_side.get)
            if side in ("x0", "x1"):
                L, pos = z1 - z0 + 1, (cz - z0) / max(z1 - z0, 1)
            else:
                L, pos = x1 - x0 + 1, (cx - x0) / max(x1 - x0, 1)
            yt = c[:, 1].max() + 1
            lintel = None
            if yt < blocks.shape[1]:
                above = blocks[c[:, 0], yt, c[:, 2]]
                above = above[above >= 0]
                if len(above):
                    lintel = names[Counter(above.tolist()).most_common(1)[0][0]]
            doors.append({"w": w, "long_wall": bool(L == max(x1 - x0, z1 - z0) + 1), "pos": round(abs(pos - 0.5) * 2, 2),
                          "lintel": lintel, "y": int(c[:, 1].min() - ylow)})
    return {"wins": wins, "ground": ground, "gaps": gaps, "margins": margins, "storeys": storeys,
            "glass_frac": float(glass.sum() / max(glass.sum() + wall_out, 1)), "doors": doors}


# ----------------------------------------------------------------------------------------------- mixing

def mixing_stats(blocks, names, wall_mask, main):
    ids = blocks[wall_mask]
    c = Counter(names[i] for i in ids[ids >= 0])
    for g in GROUND:
        if g != main:
            c.pop(g, None)
    tot = sum(c.values())
    if tot < 15:
        return None
    partners = {}
    for n, k in c.most_common(6)[1:]:
        share = k / tot
        if share < 0.03:
            continue
        pid = [i for i, s in enumerate(names) if s == n]
        pm = np.isin(blocks, pid) & wall_mask
        lab, nc = ndimage.label(pm)
        mean_cluster = pm.sum() / max(nc, 1)
        # bands: share of partner blocks in rows (y) where the partner fills >= 60% of that row's wall blocks
        ys = np.nonzero(pm.any((0, 2)))[0]
        in_band = 0
        for y in ys:
            row_w = wall_mask[:, y].sum()
            row_p = pm[:, y].sum()
            if row_w and row_p / row_w >= 0.6:
                in_band += row_p
        band = in_band / max(pm.sum(), 1)
        how = "band" if band >= 0.6 else "scattered" if mean_cluster <= 2.5 else "patches"
        partners[n] = {"share": share, "how": how}
    return {"main_share": c[main] / tot, "partners": partners}


# ------------------------------------------------------------------------------------------------- tops

def top_stats(blocks, names, R, solid, main, footprint):
    edge = footprint & ~ndimage.binary_erosion(footprint)
    if edge.sum() < 8:
        return None
    top = np.where(solid.any(1), solid.shape[1] - 1 - np.argmax(solid[:, ::-1], 1), -1)
    caps = Counter()
    for x, z in zip(*np.nonzero(edge)):
        y = top[x, z]
        if y >= 0:
            caps[category(names[blocks[x, y, z]], main)] += 1
    cap, k = caps.most_common(1)[0]
    cap = cap if k >= 0.4 * sum(caps.values()) else "mixed"
    # battlements: along straight boundary runs, the top alternates by exactly one block
    merlons, gaps_, crenel_runs, all_runs = [], [], 0, 0
    X, Z = footprint.shape
    lines = [edge[x, :] for x in range(X)] + [edge[:, z] for z in range(Z)]
    tops = [top[x, :] for x in range(X)] + [top[:, z] for z in range(Z)]
    for line, t in zip(lines, tops):
        for s, L in runs(line):
            if L < 5:
                continue
            all_runs += 1
            seq = t[s:s + L]
            if seq.max() - seq.min() != 1:
                continue
            hi = seq == seq.max()
            changes = np.count_nonzero(np.diff(hi.astype(int)))
            if changes >= max(2, L // 3):
                crenel_runs += 1
                merlons += [l for _, l in runs(hi)]
                gaps_ += [l for _, l in runs(~hi)]
    battl = all_runs > 0 and crenel_runs / all_runs >= 0.5
    return {"cap": cap, "battlements": battl,
            "merlon": float(np.median(merlons)) if battl and merlons else None,
            "gap": float(np.median(gaps_)) if battl and gaps_ else None}


# ------------------------------------------------------------------------------------------- aggregate

def pct(vals, qs=(25, 50, 75)):
    return [round(float(np.percentile(vals, q)), 2) for q in qs] if len(vals) else None


def share(counter, n=6):
    tot = sum(counter.values())
    return [[k, round(v / tot, 3)] for k, v in counter.most_common(n)] if tot else []


def mine(limit=None, log=print, good=False):
    out_path = ROOT / "data" / ("learned_shapes_good.json" if good else "learned_shapes.json")
    roof_by = defaultdict(lambda: {"n": 0, "kind": Counter(), "pitch": defaultdict(list), "overhang": Counter(),
                                   "ridge_long": Counter(), "surface": Counter(), "rise": []})
    win_by = defaultdict(lambda: {"n": 0, "w": Counter(), "h": Counter(), "sill": Counter(), "gap": Counter(),
                                  "margin": Counter(), "storey": Counter(), "glass_frac": [], "per_wall_len": []})
    door = {"n_buildings": 0, "count": Counter(), "w": Counter(), "long_wall": Counter(), "pos": [],
            "lintel_same": Counter(), "lintel": Counter(), "y": Counter()}
    mix_by = defaultdict(lambda: {"n": 0, "mixed": 0, "main_share": [], "partners": defaultdict(
        lambda: {"seen": 0, "share": [], "how": Counter()})})
    tops = {"by_roof": defaultdict(lambda: {"n": 0, "cap": Counter(), "battlements": 0}),
            "by_wall": defaultdict(lambda: {"n": 0, "cap": Counter(), "battlements": 0}),
            "merlon": Counter(), "gap": Counter()}
    n_b = 0
    files = build_files(good)[:limit]
    for fi, f in enumerate(files):
        if fi % 1000 == 0:
            log(f"  {fi}/{len(files)} files, {n_b} buildings")
        d = np.load(f)
        blocks, palette = d["blocks"], [str(s) for s in d["palette"]]
        names0 = [base_name(s) for s in palette]
        if not is_building(blocks, names0):
            continue
        try:
            names, R = roles(blocks, palette)
        except Exception:
            continue
        if R["wall"].sum() < 15:
            continue
        ids = blocks[R["wall"]]
        wc = Counter(names[i] for i in ids[ids >= 0])
        for g in GROUND:
            wc.pop(g, None)
        if not wc:
            continue
        main = wc.most_common(1)[0][0]
        n_b += 1
        solid = blocks >= 0
        outside = outside_air(solid)
        wallish = R["wall"] | R["corner"] | R["base"] | R["frame"]
        footprint = wallish.any(1)
        walls_any = wallish.any((0, 2))
        ylow = int(np.argmax(walls_any))

        rs = roof_stats(blocks, names, R, solid, ylow)
        if rs:
            for key in ("all", bucket(rs["short"])):
                e = roof_by[key]
                e["n"] += 1
                e["kind"][rs["kind"]] += 1
                e["overhang"][min(rs["overhang"], 4)] += 1
                e["surface"].update(rs["surface"])
                if rs["kind"] != "flat":
                    e["pitch"][rs["kind"]].append(rs["pitch"])
                    e["rise"].append(rs["rise"])
                if rs["ridge_long"] is not None and rs["kind"] == "gable":
                    e["ridge_long"][rs["ridge_long"]] += 1

        ws = window_door_stats(blocks, names, R, solid, outside, ylow, footprint)
        if ws["wins"]:
            for key in ["all"] + ([bucket(rs["short"])] if rs else []):
                e = win_by[key]
                e["n"] += 1
                for w in ws["wins"]:
                    e["w"][min(w["w"], 6)] += 1
                    e["h"][min(w["h"], 6)] += 1
                for w in ws["ground"]:
                    e["sill"][w["y"] - ylow] += 1
                for g in ws["gaps"]:
                    e["gap"][min(g, 10)] += 1
                for m in ws["margins"]:
                    e["margin"][min(m, 8)] += 1
                for s in ws["storeys"]:
                    e["storey"][s] += 1
                e["glass_frac"].append(ws["glass_frac"])
        if ws["doors"]:
            door["n_buildings"] += 1
            door["count"][min(len(ws["doors"]), 4)] += 1
            for dd in ws["doors"]:
                door["w"][min(dd["w"], 3)] += 1
                door["long_wall"][dd["long_wall"]] += 1
                door["pos"].append(dd["pos"])
                door["y"][dd["y"]] += 1
                if dd["lintel"]:
                    door["lintel_same"][dd["lintel"] == main] += 1
                    door["lintel"][category(dd["lintel"], main)] += 1

        ms = mixing_stats(blocks, names, R["wall"], main)
        if ms:
            e = mix_by[main]
            e["n"] += 1
            e["main_share"].append(ms["main_share"])
            if ms["partners"]:
                e["mixed"] += 1
            for p, v in ms["partners"].items():
                pe = e["partners"][p]
                pe["seen"] += 1
                pe["share"].append(v["share"])
                pe["how"][v["how"]] += 1

        ts = top_stats(blocks, names, R, solid, main, footprint)
        if ts:
            for grp, key in (("by_roof", rs["kind"] if rs else "unknown"), ("by_wall", main)):
                e = tops[grp][key]
                e["n"] += 1
                e["cap"][ts["cap"]] += 1
                e["battlements"] += ts["battlements"]
            if ts["battlements"]:
                tops["merlon"][ts["merlon"]] += 1
                tops["gap"][ts["gap"]] += 1

    out = {"buildings": n_b, "size_buckets": [b[2] for b in SIZE_BUCKETS], "roof": {}, "windows": {}, "doors": {},
           "mixing": {}, "tops": {}}
    for k, e in roof_by.items():
        out["roof"][k] = {"n": e["n"], "kind": share(e["kind"]),
                          "pitch": {kk: pct(v) for kk, v in e["pitch"].items() if len(v) >= 5},
                          "rise": pct(e["rise"]), "overhang": share(e["overhang"]),
                          "gable_ridge_along_long_side": round(e["ridge_long"][True] / max(sum(e["ridge_long"].values()), 1), 3),
                          "surface": share(e["surface"])}
    for k, e in win_by.items():
        out["windows"][k] = {"n": e["n"], "width": share(e["w"]), "height": share(e["h"]), "sill": share(e["sill"]),
                             "gap": share(e["gap"], 8), "margin": share(e["margin"], 8), "storey": share(e["storey"]),
                             "glass_frac": pct(e["glass_frac"])}
    out["doors"] = {"buildings": door["n_buildings"], "count": share(door["count"]), "width": share(door["w"]),
                    "on_long_wall": round(door["long_wall"][True] / max(sum(door["long_wall"].values()), 1), 3),
                    "offset_from_centre": pct(door["pos"]), "level": share(door["y"]),
                    "lintel": share(door["lintel"])}
    for w, e in sorted(mix_by.items(), key=lambda t: -t[1]["n"]):
        if e["n"] < 5:
            continue
        ps = sorted(e["partners"].items(), key=lambda t: -t[1]["seen"])[:8]
        out["mixing"][w] = {"n": e["n"], "mixed": round(e["mixed"] / e["n"], 3), "main_share": pct(e["main_share"]),
                            "partners": [{"block": p, "seen": round(v["seen"] / e["n"], 3),
                                          "share": pct(v["share"], (50,))[0], "how": share(v["how"], 3)}
                                         for p, v in ps if v["seen"] >= 2]}
    for grp in ("by_roof", "by_wall"):
        out["tops"][grp] = {k: {"n": e["n"], "cap": share(e["cap"]), "battlements": round(e["battlements"] / e["n"], 3)}
                            for k, e in sorted(tops[grp].items(), key=lambda t: -t[1]["n"]) if e["n"] >= 5}
    out["tops"]["merlon_width"] = share(tops["merlon"])
    out["tops"]["gap_width"] = share(tops["gap"])
    out_path.write_text(json.dumps(out, indent=1, default=str))
    log(f"{n_b} buildings -> {out_path}")
    return out


if __name__ == "__main__":
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    res = mine(lim, good="--good" in sys.argv)
    print(json.dumps({k: res[k] for k in ("roof", "doors")}, indent=1, default=str)[:4000])
