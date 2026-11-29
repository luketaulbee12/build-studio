"""Score how detailed / well-built each corpus building is, so learning can use only good builds.

Signals (per building, ground blocks ignored):
  detail    share of shaped blocks: stairs, slabs, fences/walls, trapdoors, panes, doors, lanterns, buttons...
  variety   number of distinct block types (log-scaled)
  texture   1 - share of the main wall block in the walls (walls mixed with other blocks score higher)
  relief    exposed faces per block: flat boxes have few, builds with depth, trim and overhangs have many
  size      log of block count (tiny builds rarely have room for detail)
Each signal is turned into a percentile over the set; the score is their weighted mean (0..1).

Output: corpus/quality.csv (build, score, signals); data/good_builds.txt (builds scoring >= CUTOFF, used by
`mine_patterns.py --good` / `mine_shapes.py --good`); with --sheets, contact sheets of the rendered pictures
by score band in corpus/quality_sheets/.
Run: python scripts/quality.py [--sheets]
"""
import csv
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_patterns import BUILDS, GROUND, base_name, is_building, roles  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus" / "quality.csv"
SHEETS = ROOT / "corpus" / "quality_sheets"
RENDERS = ROOT / "corpus" / "renders"
SHAPED = ("stairs", "slab", "fence", "_wall", "trapdoor", "pane", "door", "lantern", "button", "bars", "chain",
          "lever", "sign", "banner", "torch", "candle", "pot", "campfire", "carpet", "head", "skull", "rod", "ladder")
GOOD = ROOT / "data" / "good_builds.txt"
CUTOFF = 0.65  # picked by eye from the contact sheets: keeps ~950 detailed builds, drops the plain boxes
WEIGHTS = {"detail": 0.3, "variety": 0.2, "texture": 0.15, "relief": 0.25, "size": 0.1}


def signals(blocks, palette):
    names = [base_name(s) for s in palette]
    ids = blocks[blocks >= 0]
    c = Counter(names[i] for i in ids)
    for g in GROUND:
        c.pop(g, None)
    n = sum(c.values())
    if n < 20:
        return None
    shaped = sum(k for b, k in c.items() if any(t in b for t in SHAPED))
    _, R = roles(blocks, palette)
    wall_ids = blocks[R["wall"]]
    wc = Counter(names[i] for i in wall_ids[wall_ids >= 0])
    for g in GROUND:
        wc.pop(g, None)
    texture = 1 - (wc.most_common(1)[0][1] / sum(wc.values())) if wc else 0.0
    ground_ids = np.array([nm in GROUND for nm in names] + [True])
    solid = ~ground_ids[np.where(blocks >= 0, blocks, len(names))]
    pad = np.pad(solid, 1)
    faces = 0
    for ax in range(3):
        for sh in (1, -1):
            faces += (solid & ~np.roll(pad, sh, ax)[1:-1, 1:-1, 1:-1]).sum()
    return {"detail": shaped / n, "variety": math.log(len(c)), "texture": texture,
            "relief": faces / max(solid.sum(), 1), "size": math.log(n)}


def main():
    rows = []
    rendered = {p.name.rsplit("__v", 1)[0] for p in RENDERS.glob("*__v0.jpg")} if RENDERS.exists() else None
    for f in sorted(BUILDS.glob("*.npz")):
        if rendered is not None and f.stem not in rendered:
            continue
        d = np.load(f)
        blocks, palette = d["blocks"], [str(s) for s in d["palette"]]
        if rendered is None and not is_building(blocks, [base_name(s) for s in palette]):
            continue
        s = signals(blocks, palette)
        if s:
            rows.append({"build": f.stem, **s})
    # percentiles -> weighted score
    for k in WEIGHTS:
        v = np.array([r[k] for r in rows])
        ranks = v.argsort().argsort() / max(len(v) - 1, 1)
        for r, p in zip(rows, ranks):
            r[k + "_pct"] = float(p)
    for r in rows:
        r["score"] = sum(w * r[k + "_pct"] for k, w in WEIGHTS.items())
        r["source"] = r["build"].split("__")[0]
    rows.sort(key=lambda r: -r["score"])
    keys = ["build", "source", "score"] + list(WEIGHTS)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys})
    print(f"{len(rows)} builds scored -> {OUT}")
    good = [r["build"] for r in rows if r["score"] >= CUTOFF]
    GOOD.write_text("\n".join(sorted(good)) + "\n")
    print(f"{len(good)} builds score >= {CUTOFF} -> {GOOD}")
    # score by source
    by = {}
    for r in rows:
        by.setdefault(r["source"], []).append(r["score"])
    for s, v in sorted(by.items(), key=lambda t: -np.median(t[1])):
        print(f"  {s:12s} n={len(v):5d} median score {np.median(v):.2f}")
    if "--sheets" in sys.argv:
        sheets(rows)


def sheets(rows, per=20, cols=5):
    from PIL import Image, ImageDraw
    SHEETS.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    bands = {"1_top_5pct": (0, 0.05), "2_top_25pct": (0.2, 0.25), "3_median": (0.48, 0.52),
             "4_bottom_25pct": (0.73, 0.77), "5_bottom_5pct": (0.95, 1.0)}
    rng = np.random.default_rng(0)
    for name, (a, b) in bands.items():
        pick = rows[int(a * n):max(int(b * n), int(a * n) + 1)]
        pick = [pick[i] for i in sorted(rng.choice(len(pick), min(per, len(pick)), replace=False))]
        S = 256
        sheet = Image.new("RGB", (S * cols, S * math.ceil(len(pick) / cols)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(pick):
            im = Image.open(RENDERS / f"{r['build']}__v0.jpg").resize((S, S))
            x, y = (i % cols) * S, (i // cols) * S
            sheet.paste(im, (x, y))
            d.text((x + 6, y + 6), f"{r['score']:.2f} {r['source']}", fill="white", stroke_width=2, stroke_fill="black")
        sheet.save(SHEETS / f"{name}.jpg", quality=88)
    print(f"sheets -> {SHEETS}")


if __name__ == "__main__":
    main()
