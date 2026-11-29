"""Objective accuracy benchmark: rendered pictures of real builds -> pipeline -> block-by-block score.

  python scripts/benchmark.py make [--n 40]
      Pick n good builds (data/good_builds.txt), spread over sources and sizes, and write data/benchmark.json
      (picture = the build's first render in corpus/renders, truth = the build, width = its long side).
  python scripts/benchmark.py run <tag> ["--learned 1" ...]
      Run the pipeline on every benchmark picture (GPU stages cached in out/bench/), save each build as .npz,
      score it with accuracy.py, and write out/bench/<tag>.json plus a table. Each quoted argument is one
      variant of build_from_model.py options, like run_testset.py; the variants are compared side by side.
      Runs on a Mac or PC. Colour stage: Hunyuan Paint where NVIDIA allows it, else the picture projected onto
      the model; force one with --paint hunyuan|project (e.g. to compare them on the PC).
  python scripts/benchmark.py baseline
      Scores of a do-nothing answer (a solid box of the main block, same size) for every benchmark build -
      the floor a real result has to beat. Runs anywhere.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy  # noqa: E402
import pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "benchmark.json"
PAINT = "auto"
OUT = ROOT / "out" / "bench"
PY = sys.executable  # the project venv, on any OS


def make(n=40, seed=0):
    rng = np.random.default_rng(seed)
    good = sorted((ROOT / "data" / "good_builds.txt").read_text().split())
    items = []
    for name in good:
        pic = ROOT / "corpus" / "renders" / f"{name}__v0.jpg"
        if not pic.exists():
            continue
        b, _ = accuracy.load(ROOT / "corpus" / "builds" / f"{name}.npz")
        items.append({"name": name, "source": name.split("__")[0], "long": int(max(b.shape[0], b.shape[2]))})
    # spread: equal share per size band, then by source within it
    bands = [(0, 12), (13, 20), (21, 32), (33, 999)]
    pick = []
    for lo, hi in bands:
        pool = [it for it in items if lo <= it["long"] <= hi]
        k = min(len(pool), n // len(bands))
        pick += [pool[i] for i in rng.choice(len(pool), k, replace=False)]
    bench = [{"name": it["name"], "picture": f"corpus/renders/{it['name']}__v0.jpg",
              "truth": f"corpus/builds/{it['name']}.npz", "width": it["long"]} for it in pick]
    BENCH.write_text(json.dumps(bench, indent=1))
    print(f"{len(bench)} benchmark builds -> {BENCH}")


def run_stage(args):
    r = subprocess.run([PY, "-W", "ignore"] + args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    return r.stdout


def run(tag, variants):
    global PAINT
    if "--paint" in variants:
        i = variants.index("--paint")
        PAINT = variants[i + 1]
        variants = variants[:i] + variants[i + 2:]
    PAINT = pipeline.paint_mode(PAINT)
    print(f"colour stage: {PAINT}")
    variants = variants or [""]
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for it in json.loads(BENCH.read_text()):
        safe = "bench_" + it["name"][:80].replace(" ", "_")
        shape = ROOT / "out" / f"{safe}_hunyuan.glb"
        painted = pipeline.painted_path(safe, PAINT)
        row = {"name": it["name"], "variants": []}
        try:
            if not shape.exists():
                run_stage(["scripts/run_models.py", it["picture"], safe, "hunyuan"])
            if not painted.exists():
                pipeline.paint(shape, it["picture"], painted, PAINT)
        except Exception as e:
            print("FAILED (GPU stages)", it["name"], e)
            continue
        for i, v in enumerate(variants):
            npz = OUT / f"{safe}__{tag}_{i}.npz"
            try:
                run_stage(["scripts/build_from_model.py", str(painted), it["picture"], f"{safe} bench", "--width",
                           str(it["width"]), "--ground", "64", "--save-npz", str(npz), "--out", str(OUT / "dbg")]
                          + v.split())
                s = accuracy.score(npz, ROOT / it["truth"])
            except Exception as e:
                print("FAILED", it["name"], v, e)
                s = None
            row["variants"].append(s)
        results.append(row)
        print("done", it["name"], [round(s["overall"], 3) if s else None for s in row["variants"]], flush=True)
    (OUT / f"{tag}.json").write_text(json.dumps({"variants": variants, "results": results}, indent=1))
    report(variants, results)


def report(variants, results):
    keys = list(accuracy.WEIGHTS) + ["overall"]
    print(f"\n{'variant':24s} " + " ".join(f"{k[:8]:>8s}" for k in keys) + "   n")
    for i, v in enumerate(variants):
        ss = [r["variants"][i] for r in results if len(r["variants"]) > i and r["variants"][i]]
        if ss:
            print(f"{(v or 'default')[:24]:24s} " + " ".join(f"{np.mean([s[k] for s in ss]):8.3f}" for k in keys)
                  + f"  {len(ss)}")


def baseline():
    import tempfile
    tmp = Path(tempfile.mkdtemp()) / "box.npz"
    results = []
    for it in json.loads(BENCH.read_text()):
        b, names = accuracy.load(ROOT / it["truth"])
        main = np.bincount(b[b >= 0]).argmax()
        np.savez_compressed(tmp, blocks=np.full(b.shape, main, b.dtype),
                            palette=np.array(["minecraft:" + n for n in names]), source="baseline")
        results.append({"name": it["name"], "variants": [accuracy.score(tmp, ROOT / it["truth"])]})
    report(["solid box (floor)"], results)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "make":
        make(int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40)
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3:])
    elif cmd == "baseline":
        baseline()
    else:
        print(__doc__)
