"""Download the real-build corpus sources into corpus/raw/ (not in git). Safe to re-run: files already
there are skipped. Then run `python scripts/corpus.py` to convert them.

Sources (~745 MB in all):
  vanilla     Minecraft 1.21.1 client jar from Mojang -> its structure .nbt files (also extracts the block
              list/models the studio and grabcraft_names.py need, into studio/data/mc/)
  grabcraft   HF mattismegevand/minecraft_builds (one parquet)
  team109     HF team6013/team109-MC-litematics (.litematic)
  hack337     HF Hack337/Minecraft-Schematics
  craftassist Facebook Research house_data.tar.gz (CraftAssist houses, 1.12 ids)

Run: python scripts/fetch_corpus.py [source ...]   (default: all)
"""
import json
import re
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "corpus" / "raw"
DL = ROOT / "corpus" / "downloads"
UA = {"User-Agent": "build-studio-corpus-fetch"}
BUILD_EXT = (".litematic", ".schem", ".nbt", ".json", ".parquet")

HF = {
    "grabcraft": "mattismegevand/minecraft_builds",
    "team109": "team6013/team109-MC-litematics",
    "hack337": "Hack337/Minecraft-Schematics",
}
CRAFTASSIST = "https://craftassist.s3-us-west-2.amazonaws.com/pubr/house_data.tar.gz"
VERSION = "1.21.1"


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)


def download(url, dst):
    if dst.exists() and dst.stat().st_size > 0:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with get(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dst)
    return True


def fetch_vanilla():
    jar = DL / f"client-{VERSION}.jar"
    if not jar.exists():
        manifest = json.load(get("https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"))
        vurl = next(v["url"] for v in manifest["versions"] if v["id"] == VERSION)
        download(json.load(get(vurl))["downloads"]["client"]["url"], jar)
    out = RAW / "vanilla"
    n = 0
    with zipfile.ZipFile(jar) as z:
        for name in z.namelist():
            if name.startswith("data/minecraft/structure/") and name.endswith(".nbt"):
                dst = out / name[len("data/minecraft/structure/"):]
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(z.read(name))
                n += 1
    sys.path.insert(0, str(ROOT / "studio"))
    from studio import ensure_assets
    ensure_assets(jar)
    print(f"vanilla: {n} structures; jar at {jar}")


def hf_files(repo):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&expand=false"
    while url:
        with get(url) as r:
            yield from (f for f in json.load(r) if f["type"] == "file")
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
        url = m.group(1) if m else None


def fetch_hf(key):
    repo = HF[key]
    out = RAW / repo.replace("/", "__")
    got = have = 0
    for f in hf_files(repo):
        path = f["path"]
        if not path.lower().endswith(BUILD_EXT):
            continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(path)}"
        if download(url, out / path):
            got += 1
        else:
            have += 1
    print(f"{key}: {got} downloaded, {have} already there -> {out}")


def fetch_craftassist():
    tgz = DL / "house_data.tar.gz"
    download(CRAFTASSIST, tgz)
    out = RAW / "craftassist"
    if not out.exists():
        with tarfile.open(tgz) as t:
            t.extractall(out, filter="data")
    print(f"craftassist: {sum(1 for _ in out.rglob('schematic.npy'))} houses -> {out}")


SOURCES = {"vanilla": fetch_vanilla, "grabcraft": lambda: fetch_hf("grabcraft"),
           "team109": lambda: fetch_hf("team109"), "hack337": lambda: fetch_hf("hack337"),
           "craftassist": fetch_craftassist}

if __name__ == "__main__":
    for name in sys.argv[1:] or SOURCES:
        SOURCES[name]()
