# Status (autonomous session, 2026-11-24)

How changes are judged: every change runs on all 16 test pictures (`data/testset.json`), and is kept only if
the set as a whole looks better. Sheets are in `out/testset/*_cmp.jpg` (picture | before | after).

## Pipeline now
picture -> BiRefNet cut-out -> Hunyuan shape -> Hunyuan Paint -> `build_from_model.py`:
1. Line walls up with the block grid, flatten surfaces onto planes (`regularize.py`).
2. Shapes per block (stairs/slabs/...), then **rebuild from planes** (`planes2blocks.py`): straight walls,
   roofs as exact stair/slab rows.
3. Materials (`materials.py`): CLIP names what walls/roof are made of; **one material per wall/roof face**;
   a second material only for a large solid region that differs in colour (not shade); big dark areas are
   shadow, not windows; shaded faces use the building's sunlit material.
4. **Detailing** (`detail.py`): windows on walls the photo didn't see, a doorway, corner + base trim.
5. Variety from 3000 blockpalettes.com palettes (`variety.py`); decorative blocks never random.

## Results so far (16 buildings)
| Change | Better | Same | Worse |
|---|---|---|---|
| Rebuild from planes | ~10 | 5 | 1 (barn's thin roof) |
| One material per face | 9 | 4 | 3 (fixed 2 of 3 after) |
| Detailing | most houses (stone base, log corners, windows) | | Kisimul got wood trim (fixing) |
| Roof label (whole-photo + roof crop) | 7/11 roofs right vs 6/11; thatched roofs now brown not grey | | A-frame (metal) now reads as wood |
| Masonry trim rule (no log corners on stone) | Kisimul | rest | |
| Roof slopes: material without stairs -> closest block with stairs | thatch roofs keep stair shape | rest | |
| Photo colour per visible face (experiment) | none clearly | | ~6 (darker/brown, noisy) -> rejected, off |
| Snap face colours to the picture's own palette | Minecraft screenshots (village houses get grey stone walls) | | real photos (lighting in the palette) |
| -> only for Minecraft screenshots (CLIP: screenshots >= 0.99, photos <= 0.25) | screenshots | photos unchanged | |
| Walls face the real outside (flood fill) + real doors | big village house gets windows on its blank wall, medium house door + windows | most | Kisimul: back-wall windows read as dark speckles on a castle |
| Corner trim only where two real walls meet (each runs >= 3 blocks) | Kisimul (speckles gone), castle keep, round tower | houses | |
| Bridge one-block gaps in thin sheets (on) | barn, tower slightly more complete | rest | |
| Generated windows match the photo's window density (option `--windens 1`) | | all (no visible change) | -> off |
| Even out ragged tops (option `--tops 1`) | farmhouse ridge, tower top a bit | most | cottage loses some plants -> off |

## Known problems, ranked by how many buildings they affect
1. Paint paints small mixed materials as one colour. Fixed for Minecraft screenshots (palette snapping);
   still open for real photos.
2. Roof material: large CLIP (ViT-L/14) for roofs = 9/11 right (was 7/11): A-frame now metal, farmhouse slate.
   Walls stay on the small model (large misread sandstone walls as grey). Misses: Mattagua roof (slate -> wood),
   brick cottage (clay -> slate).
3. Ragged wall tops / battlements (3 builds).
4. Thin structures (barn roof, A-frame) break apart - gap bridging helps a little; still the weakest shape case.
5. Castle keep regressed when the colour-spread step came back (greenery in photo).

## Real-build corpus (for learning how builders build)
`scripts/corpus.py` loads vanilla structure .nbt, .litematic, .schem and CraftAssist (1.12 ids via
`legacy_blocks.py`) into one format (`corpus/builds/*.npz`, not in git). Sources fetched into `corpus/raw/`:
the game jar's 1,180 structures, Hack337/Minecraft-Schematics, CraftAssist houses (~2,500); more HF sets were
rate-limited (retry needs an HF login/token). Now also grabcraft (6,569 builds, names via `grabcraft_names.py`) and team109: 10,948 builds, 19M blocks.
`mine_patterns.py` finds 5,945 real buildings and learns per wall block what builders use for corners, base,
window frames and roofs (`data/learned_roles.json`). Clear habits: plank walls -> log corners (oak 33%),
log walls -> cobblestone base (~30%), bricks -> stone-brick base (16%); window frames are mostly the wall itself.

**PICK UP HERE:** `--learned 1` (corner/base trim from those habits) is wired in but OFF until tested. Run
`python scripts/run_testset.py oldtrim "--learned 0"` and `... learned1 "--learned 1"`, then
`python scripts/compare_sheet.py oldtrim learned1 out/testset/learned_cmp.jpg`; keep it if the set improves.

## Shape habits (2026-11-28, Mac, branch `mine-more-habits`)
`scripts/fetch_corpus.py` re-downloads every corpus source (~745 MB: game jar, grabcraft, team109, Hack337,
CraftAssist) into `corpus/raw/`; `corpus.py` then gives the same 10,948 builds. Hack337's ~5,700 JSON
blueprints are downloaded but not loaded (`.json` isn't in `corpus.LOADERS`; never was).
`scripts/mine_shapes.py` -> `data/learned_shapes.json` (5,945 buildings, by footprint short side). Roof
classifier checked by hand on the vanilla villages: taiga/snowy mostly gable, desert mostly flat, plains
stair roofs pitched; large builds' "hip" is often "complex roof", not a true hip. Headline numbers:
- Roofs: flat 27%, hip/complex 39%, gable 17%; flat gets more common the smaller the house (tiny: 47%).
  Pitch median ~1.4 blocks up per block across (quartiles 1.0-2.0); shed ~0.5. Overhang: none 73%, 1 block
  19%. Gable ridge runs along the long side 67%.
- Windows: 1 wide 57% / 2 wide 25%; 1 tall 40% / 2 tall 35%; sill 2 rows above y0 (40%) - same as
  detail.py; gap between windows mostly 1 (46%) or 3 (17%) - detail.py uses spacing 4 (gap 3); storey 4-5
  rows; glass is ~10% of the outside wall.
- Doors: one door 58%, double doors 23%; on the long wall 69%; near the centre (median offset 18% of the
  half-wall); door bottom is usually y0+1 (on the floor, above the base row). Lintel: a different full block
  36%, the wall block 33%, stairs 16%.
- Mixing: walls are rarely one block. Main block is ~50-75% of the wall; e.g. oak_log walls mix in
  cobblestone (51% of builds, scattered) and oak_planks (41%, bands); sandstone + smooth_sandstone bands.
- Wall tops: flat roofs are capped with the wall block (41%), slabs (22%) or a rim of another block (20%);
  pitched roofs end on stairs. Battlements are rare (2-6%), merlons 1 wide (56%) or 3 (23%), gaps 1 wide.
Not used by the pipeline yet; wiring it into detail.py / planes2blocks.py needs the GPU PC for test-set runs.

## Rendered picture/build pairs (2026-11-28)
`scripts/render_pairs.py` renders every real building (is_building + a door + >= 15 wall blocks: 4,733 builds)
from 4 angles with the game's own block models/textures (Python port of the studio's mesher, offscreen
OpenGL; runs on the Mac's GPU, ~15 min for the set) -> `corpus/renders/` (18,932 pictures, 1.1 GB, not in
git) + `manifest.jsonl` with each camera, so a pipeline result can be scored block by block against the true
build. Sources: grabcraft 2,716, CraftAssist 1,596, Hack337 255, vanilla 162, team109 4.
Quality filter: `scripts/quality.py` scores every rendered building (shaped-block share, block variety, wall
texture, surface relief, size; percentile-weighted 0..1). Plain boxes (mostly CraftAssist) score lowest.
Cutoff 0.65, picked by eye from the contact sheets, keeps 950 builds -> `data/good_builds.txt`.
`mine_patterns.py --good` / `mine_shapes.py --good` learn from those only -> `data/learned_*_good.json`.
Good builds vs all: roofs pitched (flat 6% vs 27%), stair roofs 46% vs 30%, overhang >= 1 in 35% vs 27%,
log corners + cobblestone base on log walls, lintels are stairs 30% vs 16%, flat roofs capped with slabs.
(Part of this is circular: the score rewards stairs/slabs.) Plain Planet Minecraft scraping is blocked by
Cloudflare; hand-downloaded builds would need zip support in corpus.py.
## Accuracy score + benchmark (2026-11-28)
`scripts/accuracy.py gen.npz true.npz` scores a generated build against the real one block by block, after
aligning (8 orientations, uniform scale +-10% from the footprint, small shifts): size, shape (F1 with a
face-neighbour of slack), surface (same, outside skin only), material family, texture colour, block kind,
roof type/pitch -> weighted overall (roof 0.2 and surface 0.25 weigh most). `--selftest` sanity checks:
identical / turned+mirrored 1.00, materials swapped 0.91, 10% too big 0.80, top 40% cut off 0.78, solid box
0.43, a different build 0.38.
`scripts/benchmark.py`: `make` -> `data/benchmark.json` (40 good builds, spread by size; picture = render
view 0). `run <tag> "<opts>" ...` runs the pipeline on each picture (needs the GPU PC; `build_from_model.py`
now has `--save-npz`) and scores it; `baseline` = solid box of the main block: **0.463 overall** - the floor.
**PICK UP HERE (GPU PC):** `python scripts/render_pairs.py` (if corpus/renders is missing), then
`python scripts/benchmark.py run first "" "--learned 1"` for the pipeline's real score and the learned-trim test.
Note `--width` is passed as the true long side; the pipeline reads it as the model's x extent, so the size
score partly measures that hint.

## Mac + PC (2026-11-28)
The whole pipeline now runs on the Mac (M1 Pro, 16 GB) as well as the NVIDIA PC: `scripts/device.py` picks
cuda / mps / cpu; stage launchers use the running Python (no `.venv/Scripts` paths); studio defaults to the
OS's Minecraft folder (and falls back to the jar `fetch_corpus.py` downloads). Hunyuan Paint (CUDA-only) is
replaced off-NVIDIA by `scripts/project_paint.py`: the picture projected onto the model through the fitted
camera, hidden faces copy similar visible ones (`pipeline.py --paint auto|hunyuan|project`).
First Mac run, benchmark build 1 (steampunk house, 10 wide): shape 3 min, colour 30 s, blocks 1.5 min;
score 0.73 (floor 0.46): shape 0.93, roof 0.90, but material 0.07 - it built deepslate/stone where the house is
cobblestone/oak/brick. Likely cause: projected colours carry the render's side shading (darker), so dark stone
wins. Also: face-neighbour slack makes shape lenient on small builds - worth tightening for <12-wide builds.
**PICK UP HERE:** run the benchmark (`python scripts/benchmark.py run first ""`, ~4-6 min per build on the Mac).

## Writing builds as code (2026-11-29)
The mesh pipeline gives blobs in one dark material (3 user-picked builds: strict IoU 0.22-0.37). Writing the build
as a program gives crisp builder geometry: `scripts/demo_castle.py` (gothic castle from a prompt) and
`scripts/builds/norman_castle.py` (from the user's Rochester-style screenshot, plus invented bailey + keep interior),
both on the new parts library `scripts/buildkit.py`. Learnings and the product route (parts library -> JSON spec ->
vision model writes the spec -> render-and-revise loop): **docs/picture-to-build-notes.md**.

Known gaps: a few non-buildings still pass the filter (ships, portals); a faint band shows where the grass
plane meets the sky; one biome tint for all grass/leaves; no shadows or ambient occlusion.

## Build Studio
"Build from picture" button (Inspiration section): runs this whole pipeline in the background (~2.5 min),
then shows the blueprint (on the picked plot, or the Superflat preview) and it's in J in game.

## Not done / needs you
- Nothing pushed; local commits only in `recon` (and freecam-ghost earlier).
- Bigger CLIP download (item 2) waits for your OK.
