# Build Studio

Builds are written as code (`scripts/builds/*.py`, with `scripts/buildkit.py`) and saved as schematics. The studio is
where you check them before building: 3D with real block textures and their terrain, layer by layer, and the
materials they take. **Send to game** puts the file in the **freecam-ghost** mod's import folder; in game,
`/ghost import "<file>"` places it as a ghost blueprint and the auto-builder builds it (survival: restocks from
supply chests).

## Parts
| Folder | What it is |
|---|---|
| `studio/` | The Build Studio web app (Python stdlib server + three.js viewer): add schematics, look through them layer by layer, materials list, send to game. Reads `.schem`, `.litematic`, structure `.nbt` and mod blueprints. |
| `scripts/builds/` | Builds as code (castles, the cathedral, the auto-builder's test builds). `python scripts/builds/<name>.py` writes `out/<name>/*.schem`. |
| `scripts/` | `buildkit.py` (the parts library builds use), renderers, the corpus tools, and the older picture -> build pipeline (below). |
| `data/` | Block palettes builders use (for texture variety) and the test-set list. |

## Running the studio
```
cd studio
python studio.py          # then open http://localhost:8765
```
First run extracts block models/textures from your Minecraft 1.21.1 client jar. Settings go in
`studio/config.json` (created on first run): `clientJar`, and `gameDirs` - the game folders **Send to game** can copy
to (add your CurseForge/Prism instance folder here). **Add schematic…** (or drag and drop) makes a file active; the
active ones are kept in `studio/data/uploads/` until you remove them with ×.

## Picture -> build pipeline (experimental, not in the studio; needs a big GPU)
1. `matte.py` - cut the building out of the picture (BiRefNet via rembg).
2. `run_models.py` - 3D shape (Hunyuan3D-2mini).
3. `paint.py` - texture every side (Hunyuan3D-2 Paint, turbo, ~7 GB VRAM).
4. `build_from_model.py` - blocks at true scale:
   - line walls up with the block grid, rebuild straight walls and roof planes as stairs/slabs (`regularize.py`, `planes2blocks.py`);
   - partial blocks per cell (`shapes.py`);
   - CLIP names what walls / roof are made of (`material_family.py`), one material per face (`materials.py`);
   - Minecraft screenshots use the picture's own colours;
   - windows, doors, corner/base trim (`detail.py`); related-block variety from builder palettes (`variety.py`).

```
python scripts/pipeline.py <picture> "<name>" --width 16 --world-id sp_<World_Name>
```

### Setup (Mac or PC)
Runs on Windows/Linux with an NVIDIA card and on Apple-silicon Macs (16 GB is enough); every model script picks
NVIDIA, the Mac GPU or the CPU itself (`scripts/device.py`, override with `BUILD_STUDIO_DEVICE=cpu|mps|cuda`).
- Python 3.11 or 3.12 venv in `.venv`: `pip install torch torchvision "transformers<5" "diffusers<0.36" accelerate
  einops omegaconf tqdm trimesh pymeshlab pygltflib xatlas opencv-python-headless numpy scipy scikit-image rembg
  onnxruntime pyarrow moderngl pillow huggingface_hub safetensors` (on Windows with NVIDIA, install the CUDA build of
  torch). Python 3.15 lacks pymeshlab/onnxruntime builds.
- Clone Tencent's `Hunyuan3D-2` repo into `Hunyuan3D-2/`.
- Models go in `models/` (not in git): `tencent/Hunyuan3D-2mini/hunyuan3d-dit-v2-mini` (config.yaml +
  model.fp16.safetensors, 3.8 GB), `clip-vit-base-patch16`, `clip-vit-large-patch14`, `rembg/` (birefnet-general,
  downloads itself on first use).
- Colour stage: on NVIDIA, Hunyuan Paint can be used (`tencent/Hunyuan3D-2` delight + paint-turbo, fp16 safetensors -
  apply `patches/hunyuan_paint_fp16_safetensors.diff` to both copies of `unet/modules.py`; build its add-ons with
  `scripts/build_paint_ext.bat`). Everywhere else (and with `--paint project`) `project_paint.py` projects the
  picture onto the model instead - no extra model.
- Hunyuan3D models are under the Tencent Hunyuan Community License.
- Timings on an M1 Pro: shape ~3 min (6 GB), colour ~30 s, blocks ~1.5 min.

## Quality testing
`scripts/run_testset.py` builds every picture in `data/testset.json` and writes side-by-side sheets to
`out/testset/`; changes are kept only if the whole set improves. Progress notes: `STATUS.md`.
