# Picture → build by writing the build as code: what I learned

First real test (2026-11-29): the user's screenshot of a Norman castle (a Rochester-style great keep behind a
curtain wall, on a wooded hill). I rebuilt it as a program on top of a new parts library, invented the parts the
picture doesn't show, rendered it from the picture's viewpoint and compared.

- Build: `scripts/builds/norman_castle.py` (~600 lines) → `out/norman_castle/norman_castle.schem` (126×76×118, ~151k
  blocks, Sponge v2 for WorldEdit / Litematica / Axiom) + renders.
- Parts library: `scripts/buildkit.py` (block grid, weighted material mixes, terrain, wall runs, crenellations,
  slits, round arches, gable roofs, trees, flags, `.schem` export, rendering).
- Generation takes under a second and runs anywhere (plain Python). The time went into designing the code, not running it.

Compared with the mesh pipeline (picture → Hunyuan 3D → blocks), the result is crisp, intentional Minecraft
geometry: straight walls, real merlons, stair roofs, windows that go through the wall, floors and interiors.
The mesh pipeline gave blobs in one dark material.

## What I learned

### 1. Reading a picture means recognising a type of building, then its parts, not tracing pixels
The picture shows a *Norman great keep*. That one recognition supplies most of the build:
- a square plan of about 21 blocks with thick walls
- 3–4 storeys and corner turrets rising a storey above the parapet
- flat pilaster strips on the faces, a lower forebuilding, round-headed openings
- a cross wall inside and the entrance on the first floor

The pixels only confirm and size those parts.
**Apply:** a vision model should output *style + a parts list with parameters*, and a style library fills in the
defaults. Don't ask it for geometry.

### 2. Scale comes from things whose size is known
Merlons are 2 blocks wide, slit windows 1 wide, storeys about 9 blocks, doors 2–3 tall. Counting merlons along a
wall gives its length, and the wall top sits about 10 above the bailey. Everything else is sized relative to those.
**Apply:** the spec should be in blocks, estimated from features of known size, with ratios (keep height : wall
height, keep width : turret width) checked against the picture.

### 3. Getting positions right matters more than exact sizes
My biggest early error: the keep stood 34 blocks behind the wall, so it looked small and distant. The picture
shows it right behind the wall, towering over it. I also first put an invented chapel exactly where the picture
shows a big tree. What overlaps what, and how big things look relative to each other in the frame, are the
strongest cues.
**Apply:** check layout by rendering from the picture's camera and comparing. Invented parts must not contradict
anything visible.

### 4. Finding the camera is its own problem
My first two camera guesses were wrong: too close, then the wrong side. What fixed it was which way the wall gets
bigger (perspective) and which faces of the keep are visible (front face, forebuilding on its left, wall tower on
its right).
**Apply:** automate it. Render candidate cameras and score each against the picture's outline.
`convert2.fit_camera` already does a version of this for meshes.

### 5. Choose materials by what each part is, not by pixel colour
The screenshot uses shaders and a texture pack: strong shadows, haze, darker and warmer stone. Matching pixel
colour picks deepslate, which is exactly the mesh pipeline's failure. What I read instead was the role and texture:
- rough rubble curtain wall → stone bricks + cobblestone + andesite + cracked/mossy
- even ashlar keep → mostly stone bricks
- dressed quoins and trim → polished andesite
- hoarding → dark oak
- roofs → spruce, with lead or slate as deepslate tiles
**Apply:** materials should be (part role → material family → mix), with a vision model naming the family.
CLIP is too weak. The habits mined from the 950 good builds supply the mixes and trim, for example log corners and
cobblestone bases.

### 6. Builder technique is what makes it read as real
The same massing looks fake without these details:
- depth on the faces: pilasters, battered plinths, string courses, corbels, the projecting hoarding
- merlon rhythm and slits in the merlons
- dressed corner stones (quoins)
- weathering that gets mossier toward the ground
- putlog holes, and slits cut through the full wall thickness

Each of these is a few lines in a part and gets reused everywhere.
**Apply:** grow the parts library. Every new part makes every future build better at no extra cost.

### 7. Invent the unseen parts from function and site logic
These follow from how a castle works:
- the gate faces the approach road and sits opposite the keep
- the kitchen is next to the hall, with a big chimney
- the chapel faces east, with an apse
- stables and the smithy are lean-tos against the wall
- the keep entrance is up a stair through the forebuilding (for defence)
- inside the keep: a cross wall with an arcade at hall level, basement stores, guard hall, a double-height great
  hall with a gallery, chambers, and a spiral stair in a turret
- the hill is wooded below the walls, with ruined outer walls on the slope

**Apply:** the style library should carry these rules, so "build the rest" becomes a set of reasonable defaults
rather than guessing.

### 8. Rendering and looking at the result catches real bugs
Rendering caught four mistakes:
- two pilaster strips placed 15 blocks off the keep (a coordinate bug), standing alone as a pillar
- a camera inside the chapel roof
- a random tree on the gate road
- the hoarding too low

None of these would show up in the code. They show up instantly in a render.
**Apply:** every generated build gets rendered from several angles and checked, by a vision model or by simple
automatic checks: floating blocks, blocked doors and paths, overlapping parts.

### 9. The renderer needs shadows to compare with shader screenshots
Slits and doorways render pale grey, not dark, because there is no light or shadow. The photo's look comes from
shaders.
**Apply:** add simple sun shadows, ambient occlusion and dark interiors to `render_pairs.py`. That makes
render-vs-picture comparison meaningful, for people and for automatic scoring.

### 10. What it costs
This castle is about 600 lines because the library was being written at the same time. With the parts in
place, the next castle is closer to 100–150 lines, or a short spec. A model writing that takes minutes, and
compiling it takes under a second on any machine.

## How to apply it: the product route

1. **Parts library (`buildkit`)**:
   - Have: walls, crenellations, square towers, keep, gatehouse, gable roofs, round arches, terrain, trees.
   - Add: round/D-shaped towers, hip/cone/pyramid/mansard roofs, timber-framed houses, cottages, windows and doors
     by style, stairs, furniture, paths, gardens, more vegetation.
2. **A build spec format** (JSON): style, palette, and a list of parts with parameters and positions.
   `buildkit` compiles a spec to blocks, so specs are short, editable and safe to generate.
3. **Picture or prompt → spec** with a vision-language model. Give it a style guide and the part catalogue.
   It names the type, lists the parts with sizes and positions, and fills in the unseen parts using the style's
   rules. Prompts work the same way, just without a picture.
4. **Check-and-revise loop**:
   - render from the estimated camera
   - compare with the picture: outline, plus a vision-model critique ("keep too far back", "roof too low")
   - revise the spec for 2–3 rounds
5. **Learned habits as defaults**: `data/learned_*_good.json` sets merlon and window spacing, trim and wall mixes.
6. **Measure it**:
   - Run the spec route against the mesh route on the rendered benchmark pairs (`scripts/benchmark.py`) with the
     strict score.
   - Also run it on real inspiration pictures like this one, judged side by side.

Trade-off: step 3 needs a strong vision model at generation time, likely a paid API at a few cents per build.
Everything else runs locally on Mac and PC.

---

# Second test: the illustrated castle on a rock (detail pass)

The picture was a hand-drawn bird's-eye view: a castle on a limestone outcrop above a village. The brief was to
capture the fine detail and use every builder technique.
- Build: `scripts/builds/rock_castle.py` → `out/rock_castle/rock_castle.schem` (116×84×206, ~306k blocks, ~180 block
  states).
- Renderer: `render_pairs.py` now has sun shadows (shadow map) and ambient occlusion. `buildkit.render` uses them by
  default.
- Parts library: hip/pyramid roofs with flared eaves and crisp hips, arched corbel tables, timber hoardings,
  recessed windows with sills and shutters, doors with steps, timber framing, chimneys with smoke, bushes,
  hand-shaped trees, worn paths, mixed roof materials.

## New lessons

### 11. List every feature before building, then check each one in the render
I wrote down about 40 features first: three hoarded towers, the gate bridge, the cross-wall end doorways, the
latrine box, the outside stair, two chimneys on the hall, garden fences and so on. Then I built against that list.
Details are missed when the build is written from a general impression.
**Apply:** the vision model's first output is an exhaustive feature list with positions. The render-and-check
step ticks each one off.

### 12. Material discipline matters as much as shape
- **Walls:** keep the mix within one tone. My first mixes (mud brick + granite, then pale sandstone + dark
  dripstone in tan mud) read as red brick, then as camouflage. Quoins one step lighter, and continuous: dotted
  quoins read as spots.
- **Planks and thatch:** one material per element (one shed roof = one wood) with at most ~15% variation.
  Mixing per block made plaid.
- **Slate and rubble:** these are naturally noisy, so per-block mixing within one hue (tuff, tuff bricks,
  andesite, mossy stone) gives a convincing slate.

**Apply:** palettes carry a *variation level* per role: none for planks and thatch, low for walls, high for
slate, rubble and rock.

### 13. Partial-block roofs have easy-to-miss rules
A half-step lean-to roof needs *bottom* slabs between the stairs. Top slabs leave gaps that read as loose slats.
Hip lines need full blocks, not stairs, to stay crisp. A flared eave is a ring of slabs one block out.
**Apply:** put these rules inside the parts. Never hand-write roofs.

### 14. Capture the picture's character, not just its measurements
The illustration exaggerates height: a towering rock and very steep roofs. Raising the outcrop (outer ward 18,
upper ward 27 above a meadow at 5) and using steep two-up-one-in pyramids did more for the likeness than exact
footprints.

### 15. Landscape features must be sized for the viewing distance
3-wide roads disappeared in the overview and needed to be 5–6 wide. A road ran straight through a cottage and
another through a garden. Both needed moving.
**Apply:** add automatic overlap checks between parts (roads, buildings, gardens), and size features for the
expected camera.

### 16. Shadows and ambient occlusion were essential for judging the result
With them, window openings read dark, corbels and string courses cast shadows, and depth shows. Without them,
every flat-lit render looked flat, whatever the build.

### 17. Limits of vanilla blocks and of this renderer
- Autumn yellows and oranges don't exist as leaves.
- Banners, beds, chests, people and animals don't render here: they're block entities and mobs.
- Hand-drawn ink outlines have no equivalent.

I used block props for signs of life instead: carts, pens, hay, barrels, a forge, crops.

### 18. What it took
- The first full version took about 45 minutes of writing, then 4 fix rounds driven by renders: palette, roof
  slabs, roads and village placement, camera.
- Compiling the build takes under a second, and rendering 6 views about 30 seconds on the M1 Pro.
- Every fix round was found by looking at a render, not by reading the code.

## Builder techniques used (catalogue)

| Technique | Where |
|---|---|
| One-tone wall mix, mossier at the foot | `WALL` with a `low` mix; `Mix(low=...)` |
| Lighter continuous quoins | `QUOIN` on every tower and building corner |
| Battered (sloped) foundations | towers, keep plinth: wall plus outward stairs |
| Pale trim for arches and sills | `TRIM` voussoirs via `round_arch(trim=...)` |
| Crenellations with slits and rhythm | `crenellate(merlon, gap, slits)` |
| Corbelled wall-walk widening | `curtain_run`: slab walk on upside-down stairs |
| Putlog holes | `curtain_run` every 6th block |
| Arched corbel table | `corbel_table` under the keep's parapet |
| Timber hoardings with posts, gaps, brackets | `hoarding` on the keep and every tower |
| Steep flared pyramid / hip roofs, crisp hips, finials | `hip_roof(kick=True, hip=None, finial=...)` |
| Textured slate (single hue, per-block mix) | `SLATE` list |
| Gable roofs with eave course and filled gables | `gable_roof(eave=..., gable=...)` |
| Half-step lean-to roofs | `lean_to` (stairs + bottom slabs) |
| Recessed windows, sills, open-trapdoor shutters | `window` |
| Pointed (lancet) heads with flanking stairs | hall's upper windows |
| Doors with steps and arch heads | `door` |
| Timber framing: posts, beams, mid-rail, braces, plaster | `timber_wall` |
| Thick thatch eaves | hay course under the thatch |
| Chimneys with smoke | `chimney` (campfire on top) |
| Layered terrain: rock mix on steep faces, grass/moss on ledges | terrain loop |
| Vines and hanging growth on cliffs; bushes on ledges | cliff pass |
| Hand-shaped trees (oak, birch, spruce, dark oak) with branches and lumpy crowns | `tree` |
| Undergrowth: grass, ferns, flowers | final pass |
| Worn paths with ragged edges, mud and puddles in the yard | `path`, yard pass |
| Signs of life: forge, anvil, hay, barrels, carts, pens, gardens, crops, hen house | props |
| Plank bridge on log trestles, gate leaves standing open | gate section |
| Lighting: lanterns, campfires | sheds, chimneys |

## Still not matching the picture
- The outer ward is wider and squatter than drawn.
- The hall's two-light pointed windows are simplified.
- The thatch is brighter yellow than the pale straw.
- There are no autumn colours.
- The drawn walkways are lighter than ours.
- The world ends in a flat grass plane in the renders.

---

# Third test: St. Nikolai, Hamburg (gothic cathedral, terrain, interior)

The reference was a Pinterest pin of a 1:1 Minecraft build of St. Nikolai. The page needs a login, but its public
preview image (og:image) loads without one.
The user asked for:
- grey stone instead of red brick
- dark roofs instead of green copper
- realistic terrain
- a realistic interior
- every builder technique

Build: `scripts/builds/st_nikolai.py` → `out/st_nikolai/st_nikolai.schem` (216×236×176, about 1.6M blocks with
terrain; spire top at y=219 with the floor at 46). It compiles in about 2 s, and renders in about 10 s per 4 views.

## New lessons

### 19. Choose the generation method per part
The terrain is about 1.4M blocks. Writing it block by block in Python would be slow, so it's done with array
operations, with surface blocks chosen by slope and by place (riverbed, banks, cliffs, plateau). Building details
stay as code. Big uniform regions are vectorised; detailed parts are placed one by one.

### 20. A real style has its own part vocabulary
Gothic needed new parts:
- pointed traceried windows: mullions, transoms, hood moulds, sills
- rose windows with spokes and rings
- gables over portals and windows
- one-block and three-block pinnacles
- buttresses that step back with sloped tops
- flying buttresses
- octagonal spires with ribbed edges and gabled dormers
- clock faces
- recessed portals with jamb shafts, arch rings and a carved panel above the doors
- rib vaults with bosses
- clustered piers with capitals and shafts that run up to the vault

Each style needs a set like this once. After that, the next cathedral is mostly a layout.

### 21. Proportion beats ornament
The first pass had the right parts but a squat tower that ended just above the ridge. The reference's tower
clears the roof by a whole stage before the spire starts. Raising the tower 24 blocks did more for the likeness
than any added detail.
**Apply:** check the key ratios against the picture first: tower top vs ridge, spire vs tower, nave height vs
width. Then add detail.

### 22. The spiky Gothic Revival look comes from rhythm
The gables over every window, breaking the eaves line, and a pinnacle on every buttress are what make the
reference read as neo-gothic. The rule is to repeat a strong vertical accent every bay.

### 23. A cleanup pass must decide from a snapshot
The base-moulding pass checked "is my neighbour wall?" cell by cell while it was writing. Each new moulding stair
then counted as wall for the next cell, and it flooded the whole churchyard with stone. This is a classic
flood-fill bug.
**Apply:** passes that react to surroundings read a snapshot first, then write.

### 24. Light through glass sells the interior
The shadow pass ignores translucent stained glass, so sunlight comes through the windows as bright patches on
the floor and piers. That one effect made the interior read as a real church.
For realism inside:
- a lighter vault than the walls
- dark wood furniture
- a red runner
- warm lights: chandeliers, candles
- a gold focal point: the altar cross

### 25. Grass on stepped slopes shows dirt sides in-game too
The brown stripes on the slopes aren't a render bug; that's how stepped grass looks in Minecraft. I also fixed a
real renderer bug: coplanar overlay faces were failing the depth test, so the depth test now accepts equal depth.
Smoother terrain would show fewer stripes.

## Detail pass (same day)
Added:
- vaults over the transept arms (the vault part now works along either axis)
- limewashed vault surfaces between the ribs
- crockets climbing the spire's ribs
- pinnacles flanking every belfry gable and on the tower's middle stage
- three-block pinnacles on every aisle buttress
- pierced aisle parapets
- a structured rose window (yellow centre, red ring, alternating petals, pale rim)
- confessionals, an altar rail, candle stands, a star medallion with a gold centre at the crossing, a side-chapel
  altar, holy-water stoups by the doors, and wall banners on the piers

### 26. Random colour reads as noise; structure reads as design
The first rose window used the same random glass mix as the lancets and looked like a mosaic blob. Colouring by
ring and petal made it read as a rose window instantly.
**Apply:** use random mixes only for texture. Anything meant to be read as a design (roses, medallions, floors,
clocks) is drawn from its geometry.

### 27. Some blocks look right in-game but not in the preview
Wool "hangings" rendered as chunky boxes, so they became real wall banners. Banners look right in-game, but this
renderer can't draw them (along with beds, chests and heads). Choose for the game, and note what the preview
hides.

## Still different from the reference
- There's less ornament overall than the reference: fewer pinnacles and crockets, and plainer tower stages.
- There's no crypt or sacristy.
- The terrain is realistic but generic, not matched to the user's server generator.
