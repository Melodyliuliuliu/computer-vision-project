# Re-rendered first frames (Goal Force setting: at rest, then perturbed)

Goal Force's training scenes start **at rest**: dominoes stand upright and balls lie
still until a direct force acts on one object. Two of our four CausalCascade scenes
start from an already-falling domino instead. This folder rebuilds the first frames
from CausalCascade's own `.blend` files: same camera, HDRI, lights, materials and
objects. The domino scenes are put into static equilibrium, and every frame is
re-rendered with a path tracer at Goal Force's native 832×480. `CausalCascade/` is
read only, never modified.

![overview](compare/overview_factual.jpg)

(left: CausalCascade original, stretched to 832×480 as Goal Force sees it; right: rebuilt)

## Files

| File | What it is |
|---|---|
| `rebuild_scenes.py` | Loads each `.blend`, applies the RQ2 edit, applies the fixes below, renders it (Cycles). `--simulate` runs the physics checks. |
| `frames/*.png` | 15 rendered first frames, 832×480 RGB: 4 factual and 11 geometric counterfactuals. Mass edits are invisible, so they reuse the factual frame. |
| `objects_2d.json` | Per frame: 2D centre and box of every object in Goal Force CSV coordinates (x right, y from the **bottom**), plus dynamic flag, mass and 3D location. |
| `scene_fixes.json` | Per frame: every change made to the CausalCascade scene, and the key-light parameters. |
| `stability.json` | Physics check per variant: the original scene, the rebuilt scene with no force, and the rebuilt scene with a small push. Gives per-object displacement, rotation and a moved flag. |
| `push_sweep_l_turn.json` | Push-strength sweep for the L-turn scene (see below). |
| `make_inputs.py` | Builds Goal Force CSVs from these frames into `inputs_P1/` (P1 caption, force 30). `--force 100` writes `inputs_P1_f100/`. |
| `inputs_P1/` | 35 CSVs for 21 pairs, in the same format and naming as `../inputs*/`, with an `__rr` suffix. Also holds `manifest.csv`, `all_csvs.txt` and `previews/`. |
| `make_compare.py`, `compare/` | Original vs rebuilt, one image per variant. |
| `save_scenes.py`, `blend/*.blend` | The 8 rebuilt domino scenes (factual + 7 geometric counterfactuals) saved as standalone `.blend` files (plain git, ~6 MB each, HDRI packed), so ground-truth rollouts need only `blend/`, not `CausalCascade/`. See "Saved scenes" below. |

## Saved scenes (`blend/`)

`python save_scenes.py` (Blender 5 + `CausalCascade/` needed once) writes, per domino
variant, the scene behind `frames/<tag>.png` at rest, before any push: `build()` →
`setup_render()` → `add_key_light()`. It checks that the scene-fix log and every object's
2D centre match `scene_fixes.json` and `objects_2d.json` (all 8: identical, 0 px).

`CausalCascade/` is not on this branch. To re-run `save_scenes.py` or `rebuild_scenes.py`
(e.g. after changing a scene fix), bring back what they read from `main`:

```bash
git checkout origin/main -- CausalCascade/.gitattributes CausalCascade/tables/rq2_pairs.parquet \
  CausalCascade/annotations/interventions CausalCascade/source_scenes/blender/Domino_Series
git lfs pull --include "CausalCascade/**"
```

**Bevels are not in these files, on purpose.** `add_bevels()` bakes each box's object
scale (e.g. 0.2 × 0.8 × 1.8) into its mesh. The size is unchanged, but Bullet simulates
the scaled and the unscaled box differently: with bevels, the L-turn factual chain stops
at the corner for every push from 6° to 10°, while without them it passes (as in
`stability.json`, which was simulated without bevels). The bevel modifier alone does not
change the physics; the scale baking does. So the files keep the geometry `stability.json`
validated, and carry `gt_bevels_pending = True`. A renderer must simulate on the file as
is, record the trajectory, then call `rebuild_scenes.add_bevels()` and drive the objects
from the recorded poses.

Checks on the saved files (reloaded from disk):

| check | result |
|---|---|
| no force: nothing moves | 8 / 8 |
| 7° push: same moved objects as `stability.json` `rebuilt_pushed` | 8 / 8 |
| frame 0 rendered from the file + `add_bevels()` (64 samples) vs `frames/<tag>.png` | mean \|diff\| 0.46 and 0.38 / 255 (straight factual, L-turn delete) |

## What changed in the scenes

**Domino scenes: at rest.** CausalCascade starts the chain with a domino leaning at 30°
in mid-air. We stand it upright on the floor at the start of the line, at the same
spacing as the rest of its line (`x = -3.0` in both scenes). Nothing else is moved,
except as noted below.

**Floor contact (all scenes).** CausalCascade's floor collider is a triangle mesh with
Bullet's default 4 cm margin. Its objects were therefore placed about 5 cm in the air,
so they drop onto that margin and never touch the visible floor (no contact shadow).
We use a box collider for the floor and a 1 mm margin everywhere. Objects resting on
the floor are then snapped onto it: dominoes, vases, decorations, the bottom blocks of
the stack, the platform pillars. Objects meant to be airborne (the dropped ball) or
resting on other objects are left as they are.

**L-turn: second leg moved 10 cm toward the corner.** In CausalCascade the falling
corner domino only grazes `Domino_5`. Its leaning start happens to produce that graze
every time. Started from rest and nudged, the corner reaches `Domino_5` in only 5 of 16
push settings, so the factual outcome would be a coin flip. Moving
`Domino_5/6/7` and the target sphere by Δy = −0.10 m fixes this. Sweep over 32 push
settings (tilt 5–15°, applied over 1–4 frames):

| variant | chain passes the corner |
|---|---:|
| factual | 30 / 32 |
| delete `Domino_3` | 3 / 32 |
| move corner aside | 4 / 32 |
| scale `Domino_3` shorter | 0 / 32 |
| scale corner narrower | 0 / 32 |

All five variants match CausalCascade's outcomes at the same time in 23 of 32 settings.
The target sphere's collider was a convex hull of a UV sphere, which rolls away on its
own from its bottom pole vertex. It is now a true sphere.

**Instability scenes: geometry unchanged.** As decided earlier, the ball held in the air
and the overhanging plank stay as t=0 snapshots of a scene that is about to move. Only
floor snapping and rendering changed.

**Render-only.** Box-shaped dynamic objects get a bevel of 6% of their thinnest side,
so edges catch the light like real wood or plastic. Sphere colliders get smooth
shading, because low-poly UV spheres show facets in Cycles. Collision shapes are
unchanged.

## Physics check (`python rebuild_scenes.py --simulate`)

Objects that move within 5 s (more than 5 cm or 5°). "Pushed" means the starter is
tipped 7° about its leading bottom edge over 2 frames, then released.

| variant | rebuilt, no force | rebuilt, pushed | CausalCascade original |
|---|---|---|---|
| straight factual | nothing | all 5 dominoes | all 5 dominoes |
| straight delete purple | nothing | teal, wood ×2 | teal, wood ×2 |
| straight move wood2 | nothing | teal, wood1 | teal, wood1 |
| L-turn factual | nothing | D1–D7 + sphere | D1–D7 + sphere |
| L-turn delete D3 | nothing | D1, D2, corner | D1, D2, corner (+ sphere rolling away by itself) |
| L-turn move / scale ×2 | nothing | D1–D4 | D1–D4 (+ sphere rolling away by itself) |
| ball drop, platform (all) | same as original | — | — |

Every domino variant is in static equilibrium, and a small push reproduces
CausalCascade's causal outcome. The reference rollouts therefore still describe what
should happen.

## Rendering

- Cycles path tracing on CPU, 256 samples (adaptive), OpenImageDenoise with albedo and
  normal passes, indirect clamp 10. CausalCascade used EEVEE, which gave the HDRI no
  real shadows.
- Rendered directly at 832×480 with the source camera, horizontal FOV kept. There is
  no 854→832 stretch any more.
- AgX view transform and the HDRIs are kept from the source.
- Key light: all four HDRIs are interiors (windows and ceiling lamps), which in a path
  tracer give only faint shadows. A sun lamp (3 W/m², 6° wide) is added in the direction
  of one of the HDRI's bright sources. Candidates are cells with at least 30% of the
  brightest cell's energy, and we pick the most back- or side-lit one so shadows fall
  toward the camera. Elevation is clamped to 30–60°. Skipped in `ball_drop`, which has
  its own lamps (their point-sized bulbs get a 25 cm radius for soft penumbrae).
  `--key-strength 0` turns it off.

## Reproduce

```bash
# Blender 5.x as a Python module (the .blend files are Blender 5.0), Python 3.11
pip install bpy==5.0.1 "numpy<2" "pandas<2.3" "pyarrow<20" pillow
cd experiments/goalforce_causalcascade/rerender
python rebuild_scenes.py --simulate          # ~10 s, writes stability.json
python rebuild_scenes.py                     # ~2 min per frame on 2 CPU cores
python rebuild_scenes.py --only straight --samples 64     # quick preview
python rebuild_scenes.py --save-blend        # also writes blend/<tag>.blend (gitignored)
python make_inputs.py && python ../preview_inputs.py --inputs rerender/inputs_P1
python make_compare.py
```

Running Goal Force on these inputs:

```bash
cd goal-force
LIST=../experiments/goalforce_causalcascade/rerender/inputs_P1/all_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
```

`inputs_P1/batch1_csvs.txt` lists the 15 non-mass generations (4 factual + 11
delete/move/scale counterfactuals), with the straight-domino factual first as a pilot.
`batch2_csvs.txt` lists the 20 mass-pair generations.

## Ground-truth rollouts (`render_rollouts.py`)

Ground-truth videos of the 8 domino variants in Goal Force's own format: 81 frames, 15 fps,
832×480, frame 0 = the first frame Goal Force was given. Needs only `blend/`.

Per variant: push the starter exactly as for `stability.json` (7° over 2 frames), step
Bullet at the scene's own 24 fps / 20 substeps (changing the fps would change the
physics), record every dynamic object's pose at every sim frame, keep the sim frames
closest to t = k/15 s (error ≤ 0.3 sim frame, 12 ms), then turn physics off, add the
bevels and render each kept frame with the objects at their recorded poses.

Outputs in `rollouts/<tag>/`:

| File | What it is |
|---|---|
| `video.mp4` | 81 frames, 15 fps, H.264 |
| `trajectory.json` | Per output frame: time, sim frame, and per dynamic object its 3D location, quaternion (wxyz), 2D centre and box (832×480, y from the **bottom**, projected with the render camera). `summary`: per object `moved`, `onset_s`, `max_disp_m`, `final_rot_deg` from the full 24 fps trajectory, same rule as `stability.json`. `check_vs_stability_json`: moved objects vs `stability.json`. |
| `frames/*.png` | The rendered frames (gitignored; `--resume` skips existing ones) |

All 8 variants: moved objects match `stability.json`. Straight factual: all five dominoes
fall, the last one at 1.67 s.

The 2D boxes in `trajectory.json` are projected after `setup_render()` (832×480 camera),
so they line up with the rendered pixels. `objects_2d.json` was projected before it and
sits 1–3 px lower in y.

```bash
# Python 3.11 env, separate from the Goal Force one
pip install bpy==5.0.1 "numpy<2" pillow imageio-ffmpeg
cd experiments/goalforce_causalcascade/rerender
python render_rollouts.py --no-render                       # physics + trajectory.json, ~2 s
python render_rollouts.py --only straight --frames 0,40,80 --samples 16   # quick look
python render_rollouts.py --device OPTIX --samples 128      # all 8 on an NVIDIA GPU (or CUDA)
python render_rollouts.py --samples 64                      # all 8 on CPU (~35 s/frame on 2 cores)
```

## Caveats

- The reference videos in `manifest.csv` are still CausalCascade's. They start from the
  leaning domino, and in the L-turn scene the second leg is 10 cm off. They show the same
  causal outcome (which objects move, in which order), not the same pixels or timing.
  For the 8 domino variants, `rollouts/` holds rollouts of the rebuilt scenes instead.
- The ground-truth push (7° tilt over 2 frames) is not calibrated to Goal Force's force 30.
  Compare which objects move and in what order; absolute timing only roughly.
- The force angle is the image-space direction from the trigger to the next participant
  (e02), as in `../inputs/`. For the upright dominoes it now really is a push, not a
  stand-in trigger.
