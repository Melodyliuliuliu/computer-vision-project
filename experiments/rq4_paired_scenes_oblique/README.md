# ⚠️ RE-RENDERED: RQ4 paired scenes, oblique view

**This is a re-render of Member A's `experiments/rq4_paired_scenes`. The original package has not been modified.**
The original first frames were rendered with an orthographic top-down camera, so the gray cylinder obstacle showed up as just a flat disk that looked much like a ball.
This version changes only the camera; the scene content is untouched.

![Comparison](data/topdown_vs_oblique_scene_01.png)

(Top row: original top-down view. Bottom row: re-rendered oblique view. The black circles mark the new Goal Force target coordinates.)

## What changed

| | Original (`rq4_paired_scenes`) | Re-rendered (this directory) |
|---|---|---|
| Camera | Orthographic, directly overhead at `(0,0,10)`, pointing down | Perspective, 45° downward pitch, 9 units from the table center, 38 mm focal length (36 mm sensor), looking at `(0,0,0)` from the side at the bottom of the image |
| Table | 8.32 × 4.8 | Scaled 4× in x and y so the table edges are out of frame (visual only; the table height is unchanged) |
| Oracle pixel fields | Top-down pixels | `center_px`, `center_norm`, and `radius_px` are reprojected with the new camera; the original values are kept in `topdown_center_px` and `topdown_radius_px` |
| Goal Force CSV | Target coordinates and angle in the top-down view | `target_coordx/y` and `target_indirect_force_angle` are reprojected |

"Up" in the image still corresponds to world +y (away from the camera), so the force directions of the 13 scene families still project to 0°, 90°, and 180°.

## What did not change

The 3D positions, sizes, colors, materials, lighting, and rigid-body settings of all objects are unchanged. `relations` (`path_clear` / `blocked_by`), `expected_initiator`, force magnitudes, captions, and splits also match the original package. `validate_oblique.py` checks these fields one by one.

## Files

```
scripts/rerender_oblique.py        open the original .blend (read-only) → swap camera → render → reproject oracle/CSV
scripts/make_goalforce_inputs.py   copied unchanged from the original package; generates this directory's gf_inputs/
scripts/validate_oblique.py        run checks + generate the contact sheet and comparison image
data/scenes/<scene>/<variant>/     input_blender.png / input_blender.csv / oracle.json
data/blender/<scene>/<variant>.blend
data/manifest_blender.json
data/blender_contact_sheet_oblique.png    overview of all 52 frames
data/topdown_vs_oblique_scene_01.png      original vs re-rendered
gf_inputs/                         same format as the original package (52 CSVs + images/ + manifest.csv + all_csvs.txt)
```

To regenerate (run from the repo root; requires `bpy` and `pillow`, tested with bpy 5.3.1; the original package used Blender 5.2.3):

    pip install bpy pillow
    python experiments/rq4_paired_scenes_oblique/scripts/rerender_oblique.py
    python experiments/rq4_paired_scenes_oblique/scripts/make_goalforce_inputs.py
    python experiments/rq4_paired_scenes_oblique/scripts/validate_oblique.py

## Checks passed (`validate_oblique.py`)

- There are 52 PNGs at 832×480 and 52 CSVs; the target coordinates and angles in the CSVs match the oracle.
- Scene content matches the original oracle (relations, expected_initiator, color assignment, shapes, force magnitudes, number of obstacles).
- Within each scene family, the target pixel, force direction, and candidate-ball pixels are identical across the 4 variants.
- Every projected object center is inside the frame and lands on the rendered object, not on the background.
- The contact sheet has been inspected by eye: every cylinder is recognizably upright, and no objects occlude each other.

## Before using this version

1. **Results are not directly comparable with the original top-down results.** The videos already generated for Part C and other parts all used top-down first frames.
2. **Downstream code assumes a top-down view.** Part C's `evaluate.py` and `extract_relations.py` assume objects are circles in the image, and make their decisions using disks drawn from the oracle's `center_px` and `radius_px`. Under perspective, nearer objects look larger and farther ones smaller, and cylinders have an upright rectangular outline, so these thresholds need to be rechecked.
3. **Direction words in the T2 prompts** (e.g. "to the upper left of") are computed from pixel coordinates and must be regenerated from the new oracle.
4. `center_px` is the projection of the object's 3D center. The point where the object touches the table is stored separately as `ground_contact_px`.
5. Run a small pilot first (e.g. factual + blocked for scene_01–03, T0) to see whether Goal Force still treats the cylinder as the striker in the oblique view, then decide whether to switch fully to this version.

## Running the pilot on HPC (Goal Force in goal-force mode)

By default this runs **the 4 variants of scene_01 with seed 11**. The caption and seed are the same as in Part C's T0 runs on the top-down first frames, so the results can be compared one-to-one with Part C's T0.

```bash
git clone -b paired-scenes-oblique-rerender https://github.com/Melodyliuliuliu/computer-vision-project
cd computer-vision-project/goal-force
# First time only: create the conda environment following goal-force/README.md, then download the weights
python scripts/download_files/download_checkpoints.py      # -> checkpoints/goal_force/step-3000.safetensors
# Run interactively:
bash ../experiments/rq4_paired_scenes_oblique/scripts/run_goalforce.sh
# Or use Slurm (first fill in the lines marked FILL in pilot.sbatch):
sbatch ../experiments/rq4_paired_scenes_oblique/scripts/pilot.sbatch
```

- To use the puck scene instead: `LIST=../experiments/rq4_paired_scenes_oblique/gf_inputs/pilot_scene_09_csvs.txt`
- Outputs go to `goal-force/checkpoints/goal_force/step-3000-videos/`. Each CSV produces one `.mp4`, plus a `-with-prompt.mp4` with the goal-force arrow drawn on it. **First check that the arrow sits on the red ball and points in the right direction**; this is the most direct way to verify the reprojected coordinates.
- Use `git clone`; do not download the zip archive. `gf_inputs/images/` contains symbolic links, which the zip breaks, and the script will then report `Missing image`.
