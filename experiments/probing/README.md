# Steering and activation patching on the re-rendered inputs

Working branch for steering / activation patching of Goal Force on the re-rendered
CausalCascade scenes (`experiments/goalforce_causalcascade/rerender/`). Branched from
`goalforce-rerender`; the probing files below are **copies** from `part-c-probing` at
`62d982d` (that branch is not modified). Full probing write-up: `README.md` on `part-c-probing`.

## What is here

| File | From | Used for |
|---|---|---|
| `common.py` | `part-c-probing`, unchanged | jobs from a manifest; with `--inputs-dir .../rerender/inputs_P1` the object boxes come from `rerender/objects_2d.json` |
| `extract_activations.py` | `part-c-probing`, unchanged | pipeline loading and the step / cond-pass counting that a steering hook reuses |
| `make_labels.py` | `part-c-probing`, unchanged | per-object optical-flow speed of a generated video |
| `probe_lib.py` | `part-c-probing`, unchanged | probe helpers |
| `check_patch.py` | `part-c-probing`, unchanged | checks that a patch did what it should |
| `download_weights.py` | `part-c-probing`, unchanged | downloads the ~133 GB of weights Goal Force needs and links them into `goal-force/` (for a machine that has none, e.g. HPC) |
| `results_rr/subspaces_speed_L36/speed.{npz,json}`, `speed_pairs.csv` | `part-c-probing` | **the speed direction to steer along** (see below) |
| `results_rr/labels/object_frames.csv` | `part-c-probing` | speed labels of the 35 re-rendered generations (for the steering scale) |
| `../goalforce_causalcascade/inputs/object_boxes.json` | `main`, unchanged | participant roles; `common.load_jobs` reads it for every input set |

## The speed direction (re-rendered inputs)

Probing was rerun on the 35 re-rendered generations (`part-c-probing`, `results_rr/`):

* Recommended site for patching: **hi.L36@s15** (high-noise expert, pre-hook on
  `dit.blocks[36]`, denoising step 15), object-pooled. Held-out R² 0.80, pair check r 0.88.
* The first run's probe (original frames) still reads speed on the re-rendered
  generations: R² 0.83 / 0.85 / 0.86 at steps 10 / 15 / 20; straight_domino_line 0.92
  (`transfer_speed.json` on `part-c-probing`). The two directions are not identical
  (cosine 0.53), so use this rerun one.
* A probe trained at one of steps 10, 15, 20 reads the others at R² 0.75–0.80, so one
  direction can be applied over steps 10–20.

`speed.npz` holds `U` (5120×1, unit), `readout` (5120×1), `mean`, `std`, `pca`, `coef`,
`intercept` and `random_U` (10 random unit directions, for controls).

* **Sign.** `readout = -0.188 · U`: **U points toward lower speed.** To make an object
  faster, add along `readout / |readout|` (= −U).
* **Prediction.** predicted log(1+speed) = `readout · (h − mean) + intercept`, with `h` the
  object-pooled activation at hi.L36@s15.
* **Scale.** The label (log(1+speed), participants only) has std 0.486. Moving `h` by
  0.486 / 0.188 ≈ **2.58** along the readout direction raises the prediction by one label
  standard deviation. Steering strength α (in label SDs) therefore means a shift of
  2.58·α along `readout / |readout|`.

## Activation patching

In `../patching/` (own README): ground-truth video activations patched into failing
`straight_domino_line__factual__rr` generations, to test whether the collision is carried
from the upstream dominoes to the last one inside the model.

## Steering

| File | What it does |
|---|---|
| `steer_run.py` | Loads Goal Force once and runs several conditions on one input CSV. Pre-hook on the high-noise `dit.blocks[36]`; at steps 10–20, cond pass only, adds `alpha · 2.58 · d` to the tokens of one object's first-frame box in latent frames 1–20. Saves the video and a JSON log (probe prediction of every object before / after the shift at every hooked step, \|delta\| vs token norm, expert per step). |
| `measure_steer.py` | For every log: per-object mean log(1+speed) over latent frames 1–20, peak speed, moves / onset (`make_labels.labels_for`), change vs the α = 0 run, and whether the object moves in the physics ground truth (`rerender/stability.json`). Writes `steer_summary.csv` and prints a table per generation. |

Conditions are `direction:alpha[@Object]`: `readout` (raises speed) or `randomK` (control,
K = 0–9); the object defaults to the CSV's trigger (the object the force is applied to).

Checked on CPU with a stand-in block: only steps 10–20 of the cond pass change, only the
target box in latent frames 1–20; the probe prediction of the target rises by exactly
α · 0.486 (+0.973 at α = 2) and no other object's changes; bf16 keeps the shift
(+0.973); α = 0 leaves the input untouched. `measure_steer.py` was run on a real video.

### Pilot (4 generations)

`straight_domino_line__move__edit_012_obj03__cf__rr`: Wood2 is moved off the line, so in
the physics ground truth the chain stops at Wood1 and both purple dominoes stay still.

| condition | question |
|---|---|
| `readout:0` | baseline: does Goal Force itself stop the chain? |
| `readout:2` | starter (Domino_Teal) +2 SD faster: does it get faster, and do the purples start to move across the gap? |
| `random0:2` | same-length random direction on the starter: is any change specific to the speed direction? |
| `readout:2@Domino_Purple` | positive control on a still object: can the direction make an object move at all? |

On AutoDL (goalforce env), with this branch's `experiments/` next to `goal-force/`:

```bash
cd /root/autodl-tmp
python experiments/probing/steer_run.py \
  --gen-id straight_domino_line__move__edit_012_obj03__cf__rr \
  --conditions readout:0,readout:2,random0:2,readout:2@Domino_Purple \
  --video-dir /root/autodl-tmp/steer/videos --log-dir /root/autodl-tmp/steer/logs
python experiments/probing/measure_steer.py --log-dir /root/autodl-tmp/steer/logs
```

Add `--dry-run` to the first command to check the job, boxes and conditions without a GPU.
Finished conditions are skipped on a rerun (`--overwrite` to redo). Each condition prints
the probe shift the model received; at α = 2 it should be about +0.97.

What to read in the table:
* starter speed rises with `readout:2` but not with `random0:2` → the direction is used;
* purples stay still under `readout:2` → transfer needs contact (as physics);
  purples move → motion crosses the gap without contact;
* `readout:2@Domino_Purple` makes the purple move → the direction can drive an object; if
  not, steering at this site is too weak and the starter result is not interpretable.

### Files the scripts need on the GPU machine

`experiments/probing/` (this folder), `experiments/goalforce_causalcascade/inputs/object_boxes.json`,
and in `experiments/goalforce_causalcascade/rerender/`: `inputs_P1/` (CSVs, images,
`manifest.csv`), `objects_2d.json` (object boxes) and `stability.json` (ground truth for
`measure_steer.py`). `goal-force/` with its weights must sit next to `experiments/`
(on AutoDL: `ln -s goal-force-main goal-force` if the folder has another name).
