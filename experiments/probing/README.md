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

In `../patching/` (own README): probing's pair check run inside the generation. For the
factual / counterfactual pairs with the largest speed differences, the source generation's
component along U (or a random direction, or the whole token) is written into the target
generation's run on one object, at hi.L36, steps 10–20; the measure is the object's speed in
the video (this folder's label), as a transfer from target (0) to source (1). (The earlier
GT-video / last-domino design is in `../patching/archive_gt_end/`.)

## Steering

| File | What it does |
|---|---|
| `steer_run.py` | Loads Goal Force once and runs several conditions on one or more input CSVs (`--gen-ids`, `factual` = the four scenes; `--alphas` / `--directions` sweep). Pre-hook on the high-noise `dit.blocks[36]`; at steps 10–20, cond pass only, adds `alpha · 2.58 · d` to the tokens of one object's first-frame box in latent frames 1–20. Saves the video and a JSON log (probe prediction of every object before / after the shift at every hooked step, \|delta\| vs token norm, expert per step). |
| `measure_steer.py` | For every log: per-object mean log(1+speed) over latent frames 1–20, peak speed, moves / onset (`make_labels.labels_for`), change vs the α = 0 run, and whether the object moves in the physics ground truth (`rerender/stability.json`). Writes `steer_summary.csv` and prints a table per generation; for a sweep also `steer_dose.csv` / `steer_dose.png` (slope of the steered object's and the other participants' speed on α). |

Conditions are `direction:alpha[@Object]`: `readout` (raises speed) or `randomK` (control,
K = 0–9); the object defaults to the CSV's trigger (the object the force is applied to).

Checked on CPU with a stand-in block: only steps 10–20 of the cond pass change, only the
target box in latent frames 1–20; the probe prediction of the target rises by exactly
α · 0.486 (+0.973 at α = 2) and no other object's changes; bf16 keeps the shift
(+0.973); α = 0 leaves the input untouched. `measure_steer.py` was run on a real video.

### Dose-response over the four scenes (main steering run)

Same set-up as probing: each scene's factual generation (seed 5), the trigger (the object
the force is applied to), α = 0, 1, 2, 4 label SDs along the readout direction and along
`random0` (same length). One model load for all runs (28 generations).

```bash
cd /root/autodl-tmp
python experiments/probing/steer_run.py --gen-ids factual --alphas 0,1,2,4 \
  --directions readout,random0 \
  --video-dir /root/autodl-tmp/steer/videos --log-dir /root/autodl-tmp/steer/logs
python experiments/probing/measure_steer.py --log-dir /root/autodl-tmp/steer/logs
```

`--objects A B` steers other objects instead of the trigger (e.g. a still object as a
positive control); `--conditions` gives an explicit list; `--dry-run` lists the runs.
`measure_steer.py` adds `steer_dose.csv` and `steer_dose.png`: per generation and direction,
the steered object's change in mean log(1+speed) vs α (and its slope), and the mean change of
the **other** participants (`others_d`, `others_slope`).

What to read:
* steered slope > 0 for `readout`, ≈ 0 for `random0` → the model uses the direction;
* `others_slope` > 0 for `readout` → the change reaches the objects it collides with
  (speed propagates inside the model); ≈ 0 → it stays on the steered object;
* the achieved probe shift (printed per run) should be ≈ α · 0.486.

### Pilot (4 generations)

`straight_domino_line__move__edit_012_obj03__cf__rr`: Wood2 is moved off the line, so in
the physics ground truth the chain stops at Wood1 and both purple dominoes stay still.

| condition | question |
|---|---|
| `readout:0` | baseline: does Goal Force itself stop the chain? |
| `readout:2` | starter (Domino_Teal) +2 SD faster: does it get faster, and do the purples start to move across the gap? |
| `random0:2` | same-length random direction on the starter: is any change specific to the speed direction? |
| `readout:2@Domino_Purple` | positive control on a still object: can the direction make an object move at all? |

```bash
python experiments/probing/steer_run.py \
  --gen-id straight_domino_line__move__edit_012_obj03__cf__rr \
  --conditions readout:0,readout:2,random0:2,readout:2@Domino_Purple \
  --video-dir /root/autodl-tmp/steer/videos --log-dir /root/autodl-tmp/steer/logs
python experiments/probing/measure_steer.py --log-dir /root/autodl-tmp/steer/logs
```

Finished conditions are skipped on a rerun (`--overwrite` to redo). Each condition prints
the probe shift the model received; at α = 2 it should be about +0.97.

### Files the scripts need on the GPU machine

`experiments/probing/` (this folder), `experiments/goalforce_causalcascade/inputs/object_boxes.json`,
and in `experiments/goalforce_causalcascade/rerender/`: `inputs_P1/` (CSVs, images,
`manifest.csv`), `objects_2d.json` (object boxes) and `stability.json` (ground truth for
`measure_steer.py`). `goal-force/` with its weights must sit next to `experiments/`
(on AutoDL: `ln -s goal-force-main goal-force` if the folder has another name).
