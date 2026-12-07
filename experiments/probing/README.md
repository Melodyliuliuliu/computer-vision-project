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

## Status

* Code copied, nothing run on this branch yet.
* To do: a steering script (hook on `dit.blocks[36]`, cond pass only, steps 10–20, tokens of
  one object's first-frame box in latent frames 1–20, shift 2.58·α along the readout
  direction), with α = 0 / +1 / +2 / +3, random-direction and positive controls.
