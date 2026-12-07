# Part C: representation probing (RQ2)

**Question.** Which physical variables of the generated scene can a linear probe read from
Goal Force's internal activations, at which DiT block and at which denoising step? Is that
more than the inputs alone already give?

The probes produce two things for Part B: a chosen layer, step and subspace for the
activation-patching experiments (RQ3), and a tool that checks the patch was applied correctly.

`goal-force/` and A's `goalforce_causalcascade/` are not modified. Everything is driven by
`experiments/goalforce_causalcascade/inputs/manifest.csv` (21 pairs, 35 generations, 4 scenes).

## Pipeline

| Step | Script | GPU | Output |
|---|---|---|---|
| 0 | `download_weights.py --root DIR` | no | Wan2.2-I2V-A14B + Goal Force ckpt (~125 GB), symlinked into `goal-force/` |
| 1 | `extract_activations.py` | yes | `<gen_id>.pt` pooled activations + the generated video |
| 2 | `make_labels.py` | no | `object_frames.csv`, `grid_flow.npz` (targets from the generated videos) |
| 3 | `train_probes.py` | no | `results/sweep.csv`, `results/baseline_meta.csv` |
| 4 | `plot_results.py` | no | `results/figures/<var>_{heatmap,layers}.png` |
| 5 | `select_subspace.py` | no | `results/subspaces/<var>.{npz,json}`, `selected.csv` |
| 6 | `check_patch.py` | no | patch-correctness checks for B |
| 7 | `step_transfer.py --var V --layer L` | no | does a probe trained at one step read the variable at other steps |
| 8 | `extra_checks.py` | no | speed on moving rows only; contact vs a 20-shuffle null |
| test | `tests/synthetic_e2e.py --work DIR` | no | runs steps 3 to 6 on synthetic data with a planted signal |

```bash
conda activate goalforce          # python 3.11, torch 2.7.1+cu128 (the README's torch 2.5/cu121 does not support RTX 50xx)
R=/var/tmp/$USER/goalforce        # local NVMe; weights, activations, videos
python experiments/probing/download_weights.py --root $R
python experiments/probing/extract_activations.py --out-dir $R/acts --video-dir $R/videos
L=experiments/probing/results/labels
python experiments/probing/make_labels.py --video-dir $R/videos --out-dir $L
# 4 BLAS threads per worker: without the limit each worker grabs every core (~20 min on 64 cores)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python experiments/probing/train_probes.py --acts-dir $R/acts --labels-dir $L --jobs 16
python experiments/probing/plot_results.py
python experiments/probing/select_subspace.py --acts-dir $R/acts --labels-dir $L
python experiments/probing/step_transfer.py --acts-dir $R/acts --labels-dir $L --var speed --layer 36 --expert hi
python experiments/probing/check_patch.py --pair-demo --acts-dir $R/acts --labels-dir $L \
  --subspace experiments/probing/results/subspaces/speed.npz --out experiments/probing/results/pairs_speed.csv
```

## What is recorded (`extract_activations.py`)

The pipeline is loaded and called exactly as in `goal-force/scripts/inference/inference_goal_force.py`:
the same checkpoint, negative prompt, 50 steps, CFG 5 and seed 5 (the `run_inference.sh`
default). The saved video is therefore a normal Goal Force output. One change is needed on
32 GB cards: `--vram-limit 16` (GB of weights kept on the GPU).

* **Sites.** `hi.L{n}` / `lo.L{n}` is the residual stream *entering* DiT block n of the
  high-noise / low-noise expert, read with a forward **pre-hook** on `dit.blocks[n]`. That is after
  the ControlNet residual of block n-1 has been added, i.e. exactly what block n reads.
  `L40` is the input of the output head. B must patch at the same site (a pre-hook that
  modifies `args[0]`).
* **Input-only baselines.**
  * `L0`: the patchified noisy latent concatenated with the image-condition latent, before any block.
  * `ctrl`: the ControlNet patch embedding of the force/mass control video.
* **Steps.** The default steps are 0, 2, 5, 10, 15, 20, 25, 35 and 49 of 50.
  * With `sigma_shift = 5` and the 0.875 boundary, steps 0–20 run the high-noise expert with the trained ControlNet.
  * Steps 21–49 run the low-noise expert.
  * The exact split is stored in `meta.step_info`.
* **Low-noise ControlNet.** The official script loads ControlNet weights only into `controlnet`. `controlnet2`, used by the low-noise expert, keeps its zero-initialised output convs, so the force signal is injected only during the high-noise steps. `meta.zero_conv_l1` records this.
* **CFG.** Only the conditional pass of classifier-free guidance is recorded.
* **Pooling.** Pooling happens inside the hook, stored as fp16. A full token map is 32760 × 5120 per site and step.
  * `obj`: the mean over the tokens inside each object's first-frame box (`object_boxes.json`) for each of the 21 latent frames.
  * `grid`: 6 × 13 cells (5 × 4 tokens each).
  * `global`: the mean over the whole frame.
  * Latent frame 0 is pixel frame 0; latent frame k covers pixel frames 4k−3 … 4k.

## Targets (`make_labels.py`)

All labels come from the **generated** video, because the probe asks what the model represents
about its own output. Each target is aligned to the 21 latent frames.

| Variable | Unit | Type | Definition |
|---|---|---|---|
| `moved` | object × frame | clf | box changed vs frame 0 (A's `object_timing.py` rule) |
| `speed` | object × frame | reg | log(1 + mean optical-flow speed in the box) |
| `velocity` | object × frame | reg | mean flow (vx, vy) in the box |
| `direction` | object × frame | dir | (cos, sin) of the flow direction, only where speed > 0.5 px/frame; ridge on (cos, sin) |
| `will_move` | object, read at frame 0 | clf | the (non-trigger) object will move at some point: is the collision outcome already represented? |
| `contact` | object × frame | clf | a non-trigger object starts moving in this frame (collision onset) |
| `grid_speed`, `grid_velocity` | cell × frame | reg | flow in each of the 6 × 13 cells |

## Probing protocol (`probe_lib.py`, `train_probes.py`)

- Object-level probes use event-graph participants only (`--include-bystanders` to change):
  bystander boxes light up from occlusion, as noted in `object_timing.py`.

* **Folds.** Leave-one-scene-out (4 folds). Every frame, object and both halves of each
  factual/counterfactual pair of a scene stay in one fold.
* **Probe.** Standardisation and PCA (256 components) are fitted on the training fold only. The
  probe is ridge (regression) or L2-logistic (classification). The penalty is chosen by inner
  grouped CV on the training fold.
* **Scores.** R² for regression, AUROC for classification, and mean cos(angle error) for
  `direction` (0 = chance, 1 = perfect; angular error is also reported). The headline `score`
  is the **mean over the 4 held-out scenes of the within-scene metric** (`fold_mean`).
  Pooling out-of-fold predictions across scenes (`pooled_score`) mixes in per-scene offsets,
  which can push input-only AUROCs below 0.5.
  A classification fold is scored only if the held-out scene has at least 5 samples of each
  class (`fold_n_pos`). This matters for `contact`, where the instability scenes have almost
  no collision onsets.
* **Hyperparameters.** The chosen penalties per fold are stored in `hparams`. The grids are
  ridge alpha 1e-1 … 1e5 and logistic C 1e-6 … 1.
* **Controls and baselines.**
  * Shuffled labels: each unit's label sequence (one object or cell in one video) is swapped
    with another unit's from the same scene, and the probe is trained and scored on these labels.
  * Input-only: `L0` and `ctrl`.
  * Geometry-only (`baseline_meta.csv`), with no activations. For objects: latent-frame index
    (and its square), is-trigger, box centre and size, and distance to the force point. For
    grid cells: frame index and cell position.

## Subspace for B (`select_subspace.py`, `check_patch.py`)

* **Candidates.** Blocks L4–L36 of the high-noise expert (steps 0–20).
  * The force is injected only there.
  * By step 49 the latent is almost the finished video, so `moved` and `speed` are readable
    from the input itself, and a patch that late cannot change the outcome.
  * The input-only sites (`L0`, `ctrl`) and the head input (`L40`, not a block) are excluded.
* **Gate.** A candidate is valid only if its score beats every control by 0.05 (`--min-gain`):
  * `L0` at the same step, clipped at chance;
  * the shuffled-label control;
  * the geometry-only baseline.

  The variable as a whole also needs its less-biased `loso_selected` score (below) to beat the
  controls by 0.05, and the chosen site must beat `L0` in all held-out scenes but at most one.
  A variable that fails gets `"validated": false` and no `.npz`. Report it as a negative result
  and do not patch it.
* **Recommendation for patching.** A validated variable is `"recommended": true` only if, on
  ≥ 10 aligned factual/counterfactual pairs, the **held-out** probe readout difference
  correlates with the label difference at r ≥ 0.5 (`pair_check` in the json,
  `subspaces/<var>_pairs.csv`). Held-out means leave-one-scene-out predictions; both halves of a
  pair share a scene, so the probe never saw either.
* **Plateau rule.** Several layers usually tie. Among valid candidates within one standard
  error (across scenes) of the best margin over `L0`, the earliest layer is chosen, so the
  patch has the most downstream computation to act on. `best_margin_key` in the json records
  the raw argmax.
* **Less biased estimate.** `loso_selected_*` holds each scene out in turn, makes the
  selection on the others, and scores the held-out scene at that pick.
* **Basis.** `U` (5120 × r) is an orthonormal basis in raw activation space, built from probe
  directions with iterative nullspace projection. `random_U` holds same-rank random bases for
  the control.
* **Patch.** At the selected hook, step and tokens:
  `h_patched = h_orig + (h_cf - h_orig) @ U @ U.T`
* **Checking.** `check_patch.py --orig --cf --patched --subspace` verifies three things:
  * the U-component of the patched activations equals the counterfactual's;
  * the orthogonal complement equals the original's;
  * a no-change patch is the identity.
* **Pair check.** `--pair-demo` runs on the real factual/counterfactual pairs:
  * Does the held-out probe's readout difference track the label difference? Measured as the
    correlation across pairs and as sign agreement.
  * How much of the refitted probe's readout difference does a U-patch transfer, compared with
    random subspaces? This is ≈1 vs ≈0 by construction, so it is a check of the export, not
    evidence about the model.

## Results (35 generations, 4 scenes, leave-one-scene-out)

The score is the within-scene metric averaged over the held-out scenes. Chance is 0.5 for
AUROC and 0 for R² and cos. Negative R² means worse than predicting the held-out scene's own
mean. Controls are the best value over the high-noise steps.

| Variable | Metric | Selected (hi expert) | Score | LOSO-selected | L0 (input) | ctrl | Shuffled | Geometry | Best low-noise site | Beats L0 in |
|---|---|---|---|---|---|---|---|---|---|---|
| speed | R² | **hi.L36@s15** | **0.74** | 0.74 | −0.71 | −0.57 | −0.26 | −0.31 | lo.L32@s25 0.81 | 4/4 scenes |
| grid_speed | R² | **hi.L32@s20** | **0.79** | 0.78 | −0.07 | 0.03 | −0.03 | −0.08 | lo.L4@s49 0.85 | 4/4 |
| contact | AUROC | **hi.L28@s10** | **0.93** | 0.90 | 0.67 | 0.43 | 0.81 | 0.71 | lo.L32@s35 0.96 | 3/3 * |
| moved | AUROC | hi.L4@s10 | 0.92 | 0.97 | 0.79 | 0.79 | 0.68 | 0.83 | lo.L32@s25 0.97 | 4/4 |
| velocity (vx, vy) | R² | hi.L28@s15 (weak) | 0.12 | 0.16 | −1.61 | −1.13 | −0.35 | −1.13 | lo.L28@s49 0.35 | 3/4 |
| direction | cos | hi.L12@s20 (weak) | 0.69 | 0.70 | 0.60 | 0.63 | 0.58 | 0.61 | lo.L4@s49 0.79 | 4/4 |
| will_move | AUROC | not validated | (0.95) | 0.80 | 0.52 | 0.76 | 0.54 | 0.81 | lo.L28@s25 0.99 | – |
| grid_velocity | R² | not validated | (0.10) | −0.31 | −0.13 | −0.27 | −0.07 | −0.10 | lo.L28@s35 0.10 | – |

\* `simple_platform_collapse` has no collision onset, so `contact` is scored on 3 scenes.
`will_move` is scored on 2 scenes: the other two have fewer than 5 objects of one class.

The full sweep (117 site-steps × 8 variables, with pooled scores, per-scene scores, shuffled
controls and penalties) is in `results/sweep.csv`. Figures are in `results/figures/`.

**Findings**

1. **Speed is computed inside the network during the high-noise steps.**
   * It is not in the input: R² ≤ −0.5 at `L0` and `ctrl` for every high-noise step.
   * It grows with depth and with denoising step: R² ≈ 0 at step 0, then 0.5–0.6 at step 5,
     then 0.6–0.76 at steps 10–20 in blocks 32–36 (`speed_layers.png`).
   * The ControlNet only injects the force during these steps, so this is where the motion the
     force causes first becomes linearly readable.
   * It is speed *magnitude*, not just motion on/off. On moving object-frames only (41% of
     rows), held-out R² is 0.81 and Spearman 0.85, consistent across all 4 scenes
     (`extra_checks.json`).
   * On the 21 real factual/counterfactual pairs, the held-out readout difference tracks the
     label difference (r = 0.92; `subspaces/speed_pairs.csv`).
2. **Collision onset (`contact`) is readable from step 10 in blocks 28–40 (AUROC ≈ 0.93).**
   * Input-only and geometry-only controls stay at or below 0.71.
   * The within-scene shuffled control is high, though: 0.78 ± 0.03 over 20 shuffles, max
     0.82, and none reaches 0.93 (`extra_checks.json`). Much of the signal is "when in the clip
     collisions happen", so the clean margin is about 0.15.
   * Only about 90 onsets exist in 3 scenes.
   * Per pair, the held-out readout does **not** track how an edit changes collisions (r = 0.21).
     Collision onset is decodable, but this subspace is not recommended for patching.
3. **Whether something moves (`moved`) is readable everywhere from block 4 on.**
   * Geometry alone already gets 0.83, so the representational gain is modest (about 0.1).
   * The held-out pair correlation is only 0.20, so it is not recommended for patching.
4. **Velocity components and direction are weak.**
   * Velocity (vx, vy) reaches R² 0.12 at `hi.L28@s15`, and about 0.1 across steps 10–20
     (`step_transfer_velocity_L28.png`).
   * Its held-out pair correlation, 0.62 for vx, passes the recommendation rule, so it is
     exported. Treat it as a weak, secondary subspace: it explains little variance.
   * Direction is only 0.07 above the scene's typical direction, and its pair correlation is
     0.10. Report it as a negative result.
5. **The collision outcome at frame 0 (`will_move`) is not represented beyond geometry.** The
   less-biased estimate, 0.80, does not beat geometry-only at 0.81.
6. **At late low-noise steps, everything is readable from the input.** At step 49 the noisy
   latent is almost the video: speed R² 0.46 at `L0`. That is why candidates for B are restricted
   to the high-noise expert.

**Step transfer (B patches a step range).**
* The speed probe trained at s10 or s15 reads s10–s20 at R² 0.66–0.76, but s0–s2 at only about 0.2.
* The contact probe trained at s10 reads s2–s20 at AUROC 0.84–0.94.
* The `moved` probe reads all high-noise steps (s5 onward 0.89–0.95).

### Selected for B

| Use | Variable | Hook | Steps | Rank | Held-out pair r | File |
|---|---|---|---|---|---|---|
| **main** (velocity magnitude) | speed | pre-hook `pipe.dit.blocks[36]` | 10–20 (fitted at 15) | 1 | 0.92 | `subspaces/speed.npz` |
| whole-frame alternative | grid_speed | pre-hook `pipe.dit.blocks[32]` | 10–20 (fitted at 20) | 1 | 0.95 | `subspaces/grid_speed.npz` |
| weak, secondary | velocity (vx, vy) | pre-hook `pipe.dit.blocks[28]` | 10–20 (fitted at 15) | 2 | 0.62 | `subspaces/velocity.npz` |
| not recommended | contact, moved, direction | – | – | – | 0.21, 0.20, 0.10 | exported for reference only |

All three recommended variables are flavours of motion speed. **No collision variable passes
the pair rule**, so RQ3 has no validated collision subspace from this data. The `contact`
export (`pipe.dit.blocks[28]`, fitted at step 10, transfers across steps 2–20) can serve as an
exploratory patch, labelled as such.

Each `subspaces/<var>.json` lists the hook, timestep, scores, controls, `pair_check` and the
patch formula. `selected.csv` has one row per variable with `validated` and `recommended`.

## Notes for B (patching)

* **Classifier-free guidance.** Probes were trained on the **conditional** pass only. The
  unconditional pass sees the same latent and control signal (the ControlNet runs in both),
  so decide whether to patch both passes. Patching only the conditional pass is the cleaner
  intervention to report, but its effect is scaled by CFG.
* **Step range.** A subspace fitted at one step is only worth patching across a range if it
  transfers. `results/step_transfer_<var>_L<layer>.png` shows this for the selected layers.
* **Fallback direction.** If patching along `U` does nothing, try a difference-of-means
  direction (mean counterfactual minus mean factual activation at the site). Probe
  directions divide by the per-dimension std, which favours low-variance dimensions.
* **`lo.ctrl` is untrained.** It is the low-noise ControlNet's patch embedding. Its
  zero-convs are zero, so it never reaches the DiT. It is kept only as a reference.
* **Patch site.** Use a forward pre-hook on `dit.blocks[L]` that replaces `args[0]`, on the
  tokens of the object box (or all tokens). Then run `check_patch.py` on dumps of
  orig / cf / patched at that site.

## Rerun on the re-rendered inputs

B patches on the re-rendered CausalCascade inputs (`goalforce_causalcascade/rerender/inputs_P1`,
branch `goalforce-rerender`, identical to `main`). Compared with the first run above, **two
things change at once**:

* **First frames.** The dominoes start at rest instead of mid-fall, the L-turn's second leg is
  moved 10 cm, and objects sit on the floor (see `rerender/README.md`).
* **Caption.** The P1 caption (Goal Force training style) replaces the CausalCascade Level-1
  prompt (P0).

Differences between the two runs can therefore not be pinned on the rerender alone.

* **Boxes.** `common.load_jobs` reads boxes for these inputs from `rerender/objects_2d.json`.
  It converts the pixel boxes (y from the bottom) to normalised boxes (y from the top), keeps
  dynamic objects only, and looks each frame up by the CSV's `image`; mass edits reuse the
  factual frame.
  * The object sets and participant roles are the same as in the first run.
  * Only the starter domino's box moves by more than 3% of the frame.
* **Pairs.** `check_patch.pair_table` takes pairs and roles from the activation metadata, so
  it works for any input set.
* **Running it.** `run_rerender.sh` runs the rerun in three stages:
  1. 4 factual generations, then `transfer_check.py`, which scores the frozen first-run speed
     probe on them;
  2. the other 31 generations;
  3. labels, sweep, figures and selection, with the **unchanged** gate.

  Outputs go to `results_rr/`. `results/` stays as the first run.

### Rerun results (35 re-rendered generations, same gate)

Selected subspaces are in `results_rr/subspaces/` (`selected.csv` + one `.json`/`.npz` per
variable). `results_rr/subspaces_speed_L36/` holds speed forced to the first run's site,
hi.L36@s15 (`select_subspace.py --key`), which still passes the gate (4/4 scenes) and the
pair check.

**grid_velocity crash (fixed).** The first selection run segfaulted in the grid_velocity pair
check. The cause was `probe_lib.metrics`: for 2-column targets `np.corrcoef(y, pred)` treated
every row as a variable and built an N x N matrix. It now flattens both arrays first.
* The "pearson" column for velocity and grid_velocity in `sweep.csv` (both runs) is therefore
  meaningless; nothing reads it.
* R², selection and the pair check are unaffected.
* After the crash, the remaining variables were run separately and merged into one
  `selected.csv`.

| var | first run | rerun | recommended (rerun) |
|---|---|---|---|
| **speed** | hi.L36@s15, R² 0.74, pair r 0.92, recommended | hi.L28@s15, R² 0.80, pair r 0.81 | yes |
| speed, forced to hi.L36@s15 | – | R² 0.80, pair r 0.88 | yes |
| grid_speed | hi.L32@s20, recommended | hi.L32@s15, R² 0.80, pair r 0.66 | yes |
| velocity | hi.L28@s15, R² 0.12, pair r 0.63, recommended (weak) | hi.L16@s15, R² 0.31, pair r 0.24 | **no (dropped)** |
| grid_velocity | not validated | hi.L28@s20, R² 0.42, pair r 0.30 | no |
| direction | hi.L12@s20, not recommended | hi.L28@s20, cos 0.78, pair r 0.39 | no |
| contact | hi.L28@s10, not recommended | not validated: the probe is no better than box geometry alone (AUROC 0.81) | – |
| moved | hi.L4@s10, not recommended | not validated: geometry alone gives AUROC 0.94, gain +0.049 < 0.05 | – |
| will_move | not validated | not testable: almost every object eventually moves, so too few negatives per scene | – |

**For B.** Use `results_rr/subspaces_speed_L36/speed.npz` (hi.L36@s15) when patching the
re-rendered inputs.
* It is the same site as the first run (`results/subspaces/speed.npz`), so the results stay
  comparable.
* It has the stronger pair check (r 0.88 vs 0.81).
* The gate's own pick, `results_rr/subspaces/speed.npz` (hi.L28@s15), is an equally valid
  alternative.
* grid_speed (hi.L32@s15) is still the grid alternative.
* velocity is no longer recommended.

**Speed replicates.**
* **Every site reads it.** All hi.L28/L32/L36 sites at steps 10–20 read per-object speed at
  R² 0.74–0.83 (first run 0.52–0.76).
* **Why the pick moved to L28.** The selector takes the shallowest layer within one standard
  error of the best margin, so hi.L28 wins the tie.
* **A magnitude, not just moving vs still.** At hi.L36@s15 on moving objects only
  (`extra_checks.json`): R² 0.77, Spearman 0.88.
* **It holds across denoising steps** (`step_transfer_speed_L36.csv`). Between steps 10, 15
  and 20, a probe trained at one step reads the others at R² 0.75–0.80.
* **The first run's probe still works.** Frozen and scored on all 35 re-rendered generations
  (`transfer_speed.json`):
  * hi.L36 reads R² 0.83, 0.85 and 0.86 at steps 10, 15 and 20 (moving only: 0.56–0.66);
  * hi.L32@s10 reads 0.77.

**Labels changed with the inputs (caveat).** The re-rendered videos move much more.
* The fraction of objects that moved went from 0.07 to 0.68 in ball_drop and from 0.32 to 0.78
  in platform.
* Bystanders, objects outside the causal chain, now eventually move in 94% of cases, up from
  49%. This could be real collapse, or global or camera motion that the box-based labels pick
  up.
* The input-only L0 site now reads some speed (R² 0.12–0.26 at steps 10–20; negative in the first run), so part of
  the speed signal may be scene-wide motion rather than per-object physics. The margins over
  L0 (+0.6) are still large.
* The same shift explains why will_move is degenerate, and why moved and contact no longer
  beat the geometry-only controls.

## Storage

Weights (~125 GB), activations (~2.2 GB per generation, ~77 GB total) and videos live in
`/var/tmp/$USER/goalforce` on the local NVMe. That is not backed up, and systemd may clean
`/var/tmp` after long inactivity. Everything needed for the report goes in
`experiments/probing/results/` in the repo: sweep CSVs, figures and subspaces.

## Limitations

* **Sample size.** There are only 35 generations and 4 scenes. Scores are LOSO estimates with
  high variance, so read them as relative comparisons across layers and steps. Adjacent
  heatmap cells for `contact` and `will_move` differ by up to about 0.1 from noise alone.
* **The gate was tuned after the fact.** The scene-count, `loso_selected` and pair-check
  criteria were added after seeing which variables passed the first version of the gate. They
  were added to reject results that looked like noise (`grid_velocity`, `will_move`), not to
  admit any.
* **Penalty at the grid edge.** Many logistic fits pick the smallest C, and ridge fits for
  velocity pick the largest alpha. For AUROC and cos the strong-penalty limit is the
  class-mean-difference direction and the scores are scale-invariant, so this does not bias
  them. For velocity it means there is nothing to learn.
* **Force direction and magnitude are not probed.** Within this subset they are constant per
  scene (force 30, one angle per scene), so they are perfectly confounded with the scene and
  untestable under LOSO.
* **Fixed boxes.** Object labels use the first-frame box, the same convention as `object_timing.py`. An object that moves far leaves its box, so the late-frame object labels are noisy. The grid targets avoid this.
* **Optical-flow labels.** These come from generated videos and inherit their artefacts.
