# Activation patching: does the collision signal travel along the chain inside Goal Force?

Target case: `straight_domino_line__factual__rr`. In the physics ground truth (GT) all five
dominoes fall (`rerender/stability.json`, `rebuilt_pushed`); in Goal Force's generations
the last one (`Domino_Purple.001`) can stay standing. We have no generation in which it
falls, so the "clean" run is built from the **GT video**: its latent, put on the same
flow-matching noise path the sampler uses, run through the same model with the same
conditioning. Patching that run's residual stream into a failing generation asks:

> If the **upstream** part of the chain (the dominoes before the last one, and the gaps
> between them) is made to look internally the way it does for the GT video, does the
> **last** domino then fall by itself?

If yes, and only when the upstream region is patched (not the background, not a
same-size random set of tokens, not another failing seed's activations), the model
carries the collision from upstream to the end domino internally, and the failure is in
the upstream state. If only patching the end region itself works, that is trivial: it
copies the answer.

This is **denoising** patching (clean into corrupted), so it tests whether a site is
*sufficient* to restore the behaviour, not whether the model *needs* it (Heimersheim &
Nanda 2024). Recovery is normalised as in Zhang & Nanda 2024 / Wang et al. 2023:
0 = the failing baseline, 1 = the GT video.

## Files

| File | What it does |
|---|---|
| `regions.py` | Token regions on the 21 × 30 × 52 DiT grid: `upstream`, `end`, `background`, `all`, `shuffled` (see below). `python regions.py` prints a map. |
| `patcher.py` | The mechanism, independent of Goal Force: pre-hooks on `blocks[L]` of both experts, a `model_fn` wrapper that runs capture-then-patch, and the sources (`gt`, `seed<K>`, `self`). Also the trajectory recorder and the x0 check used by `check-gt`. |
| `patch_run.py` | Loads Goal Force once per call and runs one stage: `baseline`, `check-gt` or `patch` (conditions and presets below). Writes videos, a JSON log per run and caches. |
| `measure_patch.py` | Per video: speed / moved / onset of every chain domino (`probing/make_labels.labels_for`), pixel error vs GT in the end domino's box; recovery `R_speed`, `R_pix` per run against the same seed's baseline. |
| `plot_patch.py` | Step-sweep curve, layer × step heat map, region bar charts from `patch_summary.csv`. |
| `selftest.py` | CPU test with a stand-in two-expert model and the real `FlowMatchScheduler`: 13 checks of the hooks, sources and regions. Run it after any change to `patcher.py` / `regions.py`. |
| `gt_videos/` | **Put the GT video here** (see `gt_videos/README.md`). |

Reused from `../probing/`: `common.py` (jobs, boxes, token grid), `extract_activations.py`
(`load_pipe`, `make_dataset`, negative prompt: the pipeline is loaded exactly as for
probing and steering), `make_labels.py` (motion measurement). `goal-force/` is not modified.

## How one patched step works

```
for each denoising step t in the patched window, for each CFG pass (cond, uncond):
    source latents  x_src  (gt: (1 - σ_t)·z_gt + σ_t·noise ; seedK: that seed's x_t ; self: own x_t)
    1. capture  model_fn(..., latents=x_src)   pre-hook on blocks[L] stores h_src[L][region]
    2. patch    model_fn(..., latents=x_t)     pre-hook on blocks[L] sets h[L][region] = h_src[L][region]
    the output of 2 goes to the sampler; nothing else changes
```

* **Site**: residual stream entering DiT block L (forward pre-hook on `blocks[L]`, after
  the ControlNet residual of L−1), the same site name `L{n}` as probing and steering.
  `head` = input of the output head. Hooks sit on both experts (high noise: steps 0–20,
  low noise: steps 21–49 with 50 steps); only the one that runs fires.
* **Same conditioning**: the capture pass is the same `model_fn` call (expert, timestep,
  text, first-frame `y`, force control video), only the latents differ.
* **GT path**: `z_gt = VAE(GT video)`; `x_t = (1−σ_t) z_gt + σ_t·noise` with the
  generation's own initial noise. This is Goal Force's training path
  (`FlowMatchScheduler.add_noise`), so the source is in distribution at every σ; at step 0
  (σ = 1) source and generation coincide. (Plug-and-Play-style inversion of the GT video
  is an alternative not implemented here.)
* **Both CFG passes** are patched by default (`--passes cond` for the cond pass only, as in
  steering).
* **Buffers**: only the region's tokens are stored, per layer. Upstream on all 40 blocks
  ≈ 3.1 GB (kept on GPU below `--gpu-buffer-gb`, else on CPU; `--buffer cpu` forces CPU).
  With region `all`, use layer `head`: identical to taking the source's whole prediction,
  0.3 GB.

## Regions (`python experiments/patching/regions.py`)

Chain = objects named `Domino*`, left to right: Teal (receives the force) → Wood1 → Wood2 →
Purple → **Purple.001 (end)**. Boxes are first-frame boxes (`rerender/objects_2d.json`).
Latent frames 1–20 (`--frames`; frame 0 is the conditioning frame).

| region | tokens / frame | what it is |
|---|---:|---|
| `upstream` | 378 | one rectangle over the first four dominoes and the gaps between them, padded 1 token (`--pad`); the vases behind the chain are inside it |
| `end` | 78 | the last domino's box, padded 1 token |
| `background` | 991 | the rest, minus a 1-token guard ring (`--guard`) |
| `shuffled` | 7560 in total | as many tokens as `upstream`, random positions outside `end` (control) |
| `all` | 1560 | everything |

```
.........                                    .......
......... UUUUUUUUUUUUUUUUUUUUUUUUUUU EEEEEE .......   rows 12–25 of 30, frame 10
......... UUUUUUUUUUUUUUUUUUUUUUUUUUU EEEEEE .......   U upstream, E end,
......... UUUUUUUUUUUUUUUUUUUUUUUUUUU        .......   . background, blank = guard
.........                             ..............
```

The boxes are where the dominoes stand at frame 0. A falling Purple swings into the end
box; that is part of what is being tested, not a leak.

## Running it (AutoDL, goalforce env, this branch's `experiments/` next to `goal-force/`)

```bash
cd /root/autodl-tmp
OUT=/root/autodl-tmp/patch

# 0. once, on any machine (CPU): the logic still works
python experiments/patching/selftest.py

# 1. baselines: which seeds fail? (video + latent trajectory per seed)
python experiments/patching/patch_run.py baseline --seeds 5-12 --out-dir $OUT
python experiments/patching/measure_patch.py --out-dir $OUT --baseline

# 2. does the GT video line up with the generation?
python experiments/patching/patch_run.py check-gt --seeds 5 --out-dir $OUT

# 3. plumbing: self must equal the baseline; gt|head|0-49|all should look like the GT video
python experiments/patching/patch_run.py patch --seeds 5 --preset sanity --out-dir $OUT

# 4. when is the outcome decided? (failing seeds only)
python experiments/patching/patch_run.py patch --seeds 5,6,7 --preset step-sweep --out-dir $OUT

# 5. where? one block at a time, in the window(s) that mattered in 4
python experiments/patching/patch_run.py patch --seeds 5,6,7 --preset layer-sweep --steps 5-9 --out-dir $OUT

# 6. is it the upstream region? controls at the best block / window
python experiments/patching/patch_run.py patch --seeds 5,6,7 --preset regions --layers 20 --steps 5-9 \
    --control-seed 8 --out-dir $OUT

python experiments/patching/measure_patch.py --out-dir $OUT
python experiments/patching/plot_patch.py --out-dir $OUT
```

(The window `5-9`, block `20` and seed `8` above are placeholders: take them from the
step sweep, the layer sweep and the failing-seed list.) `--dry-run` on any `patch_run.py`
call lists the runs, token counts and buffer sizes without a GPU. Finished runs are skipped
on a rerun (`--overwrite` to redo). Each run is one full 50-step generation plus one
extra forward per patched step and CFG pass.

### What each check says

| check | expected | if not |
|---|---|---|
| `check-gt` frame-0 diff | ≲ 3/255 vs the CSV image | GT render ≠ conditioning frame (camera, light, resolution) |
| `check-gt` x0_hat videos | from mid σ on, show the GT motion; error falls as σ falls | conditioning or frame timing does not match; stop here |
| `self\|all\|0-49\|upstream`, `self\|head\|0-49\|all` | identical to the baseline | hooks change something they should not |
| `gt\|head\|0-49\|all` | ≈ the GT video | GT latent or path wrong |
| step sweep, `gt\|head\|W\|all` | R high only in early / mid windows | late windows: the GT appearance is copied (expected; uninformative) |
| step sweep, `gt\|all\|W\|upstream` | R > 0 in some early / mid window | the end domino's fate does not depend on the upstream state in any window |
| regions | upstream ≫ background ≈ shuffled ≈ 0; `seed<K>` (failure → failure) ≈ 0 | effect is not specific to the upstream state |
| `end` region | high | trivial upper bound (copies the answer); not evidence on its own |

### Outputs (`--out-dir`)

`videos/` (one mp4 per run), `logs/` (one JSON per run: condition, region info, step →
expert, `rel_diff_src_vs_tgt` = how different source and target activations were at
each patched step and block), `cache/` (`traj_seed<K>.pt`, `z_gt__*.pt`),
`baseline_summary.csv`, `patch_summary.csv`, `figures/`.

## GT video requirements

Same 81 frames and 832 × 480 as a Goal Force generation, first frame = the CSV's
conditioning image (`rerender/inputs_P1/straight_domino_line__factual__rr.png`), and the
**same time span** as Goal Force's 81 frames (Goal Force writes them at 15 fps: 5.4 s).
`patch_run.py` resizes other sizes and cuts longer videos to 81 frames with a warning,
but cannot fix a different frame rate: if the GT was rendered at another rate, resample
it to 81 frames over the intended time span before using it.

## Limits

* Denoising patching shows sufficiency only. Necessity would be the reverse (failing
  generation's upstream into a run where the end domino falls); with no such generation
  it would have to use the GT path as the base, which is not implemented.
* The GT-path source sees the GT video at every noise level; patching too late or too
  much copies appearance. The step sweep, the `end` / `background` / `shuffled` controls
  and the failure → failure control are what separate transport of the collision from
  copying.
* Regions use first-frame boxes; motion that leaves them is not tracked.
