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
| `measure_patch.py` | The metrics below: recovery (`R_speed`, `R_tilt`, `R_pix`), causal order (`COA`, `O_e`, `lag_err`), specificity (`IoU_eff`, `prec`, `rec`, `IoU_pres`) and a `valid` flag per run. |
| `measure_selftest.py` | CPU test of the metrics on synthetic domino videos (GT, failure with the purple domino leaning on the end one, good / copied / noisy patches): 10 checks. |
| `plot_patch.py` | Step-sweep curve, layer × step heat map, region bar charts from `patch_summary.csv`. |
| `selftest.py` | CPU test of the patching mechanism with a stand-in two-expert model and the real `FlowMatchScheduler`: 13 checks of the hooks, sources and regions. Run it after any change to `patcher.py` / `regions.py`. |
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

## Metrics (`measure_patch.py`)

Notation: GT video $V^{gt}$, baseline of seed $s$ $V^b_s$, patched run $V^p_{s,c}$; pixel
frames $\tau = 0..80$, latent frames $k$ with pixel windows $W_k$; chain $o_1..o_5$, end
$e = o_5$, previous domino $o_4$; $B_o$ first-frame box. All at 416×240.
Change vs frame 0: $c_\tau(x) = 1[\,|g_\tau - g_0| - \mathrm{med}_x|g_\tau - g_0| > \theta_d\,]$, $\theta_d = 0.08$.

**End-domino zone.** The end domino is measured in its landing zone
$Z_e = [x_1, x_1 + h] \times [y_0, y_1]$ (right of $B_e$, one domino height $h$ wide), not in
$B_e$: in a failure the purple domino leans on the end one and enters $B_e$ while the end
domino stays up (`measure_selftest.py` shows the box counting that as a fall). Other
dominoes are measured in their boxes. `--end-zone box` switches back.

**1. Recovery** (0 = failing baseline of the same seed, 1 = GT; seeds with
$|m^{gt} - m^b| \le \varepsilon$ get NaN)

* $m_{speed} = \frac{1}{20}\sum_{k=1}^{20} \log(1 + \lVert \bar u_{Z_e}(k) \rVert)$, mean flow in $Z_e$
* $m_{tilt}$ = mean over the last 20 frames of $|\varphi_\tau - \varphi_0|$: angle from vertical of the
  principal axis of the end domino's colour mask in $[\text{centre of } B_e,\ x_1 + h] \times [y_0, y_1]$
  (colour = median over the centre of $B_e$ in the video's own frame 0, tolerance `--color-tol`)
* $R = (m(V^p) - m(V^b_s)) / (m(V^{gt}) - m(V^b_s))$ for both → `R_speed`, `R_tilt`
* `R_pix` $= (\epsilon_b - \epsilon_p)/\epsilon_b$, $\epsilon$ = mean $|g - g^{gt}|$ in $Z_e$ over the last 20 frames

**2. Validity (causal order)**

* onset $\tau_o$ = first pixel frame whose changed fraction in the object's region ≥ 0.10 ($\infty$ if never)
* `COA` $= \frac14 \sum_{i=1}^{4} 1[\tau_{o_i} < \tau_{o_{i+1}} < \infty]$ (ties and non-falls count as wrong)
* `O_e` $= 1[\tau_{o_4} < \tau_e < \infty]$: 0 with a falling end domino = it fell before being hit (copied)
* `lag_err` $= |(\tau_e - \tau_{o_4}) - (\tau^{gt}_e - \tau^{gt}_{o_4})|$, `R_COA` as above

**3. Specificity**

* $D_{A,B}(x) = \frac{1}{80}\sum_{\tau=1}^{80} |g^A_\tau - g^B_\tau|$; $\Delta_p = 1[D_{V^p, V^b} > \theta_\Delta]$ (what the patch changed),
  $\Delta^* = 1[D_{V^{gt}, V^b} > \theta_\Delta]$ (what had to change), $P = \Omega \setminus \mathrm{dilate}_2(\Delta^*)$
* `IoU_eff` $= |\Delta_p \cap \Delta^*| / |\Delta_p \cup \Delta^*|$, `prec` $= |\Delta_p \cap \Delta^*| / |\Delta_p|$, `rec` $= |\Delta_p \cap \Delta^*| / |\Delta^*|$
* `IoU_pres` $= |\neg\Delta_p \cap P| / |\neg\Delta_p \cup P|$
* at $\theta_\Delta$ = `--theta-delta` (0.05) and averaged over `--theta-sweep` (0.02–0.10) → `*_auc`

**Validity flag** `valid` = `R_speed` ≥ 0.5 and `R_pix` ≥ 0.5 and `O_e` = 1 and `prec` ≥ 0.5
(`--r-min`, `--prec-min`). `IoU_pres` is compared with the failure → failure control's,
printed under the table. A run with high R but `O_e` = 0 or low `prec` is a false recovery.

Before reading patch results, check on the GT video (printed first): `COA` = 1, `O_e` = 1,
large tilt. If not, the zone or the thresholds do not fit the render.

## Running it (AutoDL, goalforce env, this branch's `experiments/` next to `goal-force/`)

```bash
cd /root/autodl-tmp
OUT=/root/autodl-tmp/patch

# 0. once, on any machine (CPU): the logic and the metrics still work
python experiments/patching/selftest.py
python experiments/patching/measure_selftest.py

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
python experiments/patching/plot_patch.py --out-dir $OUT            # --metric R_tilt / O_e / prec ...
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
