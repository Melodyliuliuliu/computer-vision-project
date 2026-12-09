> **Archived (Dec 8, 2026).** First patching design: GT-video activations patched into the failing
> `straight_domino_line` factual generation to make the last domino fall. Set aside so that patching
> follows probing's setup (Goal Force's own generations, factual <-> counterfactual pairs, speed labels);
> the current design is in `../README.md`. Kept runnable from this folder; not maintained.

# Activation patching, tied to probing: is the probe's speed direction what carries the collision?

**Probing** (`../probing/`, `results_rr/subspaces_speed_L36/`) found a direction U in the
residual stream of Goal Force's high-noise expert at **hi.L36@s15** (entering block 36,
denoising step 15) from which each object's speed can be read: held-out R² 0.80, 0.19 at
the input layer L0; probes at steps 10, 15, 20 read each other at R² 0.75–0.80. That says
the speed is **there**. It does not say the model **uses** it.

**Target case**: `straight_domino_line__factual__rr`. In the physics ground truth (GT) all five
dominoes fall; in Goal Force's generation (seed 5) the last one (`Domino_Purple.001`) stays
up. The GT video (`gt_videos/`) is the clean run.

**Question**: if, at the probe's site, the failing generation is given the GT's value of
**only the speed direction** on the upstream dominoes, does the last domino then fall?

| condition (at L36, steps 10–20) | what is taken from GT | if the last domino falls |
|---|---|---|
| `upstream|full` | the whole token on the upstream dominoes | the upstream state at L36 is enough to carry the collision |
| `upstream|speed` | only the component along U, upstream | **the probe's speed variable is what carries it** |
| `upstream|rand<i>` | only the component along a random direction | (control) should do nothing |
| `end|full` / `end|speed` | the same on the end domino itself | the end domino's own state / speed decides it (like steering, with the GT value) |
| `seed<K>|upstream|speed` | U from another failing seed | (control) should do nothing |

Every run also records the **probe's readout** at hi.L36@s15 (predicted speed of each
domino), so the representation can be set against the generated video: in the failing
baseline, does the probe already "see" the end domino moving while the video does not?

This is denoising patching (clean into corrupted): it tests whether the site is
*sufficient* to restore the behaviour, not whether the model *needs* it.

## Files

| File | What it does |
|---|---|
| `patch_run.py` | Loads Goal Force once per call and runs one stage: `baseline`, `check-gt` or `patch` (presets `sanity`, `probe`). Writes videos, one JSON log per run (incl. the probe readout) and caches. |
| `patcher.py` | The mechanism, independent of Goal Force: pre-hooks on `blocks[L]` of both experts; capture-then-patch, full or along a basis U (`h + ((h_src − h) U) Uᵀ`, the formula of `probing/check_patch.py`); sources `gt`, `seed<K>`, `self`; the probe reader (object pooling + `check_patch.readout`); the x0 check. |
| `regions.py` | Token regions on the 21 × 30 × 52 DiT grid: `upstream`, `end`, `all`. `python regions.py` prints a map. |
| `measure_patch.py` | Video metrics (recovery, causal order, specificity, below) and the probe-vs-video columns, per run against the same seed's baseline and the GT video. |
| `plot_patch.py` | `probe_patch_<metric>.png` (region × mode bars) and `probe_vs_video.png`. |
| `selftest.py` | CPU test of the mechanism with a stand-in two-expert model and the real `FlowMatchScheduler`: 18 checks, incl. the `check_patch` identities for the subspace patch and the probe readout. |
| `measure_selftest.py` | CPU test of the metrics on synthetic domino videos: 12 checks. |
| `gt_videos/straight_domino_line__factual.mp4` | The GT rollout: 81 frames, 832 × 480, 15 fps, frame 0 within 1.7/255 of the conditioning image. |

Reused from `../probing/` (not modified): `results_rr/subspaces_speed_L36/speed.{npz,json}`
(U, the probe, 10 random directions), `check_patch.py` (patch formula, readout),
`common.py` (jobs, boxes, token grid), `extract_activations.py` (pipeline loading exactly as
for probing and steering), `make_labels.py` (motion measurement). `goal-force/` is not modified.

## How one patched step works

```
for each denoising step t in the window (10-20), for each CFG pass (cond, uncond):
    source latents  x_src = (1 - σ_t)·z_gt + σ_t·noise      (GT video on this generation's noise path)
    1. capture  model_fn(..., latents=x_src)   pre-hook on blocks[36] stores h_src[region]
    2. patch    model_fn(..., latents=x_t)     pre-hook on blocks[36]:
                    full:   h[region] = h_src[region]
                    speed:  h[region] = h + ((h_src − h)·U) Uᵀ          (U = probe's speed direction)
                    rand i: the same with random_U[i]
    the output of 2 goes to the sampler
probe reader (hook after the patch, step 15, cond pass): pool h over each domino's box per
latent frame, predicted log(1+speed) = check_patch.readout(pooled)
```

* **Site** = probing's: residual stream entering block 36 of the high-noise expert (after
  the ControlNet residual of block 35); same pre-hook and site name as probing and steering.
  Subspace modes are refused at other layers or at steps > 20 (low-noise expert), where U
  was not found (`--allow-any-site` overrides).
* **Same conditioning**: the capture pass is the same `model_fn` call (expert, timestep,
  text, first-frame `y`, force control video); only the latents differ.
* **GT path** = Goal Force's training path (`FlowMatchScheduler.add_noise`) with the
  generation's own initial noise, so the source is in distribution at every σ and equals
  the generation at step 0.
* **Both CFG passes** are patched (`--passes cond` for the cond pass only).

## Regions (`python experiments/patching/archive_gt_end/regions.py`)

Chain = objects named `Domino*`, left to right: Teal (receives the force) → Wood1 → Wood2 →
Purple → **Purple.001 (end)**. First-frame boxes (`rerender/objects_2d.json`), the same boxes
the probe pools over. Latent frames 1–20 (`--frames`).

| region | tokens / frame | what it is |
|---|---:|---|
| `upstream` | 378 | one rectangle over the first four dominoes and the gaps between them, padded 1 token; the vases behind the chain are inside it |
| `end` | 78 | the last domino's box, padded 1 token |
| `all` | 1560 | everything (sanity checks) |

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

**4. Probe vs video** (the link to probing)

* `probe_end`, `probe_upstream`: the probe's readout at hi.L36@s15 recorded during the run
  (`gen` tag), mean over latent frames 1–20 of the predicted log(1+speed) of the end domino /
  of the four upstream dominoes
* `video_end_box`, `video_upstream_box`: the same quantity measured from the video in each
  domino's box (the label the probe was trained on)
* `d_probe_end`, `d_video_end_box`: change vs the baseline of the same seed;
  `R_probe` = recovery of `probe_end` (baseline 0, probe on the GT path 1; the GT-path readout
  comes from `check-gt`)

Before reading patch results, check on the GT video (printed first): `COA` = 1, `O_e` = 1,
large tilt. On the committed GT video: onsets at pixel frames 1, 7, 13, 20, 27, `COA` 1,
`O_e` 1, tilt 86°, all 81 frames segmented.

## Running it (AutoDL, goalforce env; run from the folder that holds `experiments/` and `goal-force/`)

```bash
export OUT=/root/autodl-tmp/patch

# 0. CPU self-tests (any machine)
python experiments/patching/archive_gt_end/selftest.py              # 18 checks -> ALL OK
python experiments/patching/archive_gt_end/measure_selftest.py      # 12 checks -> ALL OK

# 1. baseline: seed 5 fails in this setup? (+ trajectory, + probe readout)
python experiments/patching/archive_gt_end/patch_run.py baseline --seeds 5 --out-dir $OUT
python experiments/patching/archive_gt_end/measure_patch.py --out-dir $OUT --baseline

# 2. GT video vs generation (+ probe readout on the GT path)
python experiments/patching/archive_gt_end/patch_run.py check-gt --seeds 5 --out-dir $OUT

# 3. plumbing: self = baseline; gt|head|0-49|all looks like the GT video
python experiments/patching/archive_gt_end/patch_run.py patch --seeds 5 --preset sanity --out-dir $OUT

# 4. the probe experiment: L36, steps 10-20, upstream / end x full / speed / rand0 / rand1
python experiments/patching/archive_gt_end/patch_run.py patch --seeds 5 --preset probe --out-dir $OUT

python experiments/patching/archive_gt_end/measure_patch.py --out-dir $OUT
python experiments/patching/archive_gt_end/plot_patch.py --out-dir $OUT                  # --metric R_tilt / R_probe / O_e ...
```

**Two GPUs.** Run two processes on the same `--out-dir`, one per GPU; `--shard k/n` gives
each every n-th run (each process keeps its own model copy in CPU RAM, so check `free -g`):

```bash
# round 1 (independent): baseline on GPU 0, check-gt on GPU 1
CUDA_VISIBLE_DEVICES=0 python experiments/patching/archive_gt_end/patch_run.py baseline --seeds 5 --out-dir $OUT &
CUDA_VISIBLE_DEVICES=1 python experiments/patching/archive_gt_end/patch_run.py check-gt --seeds 5 --out-dir $OUT &
wait
# round 2: sanity + probe, split in two
CUDA_VISIBLE_DEVICES=0 python experiments/patching/archive_gt_end/patch_run.py patch --seeds 5 --preset sanity probe --shard 0/2 --out-dir $OUT &
CUDA_VISIBLE_DEVICES=1 python experiments/patching/archive_gt_end/patch_run.py patch --seeds 5 --preset sanity probe --shard 1/2 --out-dir $OUT &
wait
python experiments/patching/archive_gt_end/measure_patch.py --out-dir $OUT
```

`--vram-limit` (GB of each expert kept on the GPU, default 16, the rest streamed from CPU
every forward) is the other speed knob: on a 48 GB card try 36–40, on 80 GB 60–70.

Optional failure → failure control (needs a second failing seed K):
`patch_run.py baseline --seeds K`, then `patch_run.py patch --seeds 5 --preset probe --control-seed K`
(only the missing run is added). `--steps 15` patches the probe's own step only.
`--dry-run` on any `patch_run.py` call lists runs, token counts and buffer sizes without a
GPU; finished runs are skipped on a rerun (`--overwrite` to redo).

Cost with one seed, in units of one plain generation T: baseline 1, check-gt ≈ 1, sanity 6
(three runs patched at every step), probe 8 × ≈ 1.2 ≈ 10. About **18 T** in all.

### What to look at

| check | expected | if not |
|---|---|---|
| `check-gt` frame-0 diff | ≲ 3/255 (committed GT: 1.7) | GT render ≠ conditioning frame |
| `check-gt` x0_hat videos | from mid σ on, the GT motion; error falls as σ falls | conditioning or timing mismatch: stop |
| `check-gt` probe on the GT path | end domino's predicted speed clearly above the baseline's | the probe does not separate falling from standing here |
| `self|...` sanity runs | identical to the baseline | hooks change something they should not |
| `gt|head|0-49|all` | ≈ the GT video | GT latent or path wrong |
| `upstream|speed` vs `upstream|rand*` | speed ≫ rand ≈ 0 | effect not specific to the speed direction |
| `upstream|speed` vs `upstream|full` | close: speed carries it; much lower: more than speed is needed | |
| `end|*` | high | the end domino's own state decides; not evidence of transport on its own |
| `R_probe` vs `R_speed` | move together | representation changes but the video does not (or the reverse) |
| `valid` | true for runs counted as recovery | high R with `O_e` = 0 or low `prec` = false recovery |

### Outputs (`--out-dir`)

`videos/`, `logs/` (one JSON per run: condition incl. mode, region info, step → expert,
`src_vs_tgt` = relative size of source − target and of the applied change per step,
`probe_readout` = predicted log speed per domino and latent frame, by tag `gen` / `source` /
`gt`), `cache/` (`traj_seed<K>.pt`, `z_gt__*.pt`), `baseline_summary.csv`,
`patch_summary.csv`, `figures/`.

## Limits

* Sufficiency only (denoising patching).
* U was found on 35 re-rendered generations across four scenes; it reads speed, not
  "will fall". Patching it tests speed as the carrier of the collision, nothing more.
* The GT-path source sees the GT video at every noise level; `full` patching late or on the
  end domino copies appearance. The `speed` / `rand` comparison and the causal-order
  metrics are what separate transport from copying.
* One scene, one seed so far: the result is about this generation until repeated on other
  failing seeds.
