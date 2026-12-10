# Pair activation patching, set up as probing

**Probing** (`../probing/`, `results_rr/subspaces_speed_L36/`) found a direction U in the
residual stream of Goal Force's high-noise expert at **hi.L36@s15** from which each
object's speed can be read (held-out R² 0.80, 0.19 at the input layer L0; probes at steps
10/15/20 read each other at R² 0.75–0.80). Its pair check showed, **simulated on pooled
features**, that swapping the U component between the factual and the counterfactual
generation of a pair moves the readout with the label (21 pairs, r 0.88).

That says the speed is **readable** at that site. This folder asks whether the model
**uses** it: run the same swap **inside the generation** and measure the video.

Everything is as in probing: Goal Force's own generations of the 21 factual /
counterfactual pairs of `rerender/inputs_P1` (seed 5), participant objects, their
first-frame boxes (the probe's pooling boxes), and the label of `make_labels.py`
(mean optical-flow speed in the box, as log(1+speed)). No physics ground truth is used.

> The earlier design (GT video patched into the failing `straight_domino_line` factual
> generation to make the last domino fall) is in `archive_gt_end/`, unchanged and runnable.


**Summary of all results: [`FINDINGS.md`](FINDINGS.md).**

## Results (seed 5, Dec 9, 2026)

`results_pair_seed5/ANALYSIS.md`: writing the probe's direction U moves the readout fully
(T_probe 1.00) but not the motion (T_video 0.09, the same as random directions 0.08); the
whole object token at the same site moves it (0.57) and, in the straight chain, makes the
next domino move too. Steering results: `../probing/results_steer_dose/`. The ball_drop mass
pair is excluded (generations not reproducible; contrast changed sign).

## Question and conditions

For a pair (generation S = source, T = target, same seed) and an object o whose token box
is the same in both, write S's activation into T's run on o's tokens (latent frames 1–20)
at hi.L36, steps 10–20, conditional pass:

| mode | what is taken from S | reads as |
|---|---|---|
| `speed` | only the component along U: `h + ((h_S − h)·U) Uᵀ` | **the probe's speed direction carries o's speed** |
| `rand0`, `rand1` | only the component along a random unit direction | control, should do nothing |
| `full` | the whole token | upper reference: how much of o's speed is decided at this site at all |
| self (`--self-check`) | T's own activations | sanity: must reproduce T's video |

Both directions of each pair are run (factual → cf and cf → factual).

**Source = S's own run, cached.** The record stage generates every generation once with a
hook that stores, at hi.L36 and steps 10–20, the projection of every token on
[U, random_U] and the full activation on the tokens of the objects to be patched. That is
exactly what probing read from S. The patch stage writes it into T. (Re-running S under T's
conditioning would not be S's activation: in a pair the first frame or the mass input differs.)

## Metrics (`measure_patch.py`)

Per participant object, from the video (`make_labels.labels_for`):
$m$ = mean log(1+speed) over latent frames 1–20; from the run's probe readout at
hi.L36@s15: $r$ = mean predicted log(1+speed) over the same frames. $m_S, m_T, r_S, r_T$ come
from the record-stage runs of S and T.

* `T_video` $= (m_{patched} - m_T) / (m_S - m_T)$ on the patched object: 0 = T, 1 = S
* `T_probe` $= (r_{patched} - r_T) / (r_S - r_T)$: what the representation received
  (≈ 1 for `speed` and `full`, ≈ 0 for `rand`: checks the mechanism)
* `others_T`: mean `T_video` over participants that were **not** patched and whose own
  $|m_S - m_T| \ge \varepsilon$ (0.03); `others_absd`: their mean $|m_{patched} - m_T|$
  → does the change reach other objects?
* self-check: max $|m_{patched} - m_T|$ and mean pixel difference to T's record video (≈ 0)
* record videos vs probing's labels: the record stage should reproduce probing's videos
  (same seed and pipeline); the deviation is printed

| result | reading |
|---|---|
| `speed` T_video ≫ `rand` ≈ 0 | the model uses U for this object's speed |
| `speed` ≈ `full` | U carries (most of) what decides the speed at this site |
| `speed` ≪ `full` | the speed is decided at this site, but not (only) along U |
| T_probe ≈ 1, T_video ≈ 0 | the representation changed, the generated motion did not |
| `others_T` > 0 for `speed` only | the change reaches objects that were not patched |

## Which pairs (`plan` stage)

The pairs differ little in speed: in no pair does a participant's mean label differ between
the two generations by more than 1 label SD (0.486); the largest difference is ≈ 0.34. The plan stage therefore
picks, from probing's labels, the shared participants with $|d| = |m_S - m_T| \ge 0.10$, the
pairs with the largest $|d|$ (at most 2 per scene; mirrored mass pairs, which are the same two
videos, once), one object per direction. With the defaults (4 pairs, 8 rows):

| pair | object | $m_{factual}$ → $m_{cf}$ |
|---|---|---|
| `move/ball_drop_stack_collapse/edit_004_obj01` | Block_2_0 | 0.714 → 0.370 |
| `move/straight_domino_line/edit_012_obj03` | Domino_Purple | 0.234 → 0.005 |
| `mass/ball_drop_stack_collapse/edit_010_obj1` | Block_0_0 | 0.326 → 0.479 |
| `mass/l_turn_domino_obstacle_course/edit_007_obj1` | Domino_3 | 0.493 → 0.391 |

`plan_all.csv` lists every candidate; `plan.csv` can be edited by hand
(`--max-pairs`, `--max-objects`, `--min-diff`, `--pairs`, `--edit-types` change the selection).

## Files

| File | What it does |
|---|---|
| `patch_run.py` | Stages `plan` (CPU), `record`, `patch`. One model load per call. |
| `patcher.py` | Mechanism, no Goal Force import: `ActivationRecorder` (cache), `CachedPatcher` (write), `ProbeReader` (probe readout as `check_patch.readout`), step / pass counting. |
| `regions.py` | Object token boxes on the 21 × 30 × 52 grid; `shared_objects` (same box in both generations). `python regions.py --gen-id ...` prints a map. |
| `measure_patch.py` | Metrics above → `record_summary.csv`, `patch_objects.csv`, `patch_summary.csv`, tables. |
| `plot_patch.py` | `figures/pair_patch_transfer.png` (transfer by mode, video and probe), `figures/pair_patch_probe_vs_video.png`. |
| `selftest.py` | CPU test with a stand-in two-expert model and the real `FlowMatchScheduler`: 21 checks (recording is inert; self patch exact; subspace / random / full writes; cond-only; probe readout; regions; plan). |
| `analyze_pair_results.py` | Tables and cleaned figures for `results_pair_seed5/` (record check, excluded pairs, steering in label SDs). |
| `measure_selftest.py` | CPU test of the metrics and plots on synthetic videos: 8 checks. |
| `archive_gt_end/` | The earlier GT / last-domino design. |

Reused from `../probing/` (not modified): `results_rr/subspaces_speed_L36/speed.{npz,json}`
(U, probe, 10 random directions), `results_rr/labels/object_frames.csv` (labels for the plan),
`check_patch.py`, `common.py`, `extract_activations.py` (pipeline loading), `make_labels.py`.

## Running it (AutoDL, goalforce env; from the folder that holds `experiments/` and `goal-force/`)

```bash
export OUT=/root/autodl-tmp/pairpatch

python experiments/patching/selftest.py              # CPU, 21 checks -> ALL OK
python experiments/patching/measure_selftest.py      # CPU, 8 checks  -> ALL OK

python experiments/patching/patch_run.py plan   --out-dir $OUT      # CPU: writes plan.csv
python experiments/patching/patch_run.py record --out-dir $OUT      # 8 generations + caches
python experiments/patching/patch_run.py patch  --out-dir $OUT --self-check
python experiments/patching/measure_patch.py --out-dir $OUT
python experiments/patching/plot_patch.py    --out-dir $OUT
```

Two GPUs (each process keeps its own model copy in CPU RAM; check `free -g`):

```bash
for k in 0 1; do CUDA_VISIBLE_DEVICES=$k python experiments/patching/patch_run.py record --out-dir $OUT --shard $k/2 & done; wait
for k in 0 1; do CUDA_VISIBLE_DEVICES=$k python experiments/patching/patch_run.py patch --out-dir $OUT --self-check --shard $k/2 & done; wait
```

`--dry-run` on `record` / `patch` lists generations, runs, token counts and cache sizes
without a GPU. Finished items are skipped on a rerun (`--overwrite` to redo).
`--vram-limit` (GB of each expert kept on the GPU, default 16) is the speed knob: 36–40 on a
48 GB card.

**Cost**, in plain generations: record 8; patch 8 rows × 4 modes + 2 self-checks = 34
(no capture pass: each patched run is one generation). Caches ≈ 0.1 GB per generation.

### What to look at, in order

| check | expected | if not |
|---|---|---|
| record vs probing's labels | max \|m − m_probing\| ≲ 0.02 | the record runs are not probing's generations (seed, pipeline, weights) |
| self-check | max \|Δm\| ≈ 0, pixel MAD ≈ 0 | the hook changes the run or generation is not deterministic |
| `T_probe` | ≈ 1 for speed / full, ≈ 0 for rand | patch not applied where the probe reads |
| `T_video`, speed vs rand | speed ≫ rand ≈ 0 | effect not specific to U |
| `T_video`, speed vs full | close | U carries the speed |
| `others_T` | > 0 for speed, ≈ 0 for rand | the change stays on the patched object |

### Outputs (`--out-dir`)

`plan_all.csv`, `plan.csv`; `videos/` (`<gen>__seed5__record.mp4`, one per patched run);
`logs/` (`record__<gen>__seed5.json` with the probe readout; one JSON per patched run with
mode, objects, token count, per-step relative change and the probe readout); `cache/`
(`acts__<gen>__seed5.pt`); `record_summary.csv`, `patch_objects.csv`, `patch_summary.csv`;
`figures/`.

## Contact-region patching: swap the cause (`contact_run.py`)

Pair patching wrote Purple's own tokens; Purple followed them and the scene was rewritten
around it. This swaps the cause instead and leaves Purple's tokens alone: the token
rectangle from Wood2's box (factual) up to Purple's box, same site (hi.L36, steps 10-20,
cond pass), whole tokens, seed 5, straight_domino_line factual / move edit_012 cf.

| region | tokens | latent frames |
|---|---|---|
| contact | Wood2 + the gap to Purple (rows 13-24, cols 26-33) | 7-10 (Wood2 onset .. Purple onset + 1) |
| cause | same rectangle | 1-20 |
| control | same size, no object (cols 45-52) | 1-20 |

Both directions: factual -> cf (insert the collision: does Purple fall?) and cf -> factual
(remove it: does Purple still fall?), plus a self-check. 2 record + 7 patch generations.

```bash
OUT=/root/autodl-tmp/contact_seed5
python experiments/patching/contact_run.py plan   --out-dir $OUT --self-check
CUDA_VISIBLE_DEVICES=0 python experiments/patching/contact_run.py record --out-dir $OUT --shard 0/2 &
CUDA_VISIBLE_DEVICES=1 python experiments/patching/contact_run.py record --out-dir $OUT --shard 1/2 &
wait
CUDA_VISIBLE_DEVICES=0 python experiments/patching/contact_run.py patch --out-dir $OUT --self-check --shard 0/2 &
CUDA_VISIBLE_DEVICES=1 python experiments/patching/contact_run.py patch --out-dir $OUT --self-check --shard 1/2 &
wait
python experiments/patching/measure_contact.py --out-dir $OUT
```

`measure_contact.py` prints, for Wood1, Wood2, Purple and Purple.001, the box-flow speed
(T_video), the onset frame, the probe readout at hi.L36@s15 (T_probe over frames 1-20,
T_probe_win over latent 8-11 around Purple's onset), and writes `strips/<run>.png` (video
frames 20-52). Purple's tokens are never patched, so its readout shows whether the
inserted or removed collision reaches Purple's speed representation inside the model;
set it next to whether Purple falls in the video. Box flow
counts a neighbour falling into the box, so read every Purple number against its strip.
Self-test (CPU): `python experiments/patching/contact_selftest.py`. Figures:
`python experiments/patching/plot_contact.py --out-dir $OUT`.

Result (seed 5, `results_contact_seed5/ANALYSIS.md`): swapping the cause leaves Purple's
outcome unchanged in both directions. Inserted, the collision does not knock Purple over
(the falling domino cracks or lands at its foot; Purple's probe readout rises to about 30%
of the factual's); removed, Purple still falls on time with nothing touching it.

## Limits

* Interchange patching from a cached clean source: tests whether the site is **sufficient**
  to move the object's speed toward the source, not whether the model needs it.
* The label is the mean flow in the object's **first-frame box** (as probing). An object
  that leaves its box early can read slower than one that moves slowly inside it; the
  record runs give $m_S$ and $m_T$ on the same footing.
* Small contrasts: $|m_S - m_T|$ is 0.10–0.34 (0.2–0.7 label SD), so `T_video` is noisy;
  read the speed / rand / full comparison, not single values.
* One seed (probing's). Repeat on another seed only after recording that seed's generations.
