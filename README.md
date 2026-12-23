# Simulator or Storyteller? Outcome-First Generation in a Force-Conditioned Video Model

Code, inputs, and results for our CSCI-GA 2271 Computer Vision project (Fall 2026).

Force-conditioned video models let a user say which object to push. Do they then *propagate* the push
through contacts, as a simulator would? We study [Goal Force](https://goal-force.github.io/), a force
ControlNet on Wan2.2-I2V-A14B, at three levels (behaviour, representation, mechanism) and compare it with a
counterfactual world model (CWM) and with small vision-language planners.

![CausalCascade first frames, original and re-rendered at rest](experiments/goalforce_causalcascade/rerender/compare/overview_factual.jpg)

*The four CausalCascade scenes: original first frames (left, P0) and our re-renders at rest (right, P1).*

## Branches

`main` holds the shared code and data. Each experiment lives on its own branch. The branches have **not** been
merged into `main`, so check out the branch listed here to find the code for a section.

| Branch | Report | What it adds | Main folder |
|---|---|---|---|
| `main` | §3.2, §4.1 | Goal Force code, CausalCascade subset, P0 and P1 inputs, inference and evaluation scripts | `experiments/goalforce_causalcascade/` |
| `goalforce-rerender` | §3.2 | Re-rendered scenes as `.blend` files and ground-truth physics rollouts | `experiments/goalforce_causalcascade/rerender/` |
| `part-a-paired-scenes` | §3.2 | 52 blocked-path inputs (13 families × 4 variants) and the path oracle | `experiments/rq4_paired_scenes/` |
| `part-c-text-conditions` | §4.2 | Seven caption conditions, 277 videos, first-mover evaluation, by-eye review | `experiments/text_conditions/` |
| `part-c-probing` | §5 (labels also used in §4.1) | Activation extraction, motion labels, linear probes and controls on P0 and P1 | `experiments/probing/` |
| `part-b-steering-activation-patching` | §4.1, §6 | Behaviour counts for P0, P1 and the simulator; activation patching, steering, cause swaps | `experiments/goalforce_causalcascade/rerender/cc_behaviour/`, `experiments/patching/`, `experiments/probing/` |
| `part-d-cwm` | §7.1 (crop version of the behaviour table also used in §4.1) | CWM on the CausalCascade inputs, 2D adjacency vs. 3D contact | `experiments/member_d/cwm_d/` |
| `part-d-vlm` | §7.2 | Vision-language planners, aiming windows, Bullet re-scoring | `experiments/member_d/vlm_qa/` |

### How the branches relate

**Git history: which branch was started from which.** A child branch contains everything its parent had, except where
noted.

```
main
├── part-a-paired-scenes                        52 blocked-path inputs (started before P1 was added to main)
├── goalforce-rerender                          P1 scenes and physics rollouts (CausalCascade/ removed)
│   └── part-b-steering-activation-patching     patching, steering, cause swaps (CausalCascade/ removed)
├── part-c-probing                              activations, labels, probes
│   └── part-c-text-conditions                  caption conditions; reuses the probing code to load the model
├── part-d-cwm                                  counterfactual world model
└── part-d-vlm                                  vision-language planners
```

**Data passed between branches.** Some experiments use files made on a branch they do not descend from:

| From | To | What is used | Already on the receiving branch? |
|---|---|---|---|
| `part-c-probing` | `part-b-steering-activation-patching` | Speed direction (block 36, step 15), P1 motion labels, probing code | yes, as copies |
| `part-c-probing` | `part-b-steering-activation-patching` | P0 motion labels, for the behaviour table | no, copy it in ([§4.1](#41-do-edits-change-outcomes)) |
| `part-a-paired-scenes` | `part-c-text-conditions` | 52 first frames, Goal Force CSVs, path oracle | no, copy it in ([§4.2](#42-does-the-caption-pick-the-cause)) |
| `part-a-paired-scenes` | `part-d-vlm` | The same 52 scenes and oracle | no, copy it in ([§7.2](#72-can-a-planner-see-the-blocked-path)) |
| `part-c-probing` | `part-d-cwm` | P0 motion labels of the 35 Goal Force videos | no, copy it in ([§4.1](#41-do-edits-change-outcomes)) |

So there are two lines of work. The **CausalCascade line** (direct force) runs `main` → `part-c-probing` →
`part-b-steering-activation-patching`, with `part-d-cwm` as the comparison model. The **blocked-path line** (goal force)
runs `part-a-paired-scenes` → `part-c-text-conditions`, with `part-d-vlm` as the comparison.

<details>
<summary>Commits used for the report</summary>

The commits listed in the report's Table 22. Some branches have newer commits.

| Branch | Commit in the report | Used for |
|---|---|---|
| `main` | `d6a4156` | Goal Force on the CausalCascade subset, P0/P1 inputs |
| `goalforce-rerender` | `c280923` | re-rendered first frames, Bullet checks |
| `part-a-paired-scenes` | `c5dc294` | blocked-path inputs, oracle |
| `part-b-steering-activation-patching` | `f12f6fc` | behaviour table (`cc_behaviour/`) |
| `part-b-steering-activation-patching` | `c4059c7` | patching, steering, cause swaps |
| `part-c-probing` | `62d982d` | probes, controls, P0 and P1 labels |
| `part-c-text-conditions` | `2a6835e` (branch has newer commits) | caption conditions, evaluation |
| `part-d-cwm` | `348e06e` | CWM, crop version of the behaviour table |
| `part-d-vlm` | `899fa21` | planners |

Two branches were renamed after an earlier draft: `part-a-paired-scenes` was `rq4-paired-scenes`, and
`part-b-steering-activation-patching` was `steering-activation-patching`. The Agent Log (Appendix A) still uses the
old names.

</details>

## Repository structure (`main`)

```
computer-vision-project/
├── goal-force/                       # Goal Force code, unmodified copy (identical on every branch)
├── CausalCascade/                    # benchmark subset, unmodified (videos and .blend files in Git LFS)
│   ├── annotations/                  #   scene metadata, event graphs, interventions
│   ├── assets/                       #   first frames and reference videos
│   ├── prompts/, tables/             #   prompts, pair tables
│   └── source_scenes/blender/        #   .blend scenes
└── experiments/goalforce_causalcascade/
    ├── inputs/                       # P0: 35 generations = 21 factual/counterfactual pairs, force 30
    ├── rerender/                     # P1: first frames re-rendered at rest
    │   ├── inputs_P1/                #   the report's P1 inputs (35 CSVs, images, run lists)
    │   └── rebuild_scenes.py, make_inputs.py
    ├── inputs_f100/, inputs_f200/    # P0 at force 100 and 200 (not in the report)
    ├── inputs_P1/, inputs_P2/        # caption ablation on the ORIGINAL frames (not in the report)
    ├── run_inference.sh              # run Goal Force on a list of CSVs
    ├── eval_cf.py                    # CausalCascade Effect / Preserve IoU
    └── object_timing.py              # per-object motion, onset and order
```

> **P1 means `rerender/inputs_P1/`.** The folder `inputs_P1/` one level up is an earlier caption ablation on the
> original frames.

The subset has four scenes: `l_turn_domino_obstacle_course`, `straight_domino_line`,
`ball_drop_stack_collapse` and `simple_platform_collapse`.

## Hardware

| Experiment | GPU |
|---|---|
| Goal Force generation with activation recording, P0 and P1 (§4.1, §5) | RTX 5090 |
| Caption conditions (§4.2) | RTX 5090, L40S |
| Patching, steering, cause swaps (§6) | 2 × A100 80 GB |
| CWM and planners (§7) | Apple M4 |
| Blender rendering, Bullet physics, probe training, all analysis | CPU |

One Goal Force video (81 frames, 832×480, 50 steps) takes about 25 minutes on an RTX 5090 or an L40S. The
probing, caption, patching and steering scripts keep 16 GB of each expert on the GPU by default
(`--vram-limit 16`), which fits a 32 GB card. Raise it on larger cards for speed.

## Setup

**1. Clone, and check out the branches you need side by side.**

```bash
git lfs install
git clone https://github.com/Melodyliuliuliu/computer-vision-project.git
cd computer-vision-project

git worktree add ../cv-rerender  goalforce-rerender
git worktree add ../cv-scenes    part-a-paired-scenes
git worktree add ../cv-captions  part-c-text-conditions
git worktree add ../cv-probing   part-c-probing
git worktree add ../cv-patching  part-b-steering-activation-patching
git worktree add ../cv-cwm       part-d-cwm
git worktree add ../cv-planners  part-d-vlm
```

The commands below use these folder names. **Each block starts from the folder that contains
`computer-vision-project/` and the `cv-*` folders.** Use `git clone`, not the zip download: some input folders
contain symbolic links.

**2. Goal Force environment** (§4 to §6).

```bash
conda create -n goalforce python=3.11 -y
conda activate goalforce
# RTX 50-series cards need the cu128 build. For older cards see goal-force/README.md (torch 2.5.0, cu121).
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e computer-vision-project/goal-force
pip install scikit-learn scipy opencv-python matplotlib pyarrow pillow tabulate huggingface_hub
```

**3. Weights** (about 133 GB: Goal Force step-3000, Wan2.2-I2V-A14B, and the text encoder and VAE from Wan2.1).

```bash
export WEIGHTS=/path/to/weights        # absolute path
python cv-probing/experiments/probing/download_weights.py --root $WEIGHTS     # also links cv-probing/goal-force
for d in computer-vision-project cv-scenes cv-captions cv-patching; do
  ln -s $WEIGHTS/models $WEIGHTS/checkpoints $d/goal-force/
done
```

## Reproducing the report

The committed result files are enough to check most numbers without a GPU. Steps marked **GPU** regenerate
the videos. The generated videos and activations are not in the repository, except for a few examples.

### §3.2 Inputs

All inputs are committed, so this step is optional.

```bash
# P1: rebuild the scenes at rest (Blender as a Python module; use a separate Python 3.11 environment)
pip install bpy==5.0.1 "numpy<2" "pandas<2.3" "pyarrow<20" pillow
cd computer-vision-project/experiments/goalforce_causalcascade/rerender
python rebuild_scenes.py --simulate      # Bullet checks: at rest without a push, chain reproduced with one
python rebuild_scenes.py                 # render the 15 first frames
python make_inputs.py                    # write the 35 Goal Force CSVs
```

```bash
# Ground-truth physics rollouts of the eight domino variants (same environment, plus imageio-ffmpeg)
cd cv-rerender/experiments/goalforce_causalcascade/rerender
python render_rollouts.py --no-render    # trajectories only; drop the flag to render videos
```

```bash
# Blocked-path scenes: convert to Goal Force inputs, then check them
cd cv-scenes
python experiments/rq4_paired_scenes/scripts/make_goalforce_inputs.py
python experiments/rq4_paired_scenes/scripts/validate_blender_inputs.py
```

### §4.1 Do edits change outcomes?

**GPU**, 35 videos per input set, seed 5:

```bash
cd computer-vision-project/goal-force
bash ../experiments/goalforce_causalcascade/run_inference.sh                              # P0
INPUTS=rerender/inputs_P1 bash ../experiments/goalforce_causalcascade/run_inference.sh    # P1
```

Videos go to `goal-force/checkpoints/goal_force/step-3000-videos/`. With several GPUs, start one process per GPU
with `DEVICE_ID=k WORLD_SIZE=n CUDA_VISIBLE_DEVICES=k`. If you also want §5, skip this step: its extraction run
saves the same videos.

The behaviour table (Table 1: P0, P1 and the simulator) comes from `cc_behaviour.py` on
`part-b-steering-activation-patching`. It reads the per-object labels from `part-c-probing` (the P1 labels are
already copied onto `part-b`; the P0 labels are read from `cv-probing`) and needs no GPU:

```bash
cd cv-patching/experiments/goalforce_causalcascade/rerender/cc_behaviour
python cc_behaviour.py --labels ../../../../../cv-probing/experiments/probing/results/labels/object_frames.csv \
  --inputs-dir ../../inputs --out /tmp/cc_behaviour_P0.csv
python cc_behaviour.py --labels ../../../probing/results_rr/labels/object_frames.csv \
  --inputs-dir ../inputs_P1 --out /tmp/cc_behaviour_P1.csv --sim sim_outcomes.csv
```

The committed results are in the same folder; its README defines every measure. The crop version of the table
(Appendix Table 13), Fig. 13 and Tables 14 and 15 count only objects inside CWM's crop and come from `part-d-cwm`:

```bash
cd cv-cwm/experiments/member_d/cwm_d
D=data/causalcascade_inputs_main
P0=../../goalforce_causalcascade/inputs
mkdir -p $D/csv $D/images
cp ../../../../cv-probing/experiments/probing/results/labels/object_frames.csv $D/object_frames_c.csv
cp $P0/*__*.csv $D/csv/
cp -L $P0/images/*.png $D/images/
python -I code/cross_model_nuisance.py --out /tmp/nuisance      # mass edits vs. re-encoding (Tables 13 and 14)
```

The other crop-version counts are in `results/1203/cross_model/`. To score your own videos with the benchmark's
metric and our timing analysis:

```bash
cd computer-vision-project
E=experiments/goalforce_causalcascade
python $E/eval_cf.py       --gen-dir /path/to/step-3000-videos --out-dir $E/results/cf
python $E/object_timing.py --gen-dir /path/to/step-3000-videos --out-dir $E/results/timing
```

### §4.2 Does the caption pick the cause?

```bash
cd cv-captions
# the jobs link to the blocked-path package, which is not committed on this branch
mkdir -p experiments/text_conditions/src
git archive origin/part-a-paired-scenes experiments/rq4_paired_scenes \
  | tar -x --strip-components=2 -C experiments/text_conditions/src

# GPU: 277 videos, seed 11. Finished videos are skipped; split over n GPUs with --shard i/n
python experiments/text_conditions/gen_videos.py --out-dir /path/to/caption_videos --shard 0/1

# CPU: first mover, Effect / Preserve, role confusion
python experiments/text_conditions/evaluate.py --videos /path/to/caption_videos --out /tmp/eval.csv
python experiments/text_conditions/summarize.py --eval /tmp/eval.csv --out-dir /tmp/captions
```

To rebuild Table 2 from our committed evaluation, pass
`--eval experiments/text_conditions/results/eval.csv` to `summarize.py`. The by-eye review of the blocked T3 and T4
videos is in `results/manual_review_blocked_T3_T4.csv`.

### §5 What is linearly readable?

```bash
cd cv-probing
R=/path/to/probing_data         # about 77 GB of activations per input set
L=$R/labels
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

# GPU: 35 generations with activations recorded, seed 5 (P0)
python experiments/probing/extract_activations.py --out-dir $R/acts --video-dir $R/videos

# CPU: labels, probe sweep, site selection
python experiments/probing/make_labels.py     --video-dir $R/videos --out-dir $L
python experiments/probing/train_probes.py    --acts-dir $R/acts --labels-dir $L --jobs 16
python experiments/probing/select_subspace.py --acts-dir $R/acts --labels-dir $L
python experiments/probing/plot_results.py

# CPU: end-to-end test on synthetic data, no weights needed
python experiments/probing/tests/synthetic_e2e.py --work /tmp/probe_test
```

For P1, run `bash experiments/probing/run_rerender.sh stage1`, then `stage2`, then `analyse`. That script expects the
P0 activations and labels in `/var/tmp/$USER/goalforce`; edit `R=` at the top if yours are elsewhere. Committed
results: `results/` (P0) and `results_rr/` (P1).

### §6 Does the model use it?

These runs use the committed speed direction (block 36, step 15) and P1 labels, so §5 does not need to be rerun.

```bash
cd cv-patching
# CPU self-tests
python experiments/patching/selftest.py
python experiments/patching/measure_selftest.py
python experiments/patching/contact_selftest.py

# §6.1 and §6.2: speed direction, random directions, whole token (GPU: 8 recordings + 34 patched runs)
OUT=/path/to/pair_patching
python experiments/patching/patch_run.py plan   --out-dir $OUT
python experiments/patching/patch_run.py record --out-dir $OUT
python experiments/patching/patch_run.py patch  --out-dir $OUT --self-check
python experiments/patching/measure_patch.py    --out-dir $OUT
python experiments/patching/plot_patch.py       --out-dir $OUT

# §6.1: steering (GPU: 28 runs, four of them alpha = 0 baselines)
S=/path/to/steering
python experiments/probing/steer_run.py --gen-ids factual --alphas 0,1,2,4 --directions readout,random0 \
  --video-dir $S/videos --log-dir $S/logs
python experiments/probing/measure_steer.py --log-dir $S/logs

# §6.3: swapping the cause (GPU: 2 recordings + 7 patched runs)
C=/path/to/cause_swap
python experiments/patching/contact_run.py plan   --out-dir $C --self-check
python experiments/patching/contact_run.py record --out-dir $C
python experiments/patching/contact_run.py patch  --out-dir $C --self-check
python experiments/patching/measure_contact.py    --out-dir $C
python experiments/patching/plot_contact.py       --out-dir $C
```

With two GPUs, run the `record` and `patch` stages once per GPU with `--shard 0/2` and `--shard 1/2`. The default plan
has four pairs. The report uses three: the ball-drop mass pair is excluded because its generations did not
reproduce on a second machine. Committed results: `experiments/patching/results_pair_seed5/`,
`experiments/patching/results_contact_seed5/` and `experiments/probing/results_steer_dose/`.

### §7.1 CWM: image adjacency or 3D contact?

Needs the official [cwm_dynamics](https://github.com/neuroailab/cwm_dynamics) code at commit `c3a4d6a` in
`third_party/cwm_dynamics/` and its `3frame_cwm_8x8.pth` checkpoint in
`weights/stanford_neuroai_models/cwm/`, both inside `cwm_d/`. Do not run its `setup.py`; `cwm_d/README.md` explains why and
lists the packages.

```bash
cd cv-cwm/experiments/member_d/cwm_d
# 35 CausalCascade inputs (first copy the inputs and labels as in §4.1). --device cpu also works
python -I code/cwm_all35.py          --out results/rerun/all35
python -I code/analyze_all35.py      results/rerun/all35
python -I code/cross_model.py        --cwm results/rerun/all35 --out results/rerun/cross_model
python -I code/cross_model_checks.py --out results/rerun/cross_model
```

```bash
# Depth test, round 2 (84 layouts, Fig. 6). run_r2.sh expects two environments in cwm_d/:
# .venv (CWM: torch, timm, einops) and .venv_bpy (Python 3.11, bpy==5.0.1, numpy<2)
cd cv-cwm/experiments/member_d/cwm_d
mkdir -p depth2d/data/causalcascade_blend
cp ../../../CausalCascade/source_scenes/blender/Domino_Series/straight_domino_line.blend depth2d/data/causalcascade_blend/
R2=depth2d/results/1203/r2
python -I depth2d/code/make_layouts_r2.py --camera-exact depth2d/results/1203/layouts_v2/camera_exact.json --out $R2/layouts
bash depth2d/code/run_r2.sh              # Cycles rendering on CPU, then CWM
python -I depth2d/code/analyze_r2.py --cwm $R2/cwm --renders $R2/renders
```

Round 1 (54 layouts, Table 20) is in `depth2d/DESIGN.md`, §13.

### §7.2 Can a planner see the blocked path?

Run from `experiments/member_d/`. The planners need the blocked-path package under the name
`A_scene_handoff_named/`.

```bash
cd cv-planners/experiments/member_d
mkdir -p A_scene_handoff_named
git -C ../.. archive origin/part-a-paired-scenes experiments/rq4_paired_scenes \
  | tar -x --strip-components=2 -C A_scene_handoff_named
pip install torch==2.7.1 torchvision==0.22.1 transformers==5.8.1 pillow numpy scipy pandas matplotlib huggingface_hub

# CPU: re-score our committed model outputs (Table 21)
python -I vlm_qa/code/think_rep.py                # reasoning, 8 directions, two seeds
python -I vlm_qa/code/analyze_angle.py --a-package A_scene_handoff_named --items vlm_qa/items \
  --results vlm_qa/results/1204/qwen3.5-4b --out /tmp/angle      # reasoning, numeric angle
python -I vlm_qa/code/detect_plan.py analyze      # boxes + code, objects listed in the prompt
python -I vlm_qa/code/detect_vocab.py analyze     # boxes + code, colour words
python -I vlm_qa/code/detect_rel.py analyze       # all four variants, path relations
python -I vlm_qa/code/detect_seeds.py analyze     # five sampling seeds
python -I vlm_qa/code/detect_gemma.py analyze     # Gemma-4-E2B
python -I vlm_qa/code/action_precision.py --a-package A_scene_handoff_named --items vlm_qa/items --out /tmp/precision
```

To run a model yourself, download the pinned weights (about 21 GB) and write to a **new** output folder: items that are
already in an output file are skipped. For example, the colour-word prompt:

```bash
cd cv-planners/experiments/member_d
python -I vlm_qa/code/download_models.py --out vlm_qa/models
python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b \
  --items vlm_qa/items/detect_vocab_items.jsonl --out vlm_qa/results/rerun \
  --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_vocab
```

The commands for every other planner, including the Bullet re-scoring, are in `vlm_qa/README.md`.

## Where the results are

| Report | Branch | File or folder |
|---|---|---|
| Table 1 | `part-b-steering-activation-patching` | `experiments/goalforce_causalcascade/rerender/cc_behaviour/` |
| Tables 13–15, Fig. 13, Table 19 | `part-d-cwm` | `experiments/member_d/cwm_d/results/1203/cross_model/`, `results/1206/cross_model_nuisance/` |
| Table 2, Tables 16 and 17 | `part-c-text-conditions` | `experiments/text_conditions/results/` |
| Table 3, Table 12, Fig. 4 | `part-c-probing` | `experiments/probing/results/` (P0), `results_rr/` (P1) |
| Table 4, Table 18, Fig. 5 | `part-b-steering-activation-patching` | `experiments/patching/results_pair_seed5/`, `results_contact_seed5/`, `experiments/probing/results_steer_dose/` |
| Fig. 6, Table 20 | `part-d-cwm` | `experiments/member_d/cwm_d/depth2d/results/1203/` |
| Table 21, Figs. 21 and 22 | `part-d-vlm` | `experiments/member_d/vlm_qa/results/` |
| Appendix A (Agent Log) | `part-a-…`, `part-b-…`, `part-d-…` | `experiments/rq4_paired_scenes/docs/agent_log.md`, `experiments/patching/AGENT_LOG.md`, `experiments/member_d/D_AGENT_LOG.md` |

## Notes

- **Coordinates.** Goal Force CSVs use 832×480 pixels with y measured from the *bottom* of the image.
- **Two force modes.** CausalCascade inputs use direct force on the trigger object (magnitude 30). Blocked-path inputs
  use a goal force on the red target (magnitude 350), so the model must choose what sets it in motion.
- **Mass edits.** Goal Force receives only the direction of a mass change, not its size.
- **Motion labels are box-based.** They count anything that enters an object's first-frame box, so check any outcome
  against the frames.
- **Reproducibility.** Generations are not always identical across machines, and each result is one seed per input.

## Acknowledgments and licenses

`goal-force/` is an unmodified copy of [Goal Force](https://github.com/brown-palm/goal-force), and `CausalCascade/` is an
unmodified subset of [CausalCascade](https://github.com/SJTU-DeepDeltaLab/CausalCascade). Each keeps its own license file.
We also use [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) and
[CWM](https://github.com/neuroailab/cwm_dynamics).

## Acknowledgments and licenses

`goal-force/` is an unmodified copy of [Goal Force](https://github.com/brown-palm/goal-force), and `CausalCascade/` is an
unmodified subset of [CausalCascade](https://github.com/SJTU-DeepDeltaLab/CausalCascade). Each keeps its own license file.
We also use [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) and
[CWM](https://github.com/neuroailab/cwm_dynamics).

