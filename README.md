# computer-vision-project — `goalforce-rerender` branch

Standalone branch with only what is needed to run Goal Force on the **re-rendered**
CausalCascade first frames (scenes at rest, Cycles, 832×480). For the full project
(original inputs, CausalCascade data, evaluation scripts) see `main`.

## Contents

```
computer-vision-project/
├── goal-force/                                  # Goal Force code, unmodified copy
└── experiments/goalforce_causalcascade/
    ├── run_inference.sh                         # runs Goal Force on a run list (default: rerender/inputs_P1)
    ├── preview_inputs.py, prompt_ablation.json  # used by rerender/make_inputs.py
    └── rerender/
        ├── inputs_P1/                           # ← Goal Force inputs
        │   ├── *__rr.csv                        #   35 CSVs (21 factual/counterfactual pairs), force 30, P1 caption
        │   ├── images/                          #   the 35 first frames the CSVs point to (832×480)
        │   ├── all_csvs.txt                     #   all 35, paths relative to goal-force/
        │   ├── batch1_csvs.txt                  #   15 non-mass generations (straight factual first, as pilot)
        │   ├── batch2_csvs.txt                  #   20 mass-pair generations
        │   ├── manifest.csv                     #   pair -> CSVs -> force, mass, reference video names
        │   └── previews/                        #   force / mass overlays
        ├── frames/, objects_2d.json, ...        # rendered frames and scene metadata
        ├── rebuild_scenes.py, make_inputs.py    # how the frames / CSVs were made
        └── README.md                            # details of the re-rendering
```

## Run (GPU)

Put the Goal Force checkpoint and Wan models under `goal-force/` as in its README
(default checkpoint path: `goal-force/checkpoints/goal_force/step-3000.safetensors`).

```bash
cd goal-force
pip install -e .   # plus requirements.txt, see goal-force/README.md

bash ../experiments/goalforce_causalcascade/run_inference.sh            # all 35

# subsets
LIST=../experiments/goalforce_causalcascade/rerender/inputs_P1/batch1_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
LIST=../experiments/goalforce_causalcascade/rerender/inputs_P1/batch2_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh

# options: MODEL_CKPT_PATH=..., SEED=5 (default)
# multi-GPU: one process per GPU
DEVICE_ID=0 WORLD_SIZE=2 CUDA_VISIBLE_DEVICES=0 bash ../experiments/goalforce_causalcascade/run_inference.sh &
DEVICE_ID=1 WORLD_SIZE=2 CUDA_VISIBLE_DEVICES=1 bash ../experiments/goalforce_causalcascade/run_inference.sh &
```

Outputs go to `goal-force/checkpoints/goal_force/step-3000-videos/`.

## Not on this branch

`CausalCascade/` is not included. It is only needed to **re-build** the frames
(`rerender/rebuild_scenes.py`, `make_inputs.py`, `make_compare.py` read its `.blend`
files and tables) and for evaluation against the reference videos. Get it from `main`
if you need those.
