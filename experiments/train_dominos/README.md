# Does Goal Force carry a domino chain to its end on its own training scenes?

In `straight_domino_line` and `l_turn_domino_obstacle_course` (re-rendered CausalCascade
scenes), Goal Force topples four dominoes and the fifth stays up, although in the physics
ground truth the whole chain falls. This folder asks whether that also happens on the
domino scenes **Goal Force was trained on**, in **direct-force mode** (push one domino,
no goal force), where the ground truth is the training video itself.

## Goal Force's domino training data (`dominos_3k.csv`)

3000 Blender videos, 105 frames at 24 fps, 832 × 480, one caption for all ("A domino
collides with another domino, causing a chain reaction."). Per row: the push
(`projectile_*`: angle, magnitude, pixel position on one domino), the goal force
(`target_*`: on a downstream domino, same angle and magnitude), the pixel position of
every domino (`domino_0..9`, unused slots −1; y measured from the bottom), masses all −1.

Chain length = dominoes that fall, pushed one included (pushed one to the end of the
line in the travel direction):

| falling dominoes | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training videos | 591 | 712 | 547 | 392 | 298 | 204 | 124 | 86 | 46 |

62 % of the training chains are 4 dominoes or shorter; 38 % are 5 or longer, 25 % 6 or
longer. Push magnitudes in training: 50–250 (median 147). The re-rendered scenes were run
at 30, below this range (Goal Force's README gives 30–400).

## Files

| File | What it does |
|---|---|
| `prepare.py` | Picks training rows stratified by chain length (`--lengths 4-10 --per-length 2` = 14 scenes), writes for each: frame 0 of the training video, a one-row Goal Force CSV in direct-force mode (the training push, goal force −1, masses −1), a manifest (domino positions, pushed domino, travel direction, falling dominoes) and `debug/<name>.png` with the measurement windows. |
| `generate.py` | Generates the videos with the same pipeline as probing / steering / patching (step-3000, 50 steps, 81 frames, force normalised over 30–400). `--shard k/n` for two GPUs. |
| `measure.py` | Per domino, in the last frames: closer to the GT end state than to standing → fallen. Chain length in the generation vs in the training video; where the chain stops; contact sheets (frame 0 / GT end / generated end). |
| `selftest.py` | CPU test of `prepare.py` + `measure.py` on synthetic videos, incl. a chain that stops with the last domino leaning on a standing one. |

## Running it (AutoDL, goalforce env, from `/root/autodl-tmp`)

```bash
# 0. test (CPU)
python experiments/train_dominos/selftest.py                      # ALL OK

# 1. download Goal Force's training data (1.9 GB) into goal-force/datasets/train/
export HF_ENDPOINT=https://hf-mirror.com                         # mirror, if huggingface.co is slow
cd goal-force && python scripts/download_files/download_datasets.py && cd ..

# 2. pick 14 scenes (2 per chain length 4..10) and look at experiments/train_dominos/inputs/debug/
python experiments/train_dominos/prepare.py --csv goal-force/datasets/train/dominos_3k.csv \
    --videos goal-force/datasets/train/dominos_3k --lengths 4-10 --per-length 2

# 3. generate (two GPUs)
CUDA_VISIBLE_DEVICES=0 nohup python -u experiments/train_dominos/generate.py --shard 0/2 --vram-limit 65 > td_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -u experiments/train_dominos/generate.py --shard 1/2 --vram-limit 65 > td_gpu1.log 2>&1 &
wait

# 4. measure
python experiments/train_dominos/measure.py
```

`download_datasets.py` puts the videos where the script's own folder layout says; if the
videos end up elsewhere, point `--videos` at the folder that holds the
`dominos_background_*.mp4` files.

Before trusting the numbers: in `inputs/debug/` each window should sit on one domino;
`measure.py` warns when the training video itself does not show the expected chain
(windows or `--gt-thr` off). Adjust `--half-w` / `--half-h` in `prepare.py` if needed.

## Reading the result

| generated chains | meaning |
|---|---|
| reach the end at every length | the four-domino stop is specific to the re-rendered scenes (appearance, layout, force 30 below the training range) |
| stop around 4–5 regardless of length | a chain-length limit learned by Goal Force, even on its own training scenes |
| shorter as the chain gets longer, but not at a fixed count | propagation decays with each transfer |
