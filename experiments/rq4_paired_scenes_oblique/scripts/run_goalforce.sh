#!/usr/bin/env bash
# Run Goal Force (goal-force mode) on the RE-RENDERED (oblique) RQ4 paired scenes.
# Copy of experiments/rq4_paired_scenes/scripts/run_goalforce.sh with the list pointing here.
#
# Run from the goal-force/ directory:
#   cd goal-force
#   bash ../experiments/rq4_paired_scenes_oblique/scripts/run_goalforce.sh            # pilot: scene_01 x 4 variants, seed 11
#   LIST=../experiments/rq4_paired_scenes_oblique/gf_inputs/pilot_scene_09_csvs.txt \
#     bash ../experiments/rq4_paired_scenes_oblique/scripts/run_goalforce.sh           # puck scene instead
#
# Seed 11 and the default caption match Part C's T0 runs on the top-down frames, so the
# pilot can be compared one-to-one with those videos.
# Outputs: goal-force/checkpoints/goal_force/step-3000-videos/  (one .mp4 per CSV, plus a
# -with-prompt.mp4 that draws the goal-force arrow: check it sits on the red ball)
set -euo pipefail

DEVICE_ID=${DEVICE_ID:-0}
WORLD_SIZE=${WORLD_SIZE:-1}
SEED=${SEED:-11}
MODEL_CKPT_PATH=${MODEL_CKPT_PATH:-"checkpoints/goal_force/step-3000.safetensors"}
LIST=${LIST:-"../experiments/rq4_paired_scenes_oblique/gf_inputs/pilot_csvs.txt"}

[ -d src/goal_force ] || { echo "Run this from the goal-force/ directory."; exit 1; }
[ -f "$LIST" ] || { echo "Missing $LIST"; exit 1; }
[ -f "$MODEL_CKPT_PATH" ] || { echo "Missing $MODEL_CKPT_PATH - run python scripts/download_files/download_checkpoints.py"; exit 1; }

mapfile -t EXAMPLE_PATHS < <(grep -v '^$' "$LIST")
for p in "${EXAMPLE_PATHS[@]}"; do
  img="$(dirname "$p")/images/$(basename "$p" .csv).png"
  [ -f "$img" ] || { echo "Missing image $img (symlink broken? clone with git, not a zip)"; exit 1; }
done
echo "Running ${#EXAMPLE_PATHS[@]} CSVs (seed ${SEED}, device ${DEVICE_ID}/${WORLD_SIZE})"

python scripts/inference/inference_goal_force.py \
  --device_id "${DEVICE_ID}" \
  --world_size "${WORLD_SIZE}" \
  --seed "${SEED}" \
  --control_signal_type goal_force \
  --model_ckpt_path "${MODEL_CKPT_PATH}" \
  --example_paths "${EXAMPLE_PATHS[@]}"
