#!/usr/bin/env bash
# Pilot on the RE-RENDERED (oblique) RQ4 scenes: Goal Force in goal-force mode, no sbatch.
# Default: scene_01 x 4 variants (factual / blocked / irrelevant_blocker / visual_change), seed 11,
# base caption only (= Part C's T0), so it is directly comparable with Part C's top-down T0 videos.
#
# Run from the goal-force/ directory, in the background so it survives a closed terminal:
#   cd goal-force
#   nohup bash ../experiments/rq4_paired_scenes_oblique/scripts/run_pilot_autodl.sh > pilot_oblique.log 2>&1 &
#   tail -f pilot_oblique.log
#
# Other lists / seeds:
#   LIST=../experiments/rq4_paired_scenes_oblique/gf_inputs/all_csvs.txt SEED=23 bash ...
# About 25 min per video on a 5090 / L40S; 4 videos ~ 1.5-2 h.
# Outputs: goal-force/checkpoints/goal_force/step-3000-videos/step-3000_scene_01__<variant>__...seed_<SEED>.mp4
set -euo pipefail

DEVICE_ID=${DEVICE_ID:-0}
WORLD_SIZE=${WORLD_SIZE:-1}
SEED=${SEED:-11}
MODEL_CKPT_PATH=${MODEL_CKPT_PATH:-"checkpoints/goal_force/step-3000.safetensors"}
LIST=${LIST:-"../experiments/rq4_paired_scenes_oblique/gf_inputs/pilot_csvs.txt"}

[ -d src/goal_force ] || { echo "Run this from the goal-force/ directory."; exit 1; }
[ -f "$MODEL_CKPT_PATH" ] || { echo "Missing checkpoint $MODEL_CKPT_PATH"; exit 1; }
[ -f "$LIST" ] || { echo "Missing $LIST"; exit 1; }

mapfile -t EXAMPLE_PATHS < <(grep -v '^$' "$LIST")
for p in "${EXAMPLE_PATHS[@]}"; do
  [ -f "$p" ] || { echo "Missing CSV $p"; exit 1; }
  img="$(dirname "$p")/images/$(basename "${p%.csv}").png"
  [ -f "$img" ] || { echo "Missing image $img (Goal Force silently skips rows without an image)"; exit 1; }
done

echo "[$(date)] RE-RENDERED oblique scenes: ${#EXAMPLE_PATHS[@]} CSVs, seed ${SEED}, device ${DEVICE_ID}/${WORLD_SIZE}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/inference/inference_goal_force.py \
  --device_id "${DEVICE_ID}" \
  --world_size "${WORLD_SIZE}" \
  --seed "${SEED}" \
  --control_signal_type goal_force \
  --model_ckpt_path "${MODEL_CKPT_PATH}" \
  --example_paths "${EXAMPLE_PATHS[@]}"

echo "[$(date)] done. Videos in checkpoints/goal_force/step-3000-videos/"
