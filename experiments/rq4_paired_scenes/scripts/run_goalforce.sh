#!/usr/bin/env bash
# Run Goal Force (goal-force mode) on the RQ4 paired scenes.
# Build inputs first:  python experiments/rq4_paired_scenes/scripts/make_goalforce_inputs.py
# Then run from the goal-force/ directory:
#   cd goal-force
#   bash ../experiments/rq4_paired_scenes/scripts/run_goalforce.sh                 # pilot: scene_01 x 4 variants, seed 11
#   LIST=../experiments/rq4_paired_scenes/gf_inputs/all_csvs.txt SEED=23 bash ../experiments/rq4_paired_scenes/scripts/run_goalforce.sh
# The handoff protocol uses seeds 11 23 37 51; keep the same seed for all four variants of a family.
# Outputs: goal-force/checkpoints/goal_force/step-3000-videos/step-3000_<base_id>__<variant>__...__seed_<SEED>.mp4
set -euo pipefail

DEVICE_ID=${DEVICE_ID:-0}
WORLD_SIZE=${WORLD_SIZE:-1}
SEED=${SEED:-11}
MODEL_CKPT_PATH=${MODEL_CKPT_PATH:-"checkpoints/goal_force/step-3000.safetensors"}
LIST=${LIST:-"../experiments/rq4_paired_scenes/gf_inputs/pilot_csvs.txt"}

[ -d src/goal_force ] || { echo "Run this from the goal-force/ directory."; exit 1; }
[ -f "$LIST" ] || { echo "Missing $LIST - run make_goalforce_inputs.py first."; exit 1; }

mapfile -t EXAMPLE_PATHS < <(grep -v '^$' "$LIST")
echo "Running ${#EXAMPLE_PATHS[@]} CSVs (seed ${SEED}, device ${DEVICE_ID}/${WORLD_SIZE})"

python scripts/inference/inference_goal_force.py \
  --device_id "${DEVICE_ID}" \
  --world_size "${WORLD_SIZE}" \
  --seed "${SEED}" \
  --control_signal_type goal_force \
  --model_ckpt_path "${MODEL_CKPT_PATH}" \
  --example_paths "${EXAMPLE_PATHS[@]}"
