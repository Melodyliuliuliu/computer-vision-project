#!/usr/bin/env bash
# Part C rerun on the re-rendered CausalCascade inputs (goalforce_causalcascade/rerender/inputs_P1:
# at-rest first frames, P1 caption, force 30). Everything goes to new folders, so the first run
# (results/) is untouched.
#
# Run inside the goalforce env (conda activate goalforce), with the GPU free.
#   bash experiments/probing/run_rerender.sh stage1   # 4 factual generations (~1.5 h GPU) + transfer check
#   bash experiments/probing/run_rerender.sh stage2   # remaining 31 generations (~12 h GPU)
#   bash experiments/probing/run_rerender.sh analyse  # labels, sweep, figures, selection (CPU, ~2 h)
#
# The selection gate is NOT changed from the first run, so stage "analyse" is a replication.
# Known issue (2026-12-06): select_subspace.py dies in the grid_velocity pair check. If it does,
# rerun it with --vars speed velocity moved will_move, then rebuild selected.csv from the
# per-variable JSONs (README, "Rerun results"). The activations live on host dhaka.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
R=/var/tmp/$USER/goalforce
RR=$R/rr
IN=$ROOT/experiments/goalforce_causalcascade/rerender/inputs_P1
OUT=$ROOT/experiments/probing/results_rr
L=$OUT/labels
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
FACTUAL="straight_domino_line__factual__rr l_turn_domino_obstacle_course__factual__rr \
ball_drop_stack_collapse__factual__rr simple_platform_collapse__factual__rr"

labels() { python experiments/probing/make_labels.py --inputs-dir $IN --video-dir $RR/videos --out-dir $L; }

case "${1:-}" in
  stage1)
    python experiments/probing/extract_activations.py --inputs-dir $IN --out-dir $RR/acts \
      --video-dir $RR/videos --only $FACTUAL
    labels
    python experiments/probing/transfer_check.py --old-acts $R/acts --old-labels experiments/probing/results/labels \
      --new-acts $RR/acts --new-labels $L --var speed --keys hi.L36@s10 hi.L36@s15 hi.L36@s20 \
      --out $OUT/transfer_speed_stage1.json
    ;;
  stage2)
    python experiments/probing/extract_activations.py --inputs-dir $IN --out-dir $RR/acts --video-dir $RR/videos
    ;;
  analyse)
    labels
    python experiments/probing/train_probes.py --acts-dir $RR/acts --labels-dir $L --out-dir $OUT --jobs 16
    python experiments/probing/plot_results.py --results $OUT
    python experiments/probing/select_subspace.py --acts-dir $RR/acts --labels-dir $L --sweep $OUT/sweep.csv \
      --out-dir $OUT/subspaces --baseline $OUT/baseline_meta.csv
    python experiments/probing/step_transfer.py --acts-dir $RR/acts --labels-dir $L --var speed --layer 36 \
      --expert hi --out-dir $OUT
    python experiments/probing/extra_checks.py --acts-dir $RR/acts --labels-dir $L --out $OUT/extra_checks.json
    python experiments/probing/transfer_check.py --old-acts $R/acts --old-labels experiments/probing/results/labels \
      --new-acts $RR/acts --new-labels $L --var speed --keys hi.L36@s10 hi.L36@s15 hi.L36@s20 \
      --out $OUT/transfer_speed.json
    ;;
  *) echo "usage: $0 stage1|stage2|analyse"; exit 1 ;;
esac
