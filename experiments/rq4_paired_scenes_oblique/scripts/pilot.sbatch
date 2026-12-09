#!/bin/bash
# Slurm template for the oblique pilot (scene_01 x 4 variants, seed 11, about 25 min per video
# on a 5090 / L40S class GPU). Fill in the lines marked FILL before submitting:
#   cd goal-force && sbatch ../experiments/rq4_paired_scenes_oblique/scripts/pilot.sbatch
#SBATCH --job-name=gf-oblique-pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=gf-oblique-pilot-%j.log
##SBATCH --account=FILL          # your HPC account, if required
##SBATCH --partition=FILL        # a GPU partition with >= 40 GB, if required

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"                     # must be goal-force/
# FILL: activate the Goal Force environment, e.g.
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate "$PWD/conda-env"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash ../experiments/rq4_paired_scenes_oblique/scripts/run_goalforce.sh
