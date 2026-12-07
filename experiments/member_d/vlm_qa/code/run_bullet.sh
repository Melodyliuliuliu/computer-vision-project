#!/bin/bash
# DESIGN §20 (P1-2): the four arms in parallel, CPU only (Blender's Bullet via cwm_d/.venv_bpy).
cd "$(dirname "$0")/../.." || exit 1
B=vlm_qa/results/1207/bullet
Q=$B/queue_bullet.log
for arm in A8 F0 A4 A12; do
  ( echo "[$(date +%H:%M:%S)] start $arm" >> "$Q"
    cwm_d/.venv_bpy/bin/python -I vlm_qa/code/bullet_push.py --jobs "$B/jobs_$arm.jsonl" --out "$B/out_$arm.jsonl" \
      > "$B/run_$arm.log" 2>&1
    rc=$?
    echo "[$(date +%H:%M:%S)] $arm exit code $rc" >> "$Q" ) &
done
wait
echo "[$(date +%H:%M:%S)] queue done" >> "$Q"
