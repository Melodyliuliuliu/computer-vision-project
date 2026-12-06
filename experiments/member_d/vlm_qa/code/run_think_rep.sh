#!/bin/bash
# DESIGN §18 (delivery checklist P1-1): §11 again with sampling seed 1205; everything else as §11.
# Launched detached: nohup caffeinate -is bash vlm_qa/code/run_think_rep.sh &  (do not edit while it runs)
cd "$(dirname "$0")/../.." || exit 1
Q=vlm_qa/results/1205/queue_think_rep.log
mkdir -p vlm_qa/results/1205/qwen3.5-4b
echo "[$(date +%H:%M:%S)] start qwen3.5-4b (think_items.jsonl, seed 1205, tag s1_think4096_s2)" >> "$Q"
python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b \
  --items vlm_qa/items/think_items.jsonl --out vlm_qa/results/1205 --thinking --think-budget 4096 --answer-budget 128 \
  --sampling qwen-think --force-answer --tag s1_think4096_s2 --seed 1205 \
  >> vlm_qa/results/1205/qwen3.5-4b/run_s1_think4096_s2.log 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] qwen3.5-4b exit code $rc" >> "$Q"
echo "[$(date +%H:%M:%S)] queue done" >> "$Q"
