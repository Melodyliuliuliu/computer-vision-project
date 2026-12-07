#!/bin/bash
# DESIGN §19 queue (D_DELIVERY_PLAN P1-3): Qwen3.5-4B, then Qwen3.5-0.8B; 52 items x 5 seeds each;
# the README's instruct-mode sampling (--sampling qwen-instruct). Everything else as §17.
cd "$(dirname "$0")/../.." || exit 1
Q=vlm_qa/results/1207/queue_detect_seeds.log
run() {   # $1 model dir, $2 result name, $3 seed
  echo "[$(date +%H:%M:%S)] start $2 seed $3" >> "$Q"
  python -I vlm_qa/code/run_vlm.py --model-dir "vlm_qa/models/$1" --name "$2" \
    --items vlm_qa/items/detect_seeds_items.jsonl --out vlm_qa/results/1207 --max-new-tokens 400 \
    --prefill '```json\n[' --parse-prefill --sampling qwen-instruct --seed "$3" --tag "s1_detect_seed$3" \
    >> "vlm_qa/results/1207/$2/run_s1_detect_seed$3.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] $2 seed $3 exit code $rc" >> "$Q"
}
for s in 1207 1208 1209 1210 1211; do run Qwen3.5-4B qwen3.5-4b "$s"; done
for s in 1207 1208 1209 1210 1211; do run Qwen3.5-0.8B qwen3.5-0.8b "$s"; done
echo "[$(date +%H:%M:%S)] queue done" >> "$Q"
