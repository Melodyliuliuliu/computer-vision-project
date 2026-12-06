#!/bin/bash
# DESIGN §17 queue: Qwen3.5-4B (52 items), then Qwen3.5-0.8B (78 items). Same decoding as §13-§16.
cd "$(dirname "$0")/../.." || exit 1
Q=vlm_qa/results/1205/queue_detect_rel.log
run() {   # $1 model dir, $2 result name, $3 items file
  echo "[$(date +%H:%M:%S)] start $2 ($3)" >> "$Q"
  python -I vlm_qa/code/run_vlm.py --model-dir "vlm_qa/models/$1" --name "$2" --items "vlm_qa/items/$3" \
    --out vlm_qa/results/1205 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_rel \
    >> "vlm_qa/results/1205/$2/run_s1_detect_rel.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] $2 exit code $rc" >> "$Q"
}
run Qwen3.5-4B qwen3.5-4b detect_rel_items_4b.jsonl
run Qwen3.5-0.8B qwen3.5-0.8b detect_rel_items_08b.jsonl
echo "[$(date +%H:%M:%S)] queue done" >> "$Q"
