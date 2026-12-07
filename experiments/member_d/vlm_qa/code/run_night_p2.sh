#!/bin/bash
# DESIGN §22 (D_DELIVERY_PLAN P2-4) and §23 (P2-2), scheduled for the night of 12-07. Waits until the §21 queue has
# written its final line (one MPS job at a time), then:
#   1. P2-4 on Qwen3.5-4B (156 items) and Qwen3.5-0.8B (52 items); decoding as §13-§16: greedy, prefill, <= 400 tokens;
#   2. P2-2: §12's 13 blocked items, §12's own thinking continued from 4096 to 8192 tokens (continue_think.py).
# Each step runs even if an earlier one failed (they do not depend on each other); exit codes go to the queue log.
cd "$(dirname "$0")/../.." || exit 1
Q=vlm_qa/results/1207/queue_night_p2.log
log() { echo "[$(date +%H:%M:%S)] $*" >> "$Q"; }
log "waiting for the §21 queue (final line of queue_detect_gemma.log)"
until grep -qE '^\[[0-9:]+\] queue done' vlm_qa/results/1207/queue_detect_gemma.log; do sleep 60; done
log "§21 finished; start P2-4 on qwen3.5-4b (156 items)"
mkdir -p vlm_qa/results/1207/qwen3.5-4b vlm_qa/results/1207/qwen3.5-0.8b
python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b \
  --items vlm_qa/items/detect_wording_items_4b.jsonl --out vlm_qa/results/1207 --max-new-tokens 400 \
  --prefill '```json\n[' --parse-prefill --tag s1_detect_wording \
  >> vlm_qa/results/1207/qwen3.5-4b/run_s1_detect_wording.log 2>&1
rc=$?
log "P2-4 qwen3.5-4b exit code $rc"
log "start P2-4 on qwen3.5-0.8b (52 items)"
python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-0.8B --name qwen3.5-0.8b \
  --items vlm_qa/items/detect_wording_items_08b.jsonl --out vlm_qa/results/1207 --max-new-tokens 400 \
  --prefill '```json\n[' --parse-prefill --tag s1_detect_wording \
  >> vlm_qa/results/1207/qwen3.5-0.8b/run_s1_detect_wording.log 2>&1
rc=$?
log "P2-4 qwen3.5-0.8b exit code $rc"
log "start P2-2 (13 blocked items, 4096 -> 8192 thinking tokens)"
python -I vlm_qa/code/continue_think.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b \
  --prev vlm_qa/results/1204/qwen3.5-4b/raw_s1_angle_think4096.jsonl --items vlm_qa/items/angle_items.jsonl \
  --limit 13 --budget 8192 --out vlm_qa/results/1207 --tag s1_angle_think8192 \
  >> vlm_qa/results/1207/qwen3.5-4b/run_s1_angle_think8192.log 2>&1
rc=$?
log "P2-2 exit code $rc"
log "queue done"
