#!/bin/bash
# DESIGN §21 (P1-4): Gemma-4-E2B-it on the §16 detection items. Waits until the §19 queue has finished (§19: no other
# MPS job meanwhile), then: smoke (6 items) -> smoke-check (the convention rule) -> the 104 test items, only if a
# convention passed the rule. Decoding as §16: greedy, prefill, <= 400 new tokens.
cd "$(dirname "$0")/../.." || exit 1
Q=vlm_qa/results/1207/queue_detect_gemma.log
S=vlm_qa/results/smoke_1207_gemma
log() { echo "[$(date +%H:%M:%S)] $*" >> "$Q"; }
log "waiting for the §19 queue (queue_detect_seeds.log: queue done)"
until grep -q "queue done" vlm_qa/results/1207/queue_detect_seeds.log; do sleep 60; done
log "§19 queue done; start smoke"
mkdir -p "$S" vlm_qa/results/1207/gemma-4-e2b
python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/gemma-4-E2B-it --name gemma-4-e2b \
  --items vlm_qa/items/detect_gemma_smoke_items.jsonl --out "$S" --max-new-tokens 400 \
  --prefill '```json\n[' --parse-prefill --tag s1_detect_gemma_smoke >> "$S/run_smoke.log" 2>&1
rc=$?
log "smoke exit code $rc"
[ $rc -eq 0 ] || { log "queue done (smoke failed)"; exit 1; }
python -I vlm_qa/code/detect_gemma.py smoke-check >> "$S/smoke_check.log" 2>&1
rc=$?
log "smoke-check exit code $rc"
[ $rc -eq 0 ] || { log "queue done (no convention passed the rule: no main run)"; exit 1; }
log "convention $(cat "$S/gemma-4-e2b/convention.txt"); start the 104 test items"
python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/gemma-4-E2B-it --name gemma-4-e2b \
  --items vlm_qa/items/detect_gemma_items.jsonl --out vlm_qa/results/1207 --max-new-tokens 400 \
  --prefill '```json\n[' --parse-prefill --tag s1_detect_gemma >> vlm_qa/results/1207/gemma-4-e2b/run_s1_detect_gemma.log 2>&1
rc=$?
log "main run exit code $rc"
log "queue done"
