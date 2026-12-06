#!/bin/bash
# Run cwm_depth2d.py on renders as they appear, until every rendered layout has a CWM result.
# cwm_depth2d.py skips layouts that already have scenes/<id>.json, so each pass only does the new ones.
# Usage (from cwm_d): caffeinate -is bash depth2d/code/cwm_follow_renders.sh <renders dir> <cwm out dir> <render pid> [wait pid]
main() {
  local renders="$1" out="$2" render_pid="$3" wait_pid="$4"
  local root; root="$(cd "$(dirname "$0")/../.." && pwd)"
  if [ -n "$wait_pid" ]; then
    while kill -0 "$wait_pid" 2>/dev/null; do sleep 20; done
  fi
  while :; do
    local n_meta n_cwm
    n_meta=$(ls "$renders/meta" 2>/dev/null | wc -l | tr -d ' ')
    n_cwm=$(ls "$out/scenes" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$n_cwm" -lt "$n_meta" ]; then
      echo "[$(date +%H:%M:%S)] pass: $n_cwm/$n_meta done"
      "$root/.venv/bin/python" -I "$root/depth2d/code/cwm_depth2d.py" --renders "$renders" --out "$out" 2>&1 | grep -v "Warning"
    elif kill -0 "$render_pid" 2>/dev/null; then
      sleep 60
    else
      echo "[$(date +%H:%M:%S)] all $n_cwm rendered layouts have CWM results; render job finished"
      break
    fi
  done
}
main "$@"
