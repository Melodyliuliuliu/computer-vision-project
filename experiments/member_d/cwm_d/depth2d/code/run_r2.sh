#!/bin/bash
# Round 2 of depth2d (DESIGN.md §15): render the round-2 layouts, then run CWM on them (one after the other: on the
# fanless M4 a Cycles render and CWM together double the render time). Body inside main() so the file is edit-safe.
# Usage (from cwm_d): caffeinate -is bash depth2d/code/run_r2.sh > depth2d/results/1203/r2/run_r2.log 2>&1
main() {
  local root; root="$(cd "$(dirname "$0")/../.." && pwd)"
  local r2="$root/depth2d/results/1203/r2"
  mkdir -p "$r2/renders" "$r2/cwm"
  echo "[$(date +%H:%M:%S)] render start (pid $$)"
  "$root/.venv_bpy/bin/python" -I "$root/depth2d/code/render_layouts.py" \
      --blend "$root/depth2d/data/causalcascade_blend/straight_domino_line.blend" \
      --layouts "$r2/layouts/layouts.json" --out "$r2/renders" > "$r2/renders/render.log" 2>&1
  echo "[$(date +%H:%M:%S)] render exit $?; $(ls "$r2/renders/meta" | wc -l | tr -d ' ') layouts rendered"
  "$root/.venv/bin/python" -I "$root/depth2d/code/cwm_depth2d.py" --renders "$r2/renders" --out "$r2/cwm" --bg-margin 3 \
      2>&1 | grep -v "Warning" > "$r2/cwm/cwm.log"
  echo "[$(date +%H:%M:%S)] cwm done; $(ls "$r2/cwm/scenes" | wc -l | tr -d ' ') layouts"
}
main "$@"
