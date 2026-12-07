# Running Goal Force on these layouts

Same format as `inputs_P1/` from B's `rerender/make_inputs.py` (one 832×480 PNG plus one CSV per generation, force 30, coordy measured upwards from the bottom).

1. Copy `gf_inputs_P2/` and `gf_inputs_P1/` into `experiments/goalforce_causalcascade/depth2d/` of the team repository (the paths in the lists are written for that location, relative to `goal-force/`).
2. Run in the `goal-force/` directory (seed 5 by default):

```bash
cd goal-force
# Priority 1: P2 captions (describe the scene only), all 54 layouts, decisive conditions first
LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P2/priority1_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
# Priority 2: P1 captions (verbatim GF training captions): S0, B15, F15, FAR, 24 in total, to quantify the effect of the caption
LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P1/priority2_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
```

Why the main conditions do not use P1: P1 says “A domino collides with another domino, causing a chain reaction.”; in conditions where B physically cannot be hit, GF moving B might just be following the caption.

In `manifest.csv` every generation has its condition, its physical ground truth (whether B is hit, and at what time it is touched) and the 2D relation in the image; once the videos are out, read the motion of B's far region as in DESIGN.md §7.
