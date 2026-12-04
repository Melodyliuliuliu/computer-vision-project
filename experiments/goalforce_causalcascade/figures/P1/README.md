# Goal Force results, P1 caption (straight_domino_line)

Setting: direct-force mode, force 30 on the teal domino, seed 5, Goal Force step-3000.
Caption P1 = the Goal Force dominoes training caption,
"A domino collides with another domino, causing a chain reaction."

Each figure: top row = CausalCascade simulation (GT), bottom row = Goal Force, at the same
frame indices `t` (frame `t` of the generation corresponds to frame `t` of the 24 fps
reference). The GT cascade is complete by frame 66, inside Goal Force's 81-frame window
(see `../../gt_horizon_check.py`), so the GT rows are a fair target.

Domino order: teal → wood 1 → wood 2 → purple 1 → purple 2.

| Scene | Video type | Edit | GT outcome | Goal Force (P1) outcome | Error type |
|---|---|---|---|---|---|
| straight_domino_line | factual | none | all 5 dominoes fall, done by t≈60 | teal → wood 1 → wood 2 → purple 1 fall; purple 1 lands flat **in front of** purple 2, which stays upright | last link fails: offset / slides past (no contact) |
| straight_domino_line | counterfactual | delete edit_001: remove purple 1 | teal, wood 1, wood 2 fall; purple 2 stays upright (gap) | same as GT | ✅ correct (chain ~10 frames slower than GT) |
| straight_domino_line | mass factual | mass edit_022: teal 0.5 kg (mass blob 4) | same as factual | same as P1 factual (purple 1 flat in front, purple 2 upright) | same last-link failure as factual |
| straight_domino_line | mass counterfactual | mass edit_022: teal 0.015 kg (mass blob 1) | teal falls but is too light to topple wood 1; chain stops at teal | chain propagates to purple 1 exactly as in the factual; only 0.7% of pixels differ from the mass factual | ❌ mass ignored (no counterfactual change) |

Figures:

- factual: ![](straight__factual__P1.jpg)
- delete edit_001, counterfactual: ![](straight__delete_edit_001__cf__P1.jpg)
- mass edit_022, factual: ![](straight__mass_edit_022__factual__P1.jpg)
- mass edit_022, counterfactual: ![](straight__mass_edit_022__cf__P1.jpg)

Pixel-difference check (fraction of pixels with |Δgray| > 0.1, averaged over all 81 frames):
mass factual vs mass counterfactual = 0.0071; P1 factual vs mass factual = 0.0073.

Caveat: one seed per video. The delete pair being correct is weak evidence, because the
model tends to stop the chain early anyway; more seeds are needed before drawing
conclusions.

Regenerate a figure with:

```
python experiments/goalforce_causalcascade/make_compare_figure.py \
    --gt <reference.mp4> --gen <generated.mp4> --out <out.jpg> --title "<title>"
```
