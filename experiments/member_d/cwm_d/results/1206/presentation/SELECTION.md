# Presentation GIFs: how the examples were chosen (fixed 2026-12-06 01:30, before generation)

**Purpose**: CWM example GIFs for the final presentation (the "presentation material, video visualisation" item of D in the 10-29 plan). Only the saved CWM inputs and predictions are used; the model is not rerun.

**How they are chosen**: to avoid cherry-picking, the examples are chosen by fixed rules, without looking at the predictions first.
1. **GIF 1 “depth does not matter”** (depth2d round 2)
   - Layout: A at x = −1 m (a-1), B a domino.
   - Conditions: the five depths with contours 3 px apart, d0_3, B15_3, B40_3, F15_3, F25_3, plus the distant control B15_55.
   - CWM condition: poke_k2_reversed, i.e. A is pushed 2 cells away from B. Physically B should not move in any condition.
2. **GIF 2 “grouping radius”**
   - Same A position, same type of B.
   - Conditions: B15_3, B15_9, B15_17, B15_34, B15_55, again with poke_k2_reversed.
3. **GIF 3 “natural scenes”** (CausalCascade re-rendered first frames, `results/1203/all35_rerender/`)
   - Scenes: all factual scenes that contain an object "touching or overlapping the pushed object in the image (≤ 2 px) but ≥ 1.5 m away in 3D" (per `depth2d/results/1203/phase0_table.md`), i.e. l_turn, straight, simple_platform.
   - Each scene gets two cells, poke_k2 and poke_k2_reversed.
   - Only these objects and the pushed object are boxed.
   - The ball_drop scene has no such object and is left out; the caption says so.

**How they are drawn**:
- Each cell alternates between the "input first frame (t = 0)" and the "CWM prediction (t = +150 ms)", with no interpolation, because interpolation would create fake motion.
- The push direction and its true length are drawn (2 cells = 16 px at 224 scale).
- The readout of each cell is taken directly from existing result files, not recomputed:
  - GIFs 1 and 2: whether B moves along, and the coupling, from `depth2d/results/1203/r2/cwm/r2_rows.json`;
  - GIF 3: whether objects moved under the forward and reverse pushes, from `phase0_table.md`.

**Replacement rule**: if a layout chosen by the rules is missing files or cannot be measured, it is replaced in the order a+1, a-3, and the replacement is recorded at the end of this file.

## Corrections after generation (01:35)
- After the first generation we found that `phase0_table.md`, on which rule 3 relies, counts Tower_Base in the platform scene as "≥ 1.5 m away in 3D" (origin distance 3.2 m). But it supports the pushed block and the two are in contact, so it does not meet the premise of being "apart in 3D".
- So GIF 3 drops the platform scene and shows only l_turn and straight.
- This correction does not depend on the predictions: Tower_Base is also dragged in the prediction, and removing it does not change the effect the GIF illustrates.
- Among the examples chosen by the rules for GIFs 1 and 2, F25_3 does not move along (in this cell 4 of the 6 layouts move along); B15_17, B15_34 and B15_55 are smears (coupling > 1.5, the same convention as Fig. A). All of these are labelled as they are; no example was swapped.
