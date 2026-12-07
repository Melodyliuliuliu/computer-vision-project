# CWM vs Goal Force cross-model comparison: conclusions and caveats (2026-12-03)

## Data sources
| File | Content | Generating script |
|---|---|---|
| `SUMMARY.md`, `objects.csv` | All numbers | `code/cross_model.py` |
| `CHECKS.md` | Duplicate inputs, which scene family the agreement comes from, which objects exactly | `code/cross_model_checks.py` |
| `diag/*.png` | CWM predictions and change maps for two factual scenes | `code/cross_model_diag.py` |

The previous version, which used only the pixel rule, is kept in `../cross_model_v1/` and was not deleted.

## Setup
- Both models get the same first frame and push the same object in the same direction.
- **CWM**: displacement prompts of 1–3 cells (8 px/cell, 224 crop); a single step predicts the frame 150 ms later.
- **Goal Force (GF)**: force control, force 30, seed 5, generating 81-frame videos. Per-object motion uses C's annotation.
- **Physical reference**: the stage order of the CausalCascade event graph. Objects fall into four classes:
  - trigger: the pushed object
  - next: the immediately following stage in the chain
  - later: later stages
  - bystander: objects not in the event graph
- **CWM uses two ways to decide “moved”**:
  - pixel rule: the same as GF's annotation rule.
  - optical flow: counts only real motion. Mean RAFT optical flow ≥ 1 px and moving pixels ≥ 20%, computed over the object's exclusive region (its box minus the parts that overlap other boxes).

## Main findings

### 1. The pushed object: both models move it along the push direction
- CWM's displacement prompt is a hard constraint: 35/35 moved.
- GF moved it in 32/35 videos; the median cosine between the motion direction and the push direction is 0.92.
- In 18/35 GF videos it only starts moving at the 2nd latent frame or later (k ≥ 2), and in another 3/35 it never moves.

### 2. Early comparison: moderate agreement on the surface, but almost all of it comes from l_turn
The early comparison uses CWM's 150 ms frame against the GF frame at which the pushed object starts to move.
- Overall Cohen κ is about 0.5: 0.56 with the pixel rule, 0.51 with optical flow.
- By optical flow, all 21 objects that both models judge as “moved” are in l_turn.
- In ball_drop and platform, neither model makes unpushed objects move early.
- Within single scene families, l_turn shows moderate agreement with optical flow (κ 0.42). straight also gets 0.42 with the pixel rule, but only because both sides judge the same vase as moved, while CWM's optical flow shows that the vase did not move (see items 4 and 5).
- So the overall κ mainly reflects differences between scene families, not object-level agreement (`CHECKS.md` §2).

### 3. CWM's “propagation” follows the 2D image, not 3D contact
- By optical flow, the only unpushed objects CWM moves are 3 in l_turn:
  - Domino_2, Domino_3: next, physically plausible.
  - Domino_7: the domino at the end of the second row, later. In the image it is next to the pushed object, but in 3D it is behind the pushed object and should not move this early.
- All 3 are within 50 px of the push point (224 scale), and none of them moves under the reverse push (`CHECKS.md` §3).
- So CWM's behaviour is to push apart whatever is adjacent in the image along the push direction, not to propagate along 3D contact.

### 4. The choice of decision rule changes the conclusion
- Measuring CWM with GF's pixel rule also counts the blurring and fading in CWM's prediction as “moved”:
  - under the background control, 13% of unpushed objects are falsely judged as moved; with optical flow, 0%.
  - the vase in the straight scene moved 10/10 by the pixel rule and 0/10 by optical flow.
  - `diag/l_turn_domino_obstacle_course__factual.png` shows it directly: under the background control the back-row objects are “faded”, with optical-flow p95 of only about 0.25 px.
- Under the 2-cell push, the share of unpushed objects judged as “moved”: pixel rule 43%, optical flow 12%. The report must give both.

### 5. GF may have the same annotation contamination (not verified)
- The later and bystander objects that GF already moves “when the pushed object starts to move” are Domino_6, Domino_7 and the gold ball in l_turn, and Vase_Back2 in straight.
- Their boxes all overlap or touch the pushed object's box.
- Most likely the pushed object's motion entered these boxes, rather than GF really moving them (`CHECKS.md` §4).
- Without the GF videos at hand, this cannot be verified.

### 6. Over the long horizon only GF can be looked at: the chain mostly does not complete
In the factual scenes, the share of objects in each class that eventually moved:

| Scene family | Objects | Eventually moved |
|---|---|---|
| all | next | 17/58 |
| ball_drop | blocks | 3/36 (in the ground truth, too, only the top few blocks move) |
| platform | pillars | 0/6 |
| straight | wooden blocks | 8/10 |
| l_turn | next / later | 6/6 / 15/15 |

CWM is a single-step model, so this item cannot be compared.

### 7. Counterfactual edits: neither model responds reliably
**CWM**
- The first frames before and after a mass edit are byte-identical, so the outputs are necessarily identical.
- Of the 11 geometric-edit pairs (delete, move, scale), only 4 show a change in 1–2 objects.

**GF**
- Geometric edits change the motion curves: the mean difference per pair is 0.001–0.21, median 0.06–0.08. But none of the 11 pairs changes “which objects eventually move”.
- Mass edits change the final outcome in 6/10 pairs, but most have no ground truth to judge them by. Only the two straight pairs were checked by hand earlier, in P1:
  - delete edit_001: GF got it right.
  - mass edit_022: by the ground truth, after the mass change the chain should stop at the first block, but GF's per-object outcome did not change: a failure.
- There is no noise floor, for two reasons:
  - only one seed was run;
  - with the same first frame and a different control signal, GF's video can differ a lot. The 5 straight generations share one first frame (the base factual scene plus the factual scenes of 4 mass pairs), and the maximum curve difference among them reaches 0.79.
- So the curve difference of a single pair cannot be attributed to the edit itself.

## Caveats (limitations that can go into the report)
1. **The effective sample is very small.**
   - The 14 factual scenes have only 4 distinct first frames; the 35 inputs have only 19.
   - CWM is deterministic, so the same image gives exactly the same result.
   - So the shares above should be read as case analyses of 4 scenes, not as statistical conclusions.
2. **Time is not aligned to physical time.**
   - CWM is fixed at 150 ms, and GF's latent frames have no physical time scale, so “the frame at which the pushed object starts to move” is used for alignment.
   - At k=1 GF's pushed object often has not moved yet, so comparing at k=1 is meaningless (κ 0.14 / 0.00).
3. **GF has only the pixel rule** (C's annotation): no optical flow, and its videos are not available for checking.
4. **The boxes are imprecise.** Axis-aligned boxes are used, they overlap each other, and there are no instance masks.
5. **Crop loss.** CWM uses the 224 crop; 32 of the 271 objects are outside it.
6. **The physical reference is only the stage order.** It comes from the event graph, not a frame-by-frame simulation; “early on, only objects touching the pushed object move” is an assumption.

## Next steps (from most to least informative)
1. **Ask C for the 35 GF videos (mp4)** and run the same optical-flow metric on GF. Then both models are compared with the same method that counts only real motion, and the annotation contamination of item 5 can be verified along the way.
2. **Use instance masks instead of boxes**: re-render with B's `rebuild_scenes.py`, or segment with SAM.
3. **Run at least 3 GF seeds per counterfactual pair** to get a noise floor.
4. **Add different first frames**: right now each scene family has only 1 factual image.

## Reproduction
```bash
cd cwm_d
.venv/bin/python -I code/cross_model.py --out results/MMDD/cross_model
.venv/bin/python -I code/cross_model_checks.py --out results/MMDD/cross_model
.venv/bin/python -I code/cross_model_diag.py l_turn_domino_obstacle_course__factual --out results/MMDD/cross_model/diag
```

## Corrections and additions (same day, found while designing the 2D/3D experiment)
1. **Correction concerning the vase in items 4 and 2.**
   - “The vase is 0/10 by optical flow” counted only the forward push. In the original image Vase_Back1 is also judged as moving under the reverse push (optical flow 3.79 px, moving pixels 32%).
   - So straight's κ 0.42 with the pixel rule cannot simply be put down to “both sides misjudging”.
2. **Revision of item 3: CWM's “propagation” still follows the 2D image, but it is not just “pushing apart along the push direction”.**
   - On the first frames re-rendered by B (`goalforce-rerender`@b6a5e22, static scene, Cycles rendering), the 4 objects that touch or overlap the pushed object in the image while being at least 1.5 m away from it in 3D are all dragged along under both the forward and the reverse push; this is “merging”, not “pushing apart”.
   - Of the 20 objects that are separate from it in the image, only 2–3 moved.
   - See `../../../depth2d/results/1203/phase0_table.md` and `../all35_rerender/diag/`.
   - This agrees with the CWM paper's own admission that “adjacent objects get merged”; on its own it is not a new finding.
3. **Addition: CWM on the re-rendered first frames has been run.**
   - The results are in `../all35_rerender/`; only the 15 distinct first frames were run; mass pairs reuse the factual first frame, so their results are necessarily identical.
   - The re-rendered l_turn shows an overall drift of about 0.5–1.5 px under the background control, and the target ball is judged as “moved” by optical flow, so the control for this scene is not completely clean.
   - GF will be rerun on these first frames. Once the new videos are out, the cross-model comparison should switch to the re-rendered first frames.

## Corrections (2026-12-06, found while checking this file for the paper draft)
1. **Item 7's “the first frames before and after a mass edit are byte-identical” is wrong.**
   - What is byte-identical: within a scene family, the factual first frames of the mass pairs are identical to the base factual first frame, and the counterfactual first frames of the different mass pairs are identical to each other (line 79 of `../all35/SUMMARY.md` states this correctly).
   - The factual and counterfactual first frames of the same mass pair have different md5. The difference is only rendering noise spread over the whole image: mean |diff| 1.4–2.2 (0–255), p99 11–20, and pixels with diff > 30 make up 0.05–0.41%.
   - The conclusion is unchanged: mass cannot be seen in a single image, and CWM did not change the state of any object in any of the 10 pairs (0/10). But the reason is “the first frames differ only by rendering noise”, not “they are byte-identical”. In the re-rendered batch (`../all35_rerender/`) the mass pairs reuse the factual first frame, and only there are they byte-identical.
2. **Item 7's “maximum curve difference reaches 0.79” is not the same statistic as the edit pairs' “mean difference”.** Recomputed with exactly the same statistic as the edit pairs (post-hoc analysis, `../../1206/cross_model_nuisance/NUISANCE.md`, code `code/cross_model_nuisance.py`):
   - Generations with the same first frame and the same force, differing only in how the control CSV writes the (unchanged) factual mass, are physically the same situation. Across 19 such pairs of generations, the median GF motion-curve difference is 0.099 (0.001–0.218), and the whole outcome differs in 6/19 pairs.
   - Mass-edit pairs: median curve difference 0.098 (0.008–0.291), whole outcome different in 6/10 pairs. Geometric-edit pairs: 0.056–0.079, whole outcome different in 0/11 pairs.
   - So “mass edits change GF's whole outcome (6/10)” cannot be attributed to the edit itself: the same physical situation with a different mass encoding also gives different outcomes in about one third of the pairs. The pairs share first frames and are not independent, so no significance test is done.
3. **The “4 objects” in item 2 of “Corrections and additions” should be 3.** (Found on 12-06 while making the presentation GIFs.)
   - The 3D distances in `phase0_table.md` are between object origins. In the platform scene, the origin of Tower_Base is 3.2 m from the pushed Heavy_Top_Block, but it is the pillar holding up that block, and the two are in contact.
   - Without it: on the re-rendered first frames, 3 objects touch the pushed object in the image while being 4.0–5.3 m away in 3D (Domino_7 and Final_Target_Sphere in l_turn, Vase_Back1 in straight), and all of them are dragged under both the forward and the reverse push (3/3). In the original images there are 4 such objects, and the forward and the reverse push each move 1 of them.
   - The direction of the conclusion is unchanged: CWM drags along objects that are adjacent in the image but separate in 3D.
