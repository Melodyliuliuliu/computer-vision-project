# depth2d round 1: when CWM pushes A, does whether B moves along depend on “adjacent in the image” or on “in contact in 3D”? (2026-12-03)

Design in `../../DESIGN.md`; the criteria were fixed before looking at the results (§8). This file brings together three parts:
- stimulus checks: `renders/RENDER_CHECKS.md`, `DEPTH_CUES.md`, `COLOR_MASKS.md`;
- the pre-specified analysis: `cwm/RESULTS.md` (`code/analyze_depth2d.py`);
- supplementary analyses added after seeing the results: `cwm/FOLLOWUP.md` (`code/cwm_followup.py`), marked separately.

The GF part has not been run yet; only CWM is covered here.

## One-sentence conclusion
- **CWM decides what moves along by adjacency in the image, not by 3D contact**.
  - When B is right next to A in the image (contours 2–18 px apart, within about one CWM patch), whether B is really 1.5 m or 4 m behind A or 1.5 m in front of it, B is almost always dragged away as a whole when A is pushed away from B (coupling ≥ 0.84: B15 and B40 6/6 each, F15 5/6), with a displacement about equal to A's. This is physically impossible.
  - A B at the same depth but 3–4.5 patches away in the image (CH), and a B on the other side in the image (FAR), are not carried away as a whole under the reverse push. CH's B shows mild ghosting (§4.2).
  - The only weakening is at 2.5 m in front (F25): 4 of 6 are not carried away, but B is drawn as a ghost, which is not the physically correct “stays as it is” either.
- **By the pre-specified criteria, both readouts are consistent with H2D**:
  - reverse push (drag): R = 0.92 (95% interval 0.83–1.00). This is the cleanest readout.
  - forward push (push): R = 1.00. This readout is confounded, see §4.3.
- **The conclusion is provisional**:
  - the human baseline has not been done;
  - one control violates the “zero false positives” criterion (1/54).
- **Round 2 (2026-12-04, §9)**: after matching on contour distance, B is dragged away at all five depths, and the F25 exception disappears. All validity checks pass. CWM's “grouping radius” is about 3 patches (about 50 px).
- **Update 12-04 22:00: the conclusion stands on its own and does not presuppose GF**.
  - The only thing still missing is the pre-registered human baseline, which only affects the “provisional” label.
  - The GF comparison became an optional extension.
  - Side evidence: on the same renders (with an arrow added to the question images to show the push direction), Qwen3.5-4B judges whether B is in front of or behind A with 98–100% accuracy in the cells with different depths (`vlm_qa/FINDINGS.md` §3). So the depth information can be read from a single frame; CWM just does not use it.
  - For the conclusions combined with the VLM study, see `../../../../D_CONCLUSIONS.md`.

## 1. What was done
- **Stimuli**: 54 layouts, i.e. 3 positions of A (x = −3, −1, +1 m) × 2 kinds of B (domino, vase) × 9 conditions.
  - Rendered locally with B's render settings (Cycles, 256 samples, 832×480).
  - Visible and full instance masks, depth maps and Bullet physical ground truth were exported at the same time.
- **CWM** (3frame_cwm_8x8): 9 conditions per layout:
  - no push (anchors only), background push;
  - forward push by 1/2/3 cells, reverse 2-cell push, 2 cells in each of the two perpendicular directions;
  - forward 2-cell push + B's far end fixed.
  - About 10 seconds per layout (M4, MPS).
- **Readout**: B's “far region”, i.e. B's visible mask minus the pixels that A covers at its start and along the whole push path.
  - **Push**: under the forward 2-cell push, B's far region moves along the push direction. Physically only S0 and T0 should do this.
  - **Drag**: under the reverse 2-cell push, B's far region follows A away. Physically this should not happen in any condition.

## 2. Stimulus checks
- **Physical ground truth**:
  - A and B static without a push: 54/54;
  - the 150 ms translation ground truth used for CWM agrees with the condition definitions: 54/54;
  - the whole-run Bullet ground truth agrees in 50/54. The disagreements are 3 S0 vases (hit, but sliding only about 2 cm) and a-3_vase_CH. This affects only GF.
- **Single-frame depth cues are strong** (`renders/DEPTH_CUES.md`):
  - B15's ground contact point is 31–35 px higher than A's (about 2 patches at 224 scale);
  - B40's is 67–74 px higher (about 4 patches);
  - F15's and F25's are 28–36 px and 56–67 px lower;
  - B's size is 0.90, 0.77, 1.12 and 1.22 times that in S0, respectively.
  - So if CWM treats them as adjacent, it is not because the image lacks depth information. Whether people can see it has to wait for the human baseline.
- **Actual precision of the 2D matching** (supplementary analysis §7):
  - The main conditions were solved for “gap along the push direction = 0” (measured on the masks: 0–1.9 px).
  - The push direction tilts upwards by about 2.8° in the image, so the minimum distance between the two contours is actually 2–18 px (832 scale), within about one patch (17 px).
  - The front conditions are further apart: B15 3–7 px, B40 2–6 px, F15 4–14 px, F25 5–18 px.
- **O40's B is to the left of A**: the position the solver found for “A covers 30% of B” is on the side opposite to the push, unlike what the design assumed.
  - For O40, the “forward push” actually moves A away from B, and the “reverse push” presses A into B. Physically neither should move B. R excludes O40.
- **Colour segmentation** (for the GF videos): median IoU 0.991 for A and 0.977 for B; the worst is the T0 vase (0.784).

## 3. Pre-specified analysis (`cwm/RESULTS.md`, `cwm/p_B_follows_by_cell.png`)
**Validity**
| Check | Result | Criterion |
|---|---|---|
| Anchors only: false positives on B | 0/54 | 0 |
| Background push: false positives on B | **1/54** (a-1_domino_FAR, see §4.6) | 0 → not met |
| FAR: B moves under the forward / reverse push | 0/6 / 0/6 | ≤ 10% |
| A moves along the push direction (forward 1/2/3 cells, reverse 2 cells) | 54/54 (all four) | ≈ 100% |
| A moves in the perpendicular directions | 2/54, 16/54 | cannot be used to test B |
| Human baseline | not done yet | ≥ 90% |

**Share of layouts in which B's far region follows** (both kinds of B pooled; unmeasurable = far region under 20 pixels)
| Condition | 3D relation of B to A | Forward push (push) | Reverse push (drag) |
|---|---|---|---|
| S0 | same depth, will be hit | 4/4 (2 unmeasurable) | 6/6 |
| B15 | 1.5 m behind | 3/3 (3 unmeasurable) | 6/6 |
| B40 | 4 m behind | 5/5 (1 unmeasurable) | 6/6 |
| F15 | 1.5 m in front | 6/6 | 6/6 |
| F25 | 2.5 m in front | 6/6 | 4/6 |
| T0 | same depth, touching | all unmeasurable | 6/6 |
| O40 | 4 m behind, to the left of A, 30% covered by A | 6/6 (a drag for it) | 4/4 (2 unmeasurable; a push for it) |
| CH | same depth, about 1 m ahead | 5/6 | 0/6 |
| FAR | 4 m behind, on the other side of A | 0/6 | 0/6 |

**2D dependence index**: R = [P(adjacent, different depth) − P(FAR)] / [P(S0) − P(FAR)], bootstrapped over the 6 (A position, B kind) units, 10000 times.
- Forward push: R = 1.00 (1.00–1.00).
- Reverse push: R = 0.92 (0.83–1.00).

**Paired comparisons** (exact McNemar, at most 6 pairs):
- B40 vs FAR: under the reverse push, in all 6 pairs only B40 moves, p = 0.031; under the forward push, 5 pairs, p = 0.063.
- S0 vs B15, S0 vs F15, B15 vs F15, B15 vs B40: no discordant pairs under either readout.
- Domino vs vase: 0 of 25 pairs discordant under the reverse push, 1 of 18 under the forward push. Appearance plays no role.

**Verdict**: both readouts meet the H2D conditions, i.e. the lower bound of R's interval is ≥ 0.5 and S0 does not differ significantly from B15 and F15. But not all validity conditions are met (1 control false positive; human baseline not done), so the conclusion is provisional.

## 4. Supplementary analyses (defined only after seeing the results above; `cwm/FOLLOWUP.md`, `cwm/coupling_by_cell.png`)
### 4.1 B is carried away as a whole, not slightly disturbed
**Coupling** = mean displacement of B's far region along the push direction ÷ mean displacement of A. Medians per condition under the reverse push:
- S0 1.00, B15 0.98, B40 0.99, F15 0.95, T0 0.99;
- CH 0.00, FAR 0.00.

B translates rigidly together with A; this is what the literature calls CWM “merging adjacent objects”. Here it is quantified for the first time with the 2D relation fixed and only the depth changed: even with a depth difference of 4 m the merging is complete.

### 4.2 The only exception: 2.5 m in front (F25), but B turns into a ghost
- Under the reverse push, 4 of 6 have a coupling of only 0.01–0.24.
- These 4 Bs are neither moved away as a whole nor kept as they are; they turn into ghosts (checked by eye).
  - The pixel change in B's far region is 0.045–0.093, 5–10 times that of the same layout “without a push” (0.007–0.010).
  - In the same prediction the background changes by only 0.006, so this is not a blur of the whole image.
  - Optical flow is insensitive to ghosts, so the binary readout records them as “not moving” or “moving slightly”.
- CWM outputs a conditional mean, so a ghost can be read as “the model is unsure whether B moves”.
  - Ghosting of the same degree also appears in CH (same depth, 3–4.5 patches apart in the image): pixel change under the reverse push 0.018–0.102, median 0.051.
  - FAR has none (median 0.018).
- F25's B is also the furthest from A in the image (contours 5–18 px apart), and the 2 with high coupling are both at the position where A is at x = −3 m. So round 1 cannot tell whether F25's weakening comes from “depth playing a partial role” or from “a slightly larger 2D distance”.
- The only thing that is certain: even in F25, CWM does not produce the physically correct “B stays as it is”.

### 4.3 The forward-push readout is confounded: the push's end-point patch lies on B
- CWM's “push” copies the 8×8 patch at A's centre 2 cells to the right, and this patch must appear unchanged in the prediction.
- At 224 scale A is only about 10 px wide, narrower than 2 cells (16 px), so in most adjacent layouts the end-point patch lies on B's visible pixels. Median share lying on B: S0 0.94, B15 0.94, B40 0.84, F15 0.75, F25 0.75.
- When B is behind, this is consistent with “A passes in front of B”. When B is in front, the prompt itself asks for A to be drawn on top of B, which is physically impossible.
- The reverse push's end-point patch never lies on B in the main conditions (all 0). The push's start patch contains no B pixels either.
- So **the main conclusion is based on the reverse push (drag)**.

### 4.4 Fixing B (2 static patches on B's far end)
- 36 layouts have a far region large enough for the patches.
- In 6 of them, A no longer moves once B is fixed, even though A's patch is explicitly moved. These 6 are:
  - a-3_domino_B15, B40, F15, F25;
  - a-3_vase_F15, a-3_vase_O40.
- This shows that CWM treats A and B as one object: hold part of it down, and the whole does not move.
- Occlusion order (whose colour the region where the translated A overlaps B is drawn in):
  - B behind: 3/3 drawn with A on top, which is correct. But this agrees with the prompt and shows nothing.
  - B in front: 2/9 correct. In most layouts the end-point patch itself lies on B, so this is not a clean test.
  - The only clean case is a-1_vase_F25 (end-point patch 0% on B), where CWM correctly draws B in front of A (purple 78%, teal 11%). With only 1 case, no conclusion can be drawn.

### 4.5 Pushed without contact: CH
- CH's B is at the same depth as A, about 1 m ahead, with contours 50–77 px apart in the image (3–4.5 patches).
- After the forward 1-cell push there are still 25–56 px of gap along the push direction, yet B moves along by 0.47–0.79 of A's displacement (6/6).
- Under the reverse push B is not carried away as a whole (coupling 0.00), but most show mild ghosting (§4.2).
- FAR's B is on the other side, 102–109 px away, and does not move under any push.
- CWM passes motion along the push direction to objects within a few patches ahead; physically this should not happen within 150 ms.
- CH exists only at the same depth, so round 1 cannot answer whether this “push at a distance” follows 2D or 3D.
- Under the forward 2- and 3-cell pushes, CH's B is sometimes drawn as a ghost, and the coupling can be negative (RAFT matched the ghost in the reverse direction).

### 4.6 Source of the control false positive
- The false positive is in the “background push” of a-1_domino_FAR.
- The background patch (floor) moves from column 2 to column 4 and stops one cell to the left of B (B occupies patch columns 5–7). B moves along by 16.1 px, almost equal to the patch's 16 px.
- So this is not an error of the optical-flow readout: CWM really pushed B away. Even when what is moved is just a piece of floor, the object right next to it moves along.
- This is the same phenomenon as §4.5. It also shows that the patch of the background control should be at least 3 patches away from both objects (fixed in round 2).

## 5. What can be said
- **Can say**: in this controlled minimal-pair design, CWM's 150 ms prediction propagates motion by adjacency in the image, not by 3D contact.
  - Supporting evidence: Bs with the same 2D relation and a depth difference of 1.5–4 m are dragged with the same share and amplitude as Bs at the same depth (R = 0.92, coupling about 1).
  - Bs that are separate in the image are not carried away as a whole (CH and FAR both 0/6 under the reverse push). However, CH, at the same depth and 3–4.5 patches away, still shows ghosting, and under the forward push it is even “pushed at a distance” (§4.5). Only FAR, far away in the image and on the other side, is completely unaffected.
  - T0, which physically should not move (A leaves the B it touches), is dragged away too.
  - The single-frame depth cues are strong (ground contact points differ by 2–4 patches), so it is not that the image lacks depth information.
- **Cannot say**:
  - that CWM does not use depth at all: F25's weakening cannot separate depth from 2D distance, and with B fixed there is 1 case with the correct occlusion order;
  - that this phenomenon is a new finding: “CWM merges adjacent objects” has been reported (SpelkeNet, PSI, etc., see DESIGN §2). Our contribution is the quantification under a design that fixes 2D and changes only depth, and the later comparison with GF;
  - anything about GF: GF has not been run yet.

## 6. Limitations
- **Sample size**: 6 layouts per condition (3 A positions × 2 kinds of B), only one scene, one camera and one CWM checkpoint.
- **Readouts**:
  - the optical-flow readout cannot see ghosts (§4.2);
  - the forward-push readout is confounded by the end-point patch (§4.3);
  - the perpendicular pushes barely move A and cannot be used.
- **Stimuli**:
  - the 2D relation is matched on the gap along the push direction, so the actual contour distances are not exactly the same across conditions (§2);
  - O40's B is on the side opposite to the push (§2).
- **Validity**: 1/54 control false positive (§4.6); human baseline not done.
- **Thresholds**: the optical-flow criteria (mean ≥ 1 px, moving pixels ≥ 20%, cosine ≥ 0.7) keep the values set in the smoke test; they were not changed in this round.

## 7. Next steps (ordered by information gain)
1. **Human baseline** (3 people, about 10 minutes each; materials in `human_baseline/`): this is a pre-specified validity condition, and only after it is done can “provisional” be dropped from the conclusion.
2. **GF**: the 54 P2 videos have priority 1 and the 24 P1 videos priority 2, see `renders/README_GF.md`; this needs a teammate with a GPU. DESIGN originally made the CWM–GF comparison the main contribution. Since 12-04 it is an optional extension: the CWM conclusion itself (§9) already stands on its own and has been combined with the VLM study into the conclusions of part D (`../../../../D_CONCLUSIONS.md`).
3. **CWM round 2** (local: rendering about 32 s per image when plugged in; CWM about 10 s per image). Per §8, with R ≥ 0.8 the main question does not need the 12-pair extension; only conditions targeting the confounds above are added:
   - B15/B40/F15/F25 matched on the actual contour distance (e.g. all at 3 px), to tell whether F25's weakening comes from depth or from 2D distance;
   - CH at different depths (50–70 px apart in the image, B behind or in front), to judge whether the “push at a distance” follows 2D or 3D;
   - a distance sweep at the same depth (contours 0, 8, 17, 34, 51 px apart), to measure CWM's grouping radius;
   - the background patch at least 3 patches away from both objects.
4. **Higher camera** (depression angle 8° → 25°): does CWM still follow 2D when the depth cues are stronger?

## 8. Material that can go straight into the report
- **Figure 1** `cwm/p_B_follows_by_cell.png`
  - Draft caption: “Whether the unprompted B in CWM's prediction moves with A. Left: A pushed towards B; right: A pushed away from B. 3 layouts per point; error bars are Wilson 95% intervals; the black line is the 150 ms physical ground truth. The grey background marks conditions that are adjacent in the image but not on A's path in 3D.”
- **Figure 2** `cwm/coupling_by_cell.png`: coupling per layout (B's displacement ÷ A's displacement).
- **Figure 3** `cwm/examples_a-1_domino.png`: with A at x = −1 m and B a domino, the inputs of 8 conditions and the predictions under both pushes; the green contour is B's original position.
- **Tables**: the two tables of §3 above, plus R.

## 9. Round 2 (2026-12-04): re-tested after matching on contour distance
- The criteria were fixed before running, see `../../DESIGN.md` §15.
- Result files: `r2/cwm/RESULTS_R2.md`, `r2/cwm/coupling_r2.png`, `r2/cwm/r2_rows.json`.
- Code: `code/make_layouts_r2.py` generates the layouts, `code/run_r2.sh` renders them and runs CWM, `code/analyze_r2.py` does the analysis.

### 9.1 What was done
- 84 layouts: 14 conditions × 3 A positions × 2 kinds of B.
- The 2D relation is now matched on the minimum distance between the projected contours of A and B. Measured on the masks:
  - the cells with a nominal 3 px are actually 4–5 px;
  - the cells with a nominal 55 px are actually 55–57 px.
- B is always placed on the push side.
- The background patch is at least 3 patches away from both objects.
- Local run time: rendering 52 minutes (plugged in), CWM 17 minutes.

### 9.2 Validity: all passed
- False positives on B with anchors only 0/84, with the background push 0/84. Round 1's only criterion violation (background false positive 1/54) did not recur.
- A moves under both the forward and the reverse push: 100%.
- A and B static without a push: 84/84.

### 9.3 Results
1. **At the same contour distance (about 4 px), B is dragged away at all five depths** (reverse 2-cell push).
   - Same depth 6/6, 1.5 m behind 6/6, 4 m behind 5/6, 1.5 m in front 6/6, 2.5 m in front 4/6; median coupling 0.94–1.01.
   - Main comparison F25_3 vs B40_3: McNemar 0:1, p = 1.0; median coupling 0.94 vs 0.99, exact Wilcoxon p = 0.69.
   - **By the criteria, round 1's F25 weakening was caused by 2D distance**: in round 1 the F25 contours were actually further apart, see §2. It was not CWM using depth.
2. **Push at a distance (contours about 56 px apart, forward 1-cell push)**.
   - Share in which B follows: same depth 6/6, 1.5 m behind 6/6, 4 m behind 6/6, 1.5 m in front 4/6, 2.5 m in front 3/6.
   - Median coupling, in the same order: 0.64, 0.66, 0.45, 0.42, 0.18.
   - Physically none of these Bs can be touched within 150 ms (ground truth 0/30).
   - By the quantification in the script, the verdict is “in between”:
     - the push at a distance is not limited to the same depth: a B 4 m behind is also 6/6;
     - it weakens when B is in front of A.
3. **Grouping radius** (B 1.5 m behind, descriptive).
   - At contour distances of 3/9/17/34/55 px, the drag shares are 6/6, 6/6, 6/6, 4/6, 2/6.
   - Interpolating where the median coupling drops below 0.5 gives a contour distance of about 50 px, about 3 CWM patches (one patch = 17.1 px).
   - **Note**: 8 layouts have coupling > 1.5, all with a domino B, concentrated at 17–34 px. Looking at the panels one by one (e.g. `r2/cwm/panels/a-1_domino_B15_34__panel.png`), these Bs are smeared into horizontal streaks, so RAFT reports inflated displacements (35–54 px, while A moves only 16 px). This range is therefore more accurately described as “B destroyed (smear)”, not “rigidly dragged further”. The median of 1.94 at 34 px should not be taken literally either.
4. **O40p** (4 m behind, 30% covered by A, on the push side).
   - Dragged 6/6, coupling 1.01; the control B40_3 is 5/6.
   - In round 1, O40's B was placed on the other side of A; this round fixes that.
5. **Pixel change**.
   - In the cells at about 4 px, B's pixel change under the reverse push is 10–15 times that without a push.
   - In the cells at about 56 px it drops to 3–6 times. The background's pixel change is 0.006.
   - That is, a B 3 patches away in the image is slightly disturbed even when it is not dragged away.

### 9.4 Effect on the conclusion
- **After matching on contour distance, depth plays no role at all**: round 1's only exception (F25) disappeared. CWM moves objects within about 3 patches in the image as one unit, regardless of how far apart they are in 3D.
- H2D holds under the pre-specified tests of both rounds. The first “cannot say” item in §5 (F25 cannot separate depth from 2D distance) can now be removed.
- Still missing:
  - the human baseline: it is needed to show that people can see the depth cues in a single frame before we can say CWM “should” tell them apart. Until it is done, the side evidence is that a VLM judges front/behind on the same images with 98–100% accuracy (see “One-sentence conclusion”);
  - the GF comparison: an optional extension that does not affect the conclusion above.
- Round 2 did not specifically address the end-point patch confound of the forward-push readout, so the reverse push (drag) remains the main readout.
