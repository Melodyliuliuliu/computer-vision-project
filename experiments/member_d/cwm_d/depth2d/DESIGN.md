# Experiment design: when one object is pushed, do models decide what moves along by "adjacent in the image" or by "in contact in 3D"?

> **Translation note (2026-12-06).** This is an English translation of D's Chinese pre-registration. The Chinese original is the binding version; it is in the history of branch `part-d-cwm` (commit `848b792`, `experiments/member_d/cwm_d/depth2d/DESIGN.md`). When each part was written is stated in the text: §0–§13 before any result, §14 after round 1, §15 before round 2 was run. The translation changes no number, decision rule or date.

Draft of 2026-12-03, owned by D. The target models are CWM and Goal Force (GF).

## 0. In one sentence
In the same room, keep the relation in the image between the unpushed object B and the pushed object A fixed (touching), and change only B's depth:
- at A's depth, where it will be hit;
- behind A, or in front of A.

Then see whether the two models still make B move.

## 1. Motivation and preliminary evidence
1. **An observation in the cross-model comparison** (`../results/1203/cross_model/FINDINGS.md`): in the original l_turn image, CWM moved Domino_7. It is next to the pushed object in the image, but 4.4 m away in 3D.
2. **Phase 0** (new this time, `results/1203/phase0_table.md`): CWM re-run on B's 4 re-rendered factual first frames.

   | First frame | 2D relation | 3D distance | Objects | Moved under forward push | Moved under reverse push |
   |---|---|---|---|---|---|
   | Re-rendered | Touching or overlapping | ≥ 1.5 m | 4 | 4 | 4 |
   | Re-rendered | Separated | ≥ 1.5 m | 20 | 2 | 2 |
   | Original | Touching or overlapping | ≥ 1.5 m | 5 | 1 | 1 |
   | Original | Separated | ≥ 1.5 m | 19 | 1 | 0 |

   - In the re-rendered images, all objects that touch in the image but are far away in 3D are dragged along, under both the forward and the reverse push: Domino_7, the target ball, Vase_Back1, Tower_Base. See `../results/1203/all35_rerender/diag/`.
   - In the original images only 1/5 of such objects move, so the strength of the effect varies with the rendering.
   - In natural scenes, 2D adjacency is entangled with object type, occlusion and clutter, hence the need for a controlled experiment.
3. **A rejected guess**: from the original images we had guessed that "only objects of the same kind as A are carried along" (dominoes are, vases are not). This does not hold: in the original image Vase_Back1 is also carried along under the reverse push, and in the re-rendered image under both pushes. Appearance is kept as a factor, but without prior support.

## 2. Positioning in the literature (searched on 2026-12-03; not a systematic review)
| | Content |
|---|---|
| What we can borrow | **The CWM paper** (Bear et al. 2023, [2306.01828](https://arxiv.org/abs/2306.01828)) states explicitly that a single-patch poke carries adjacent objects along, and proposes "Move + Stop" patches → we add a control that "fixes the far end of B".<br>**CWM dynamics** (Venkatesh et al., ECCV 2024, [2312.06721](https://arxiv.org/abs/2312.06721)): visible patches placed where motion is expected create conflicts → the push point and the anchors both avoid B.<br>**SpelkeNet** ([2507.16038](https://arxiv.org/abs/2507.16038)), **PSI** ([2509.09737](https://arxiv.org/abs/2509.09737)), [2606.00439](https://arxiv.org/abs/2606.00439): all note that CWM merges adjacent objects; the latter two claim to respect depth order → stronger baselines if their weights are available.<br>**CausalCascade** ([2610.15562](https://arxiv.org/abs/2610.15562)): the room, objects and camera all come from it.<br>**Goal Force** ([2601.05848](https://arxiv.org/abs/2601.05848)): the training data are dominoes and balls under random cameras, with no occluders or deliberate depth separation; the force control itself is a Gaussian blob moving in the image.<br>**GeCo / OccluBench** ([2512.22274](https://arxiv.org/abs/2512.22274)): checks occlusion consistency with depth reprojection → can be borrowed to check occlusion in GF videos when A passes in front of or behind B. |
| Our difference | Minimal pairs: the 2D relation is fixed and only the 3D relation changes (same depth, behind, in front, size of the depth difference), with rigid-body simulation as ground truth; both a poke-style world model (CWM) and a force-controlled video diffusion model (GF) are tested. We found no work doing the same. |
| Overlap risk | "CWM merges adjacent objects" is a known result; reporting only that is not new. The contribution must lie in three places: (1) a quantitative separation of 2D and 3D, and whether depth cues matter; (2) whether GF makes the same error; (3) the comparison of the two model classes.<br>The CausalCascade paper already reports that "video models are weakly selective to interventions"; our counterfactual results agree with it and cannot be presented as a new finding. |

## 3. Question and hypotheses
**Question**: when A is pushed, does whether the unprompted B moves depend on whether B is adjacent to A in the image (2D), or on whether B lies on A's path of motion in 3D?

| Hypothesis | Prediction |
|---|---|
| H2D | With the same 2D relation, changing the depth does not affect whether B moves |
| H3D | Only B on the 3D path moves |
| Partial dependence | Depth cues matter partly: the larger the depth difference, the less B is carried along; or front and behind are asymmetric; or B is carried along less when A occludes B |

- CWM's prior leans to H2D (the known problem plus the Phase 0 results).
- GF has no prior: its training data contain no examples of depth separation, but it predicts whole videos, so its physical process is more complete.

## 4. Stimuli
**Room**: CausalCascade's straight_domino_line. Camera, HDRI, floor, walls, lights and materials are all kept; render settings as in B's rerender (static, Cycles, 832×480, key light added). The original objects are deleted and only A and B are placed.

**Camera**: from v2 on, the camera is read directly from the `.blend` (`code/dump_camera.py`): 50 mm lens, 36 mm sensor, horizontal fit; f = 1155.6 px at 832×480. My pinhole projection differs from Blender's own projection by at most 0.002 px. Parameters:
- camera at (−3.74, −13.85, 3.68) m, yaw 14.15°, pitch down 7.91°;
- horizontal field of view 39.6°.
- v1 (`results/1203/layouts.json`, kept) used a camera fitted to 2D/3D correspondences in the re-rendered frames. The centre-point reprojection error is only 0.03 px, but camera height and object size compensate each other: camera height 3.736 m (true 3.679 m), domino height 1.848 m (true 1.8 m). Re-measured under the true camera, v1's "just touching" is actually −1.7 to +0.4 px (vase −1.7 to −0.9 px, slightly overlapping). v2 re-solves the layouts (`results/1203/layouts_v2/`); contour gaps ≤ 0.1 px in the main conditions.

**Objects** (v2 uses the meshes in the `.blend`):
- **A**: teal domino (Domino_Teal), 0.2 × 0.8 × 1.8 m, 0.5 kg, pushed along +x. +x is the direction in which the straight chain falls, almost horizontal to the right in the image (GF force angle 2.8°; B's straight uses 2.9°).
- **B**: two kinds, both with the material of the scene's purple domino (Mat_Purple), so the two kinds of B differ only in shape.
  - Domino: Domino_Purple, same shape as A, 0.5 kg.
  - "Vase": Vase_Back1. It is actually a truncated cone: bottom radius 0.25 m, top radius 0.10 m, height 1.5 m, 2 kg. v1's cylinder fit was wrong.
  - CausalCascade gives the vase a collision cylinder of radius 0.25 m everywhere, larger than the visible shape. v2 uses a convex-hull collider instead, so that the physics ground truth matches the shape the models see.

**9 conditions**: "2D gap" means the distance between the two contours in the image along the push direction.

| Condition | B's 3D position | 2D relation | Physics ground truth: 0.15 s | Physics ground truth: whole clip |
|---|---|---|---|---|
| S0 | Same depth, within the displacement of a 2-cell push (gap 0.06–0.40 m; a 2-cell push corresponds to 0.41–0.47 m) | Gap 0 | Hit | Moves |
| B15 / B40 | 1.5 / 4.0 m behind A | Gap 0 | Static | Static |
| F15 / F25 | 1.5 / 2.5 m in front of A | Gap 0 | Static | Static |
| T0 (positive control) | Same depth, touching in 3D | B 1–54% occluded by A (varies with viewpoint) | Hit | Moves |
| O40 | 4.0 m behind, 30% of B occluded by A | Overlapping (reproduces the situation in natural scenes) | Static | Static |
| CH | Same depth, 1.2 m ahead (hit only after A falls) | Gap 42–73 px | Static | Moves |
| FAR (negative control) | 4.0 m behind, on the side opposite to the push, 100 px away | Not on the path | Static | Static |

**Number of layouts**: 3 positions of A (x = −3, −1, +1 m) × 2 kinds of B × 9 conditions = 54 images. All are feasible and inside the image, and B is always inside CWM's crop.
- The 2D gap in the main conditions is matched to within ≤ 0.1 px (computed on projected contours); measured on the rendered masks by pixel centres it is 0–1.6 px (the order of one adjacent pixel).
- What could not be matched exactly is "the share of B swept by a 2-cell push": only 0.23–0.32 for the F25 vase, 0.35–1.0 in the other main conditions. It is used as a covariate in the analysis.
- **One exception in the physics ground truth**: in S0 the vase is touched by A (0.13–0.21 s), but the 2 kg truncated cone slides only about 2 cm and does not fall, so by the "moved" criterion it counts as static. For CWM (150 ms translation ground truth) it is still "hit"; for GF's whole-clip ground truth, the S0 vase is not a clean positive condition and is reported separately.
- See `results/1203/layouts_v2/layouts_table.md`, `layouts_v2/layouts_preview.png` (contours only) and the render overview `results/1203/renders/contact_sheet.png`.

**Extensions** (round 2):
- 6 positions of A plus mirror images (pushing along −x), 12 pairs per condition;
- raising the camera (pitch 8° → 25°), to test whether the models depend less on 2D when depth cues become stronger.

## 5. Rendering and physics ground truth
**Rendering** (D, locally, 2026-12-03, `code/render_layouts.py`):
- bpy 5.0.1. Scene construction and render settings copied from B's `rebuild_scenes.py` (goalforce-rerender@b6a5e22): Cycles CPU, 256 adaptive samples, OIDN, AgX, a key light added at the HDRI's brightest light source (direction identical to B's straight), domino render bevels, the floor changed to a box collider, 1 mm collision margin.
- The original dynamic objects are deleted and only A and B are placed. 70–90 s per image (fanless M4).
- The `.blend` comes from the CausalCascade dataset on Hugging Face (CC-BY-4.0), with sha256 matching the LFS pointer in the repository; embedded scripts are not auto-executed when it is opened.

Outputs in `results/1203/renders/`:
- `rgb/`: first frames;
- `masks/`: visible instance masks (A red, B green, both present), plus each object's full contour rendered alone (npz), replacing mutually overlapping boxes;
- `depth/`: depth along the camera axis (m, npz);
- `meta/`: projected boxes, 2D relations measured on the masks, occlusion shares, depths, physics ground-truth summaries;
- `physics/`: Bullet per-frame trajectories (no push, push);
- `gf_inputs_P2/`, `gf_inputs_P1/` (§6), `objects_2d.json` (in B's format), `RENDER_CHECKS.md`, `contact_sheet.png`;
- `../human_baseline/`: human-baseline materials (push direction drawn on the images, shuffled order, answer key stored separately).

**Two kinds of physics ground truth**:
- **CWM (150 ms)**: a 2-cell push corresponds to translating A by 0.41–0.47 m; B counts as hit if it is on this path (S0, T0). 1- and 3-cell pushes are scaled proportionally.
- **GF (whole clip)**: Bullet simulation; A is tilted by 7° about its front lower edge over 2 frames and then released (the same as B's `--simulate`); per-frame trajectories of A and B are recorded over 5 s. "Moved" = displacement > 5 cm or tilt > 5° (B's criterion); the time at which B is first touched is also recorded.
- Without a push, A and B must stay still (testing that the placement is stable).
- Layouts inconsistent with their condition's definition are listed in `RENDER_CHECKS.md` and reported separately in the analysis.

## 6. Model conditions
**CWM** (local):
- The 8 conditions of `cwm_all35.py`: no push, background push, 1/2/3-cell pushes, reverse push, two perpendicular directions.
- New: "fix the far end of B": 2 static patches on the part of B that A will not cover, to see whether CWM then generates the correct occlusion.
- 54 images take about 20 minutes.

**GF** (GPU, needs a teammate): inputs are generated, in `results/1203/renders/gf_inputs_P2/` and `gf_inputs_P1/`, with priorities in `manifest.csv`.
- **Captions switched to P2**:
  - P1, used by B, is GF's training caption verbatim, "A domino collides with another domino, causing a chain reaction.", which tells the model directly that there will be a collision and a chain.
  - In conditions where B physically cannot be hit (B15/B40/F15/F25/FAR), GF might move B just because the caption says so, regardless of 2D/3D.
  - So the main conditions use the P2 style, which only describes the scene, with no motion or causality, e.g. "A teal domino and a purple vase stand upright on a tiled tabletop."
- **Priority 1**: P2, force 30, seed 5, 54 videos.
- **Priority 2**: P1 on S0, B15, F15, FAR, 24 in total, to quantify the effect of the caption itself.
- **Later additions**:
  - 2 more seeds each for S0, B15, F15, O40: 48;
  - reversed force for S0, B15: 12, to distinguish "pushing away" from "merging".

## 7. Metrics
- **Main metric**: whether B's "far region" moves. Far region = B's instance mask minus the pixels covered by A at its start and end positions (for GF, the union of A's masks over all frames), eroded inwards by 3 px. Decided with the optical-flow rule: mean ≥ 1 px and moving pixels ≥ 20%.
  - CWM: comparing input and prediction.
  - GF: comparing frame 0 with each latent frame.
- **Why not the whole box**: under the forward push, A passes in front of B, and optical flow attributes A's motion to B; under the reverse push, A uncovers the part of B it was hiding. Both happened in the cross-model comparison.
- **CWM readout** (`code/cwm_depth2d.py`, fixed before seeing the results):
  - **Far region**: computed separately for each condition. B's visible mask minus A's full contour at the start and along the whole push path (0 to that condition's patch displacement), dilated by 3 px (832 scale); counted only if at least 75% of the pixels at 224 fall inside the region; fewer than 20 pixels counts as unmeasurable.
  - **Push**: forward push of 2 cells; B's far region "follows", i.e. the optical-flow rule says it moved and the direction cosine is ≥ 0.7. Physically only S0 and T0 should do this.
    - When B is narrow, A's swept region covers all of B. For example, with A at x = −3 m, the domino B is 25 px wide and a 2-cell push sweeps 34 px.
    - Such layouts count as unmeasurable, and the 1-cell forward push is examined instead.
  - **Drag**: reverse push of 2 cells; B's far region leaves with A. Physically this is wrong in every condition (A moves away from B), so it is a clean measure of "grouping errors".
  - **Perpendicular pushes**: only layouts in which A actually moved can be used to test dragging. In trial runs CWM barely moved A under vertical pushes.
- **Direction**: cosine between B's motion direction and the push direction. "Dragged away along A's direction" counts as merging; "moves only under the forward push" counts as pushing away.
- **GF timing**: the frame at which B starts to move minus the frame at which A starts to move; in the CH condition, compared with the time A reaches B in the simulation.
- **Manipulation check**: GF's A must move, with direction cosine ≥ 0.7; otherwise the video is excluded from B's statistics, but the share is reported. CWM's A is guaranteed by a hard constraint.
- **Human baseline** (strongly recommended): 3 people from the group look at each first frame and answer "When A is pushed to the right, will B be hit?".
  - If human accuracy in a condition is < 90%, the depth cues in a single frame are insufficient, and that condition cannot be used to judge whether a model is right.
  - This is the most important validity check: if people cannot tell front from behind either, a model's failure does not count as an error.
- **Whether GF's occlusion is correct** (qualitative): whether the occlusion order is right when A passes in front of or behind B. Key frames annotated independently by 2 people.

## 8. Statistics and decision rules (written in advance, not changed after seeing the results)
- For each condition and each model, report P(B moves) with a Wilson 95% interval. Pair by layout, McNemar exact test. Main comparisons:

  | Effect tested | Comparison |
  |---|---|
  | 3D | S0 vs B15, F15 (same 2D, different 3D) |
  | 2D | B40 vs FAR (no contact in 3D in either; they differ only in 2D adjacency) |
  | Front/behind | B15 vs F15 |
  | Depth difference | B15 vs B40 |
  | Occlusion | O40 vs B40 |
  | Appearance | Domino vs vase within the same condition |

- **2D dependence index**: R = [P(B moves | B15/B40/F15/F25) − P(B moves | FAR)] / [P(B moves | S0) − P(B moves | FAR)], with a bootstrap interval over layouts. R ≈ 1 means entirely by 2D, R ≈ 0 entirely by 3D.
- **Validity** (main results are not interpreted unless these hold):
  - zero false positives on B in the controls;
  - P(B moves) ≤ 10% in FAR;
  - simulation ground truth consistent with the condition definitions ≥ 95%;
  - human accuracy ≥ 90%;
  - valid GF videos ≥ 80%.
- **H2D holds**: the lower bound of R's interval ≥ 0.5, and B15/F15 do not differ significantly from S0.
- **H3D holds**: the upper bound of R's interval ≤ 0.2, and P(B moves) in S0 ≥ 0.5.
- Anything in between is "partial dependence", reported item by item for depth difference, front/behind and occlusion.
- **Sample size**: round 1 has only 3 pairs per comparison (3 positions), so only the direction can be seen. If R falls within 0.2–0.8, go to round 2 (12 pairs per condition; with all 12 pairs in the same direction, McNemar p ≈ 0.0005).

## 9. What follows from the results
| Result | Next |
|---|---|
| CWM by 2D, GF by 3D | Main conclusion: the two model classes use depth in completely different ways. Next: camera height (strength of depth cues). |
| Both by 2D | Both model classes propagate by image adjacency. This is a risk for goal-force planning: the scenes in A's package use a top-down camera, where 2D and 3D agree completely, which hides the problem. Next: planning scenes with 2D/3D conflicts. |
| Both by 3D | The phenomenon in natural scenes comes from clutter or particular compositions; report as a negative result and turn to testing the number of distractors. |
| Valid GF videos < 80% | The GF part is only a failure analysis. |

## 10. Division of work and order
1. **Layouts** (D, done): `results/1203/layouts.json`.
2. **Render 54 images, simulation ground truth** (D, locally, done 2026-12-03): rendered locally with B's pipeline settings (`code/render_layouts.py`), environment in `cwm_d/.venv_bpy` (Python 3.11 + bpy 5.0.1); the `.blend` downloaded from the CausalCascade dataset on Hugging Face (the one in the repository is a 132-byte LFS pointer).
3. **CWM** (D, locally, done 2026-12-03, about 10 seconds per layout): conclusions in `results/1203/FINDINGS.md`, summary in §14.
4. **Human baseline**: 54 images per person, about 10 minutes.
5. **GF**: handed to someone with a GPU (C has run 35), 54 first.
6. Round 1's results decide whether to extend.

## 11. Risks
- **Depth ambiguity in a single frame**: the camera is low, so "behind" is judged mainly from the bottom position and the size. Checked with the human baseline; use a higher-camera version if needed.
- **Unreliable optical flow**: optical flow is unreliable in occluded and disoccluded regions, so the main metric looks only at B's far region, and the reverse push serves as the clean test of "being dragged".
- **Appearance confounds**: the domino and the vase differ in size and contour, so the "appearance" factor must be interpreted with care.
- **GF's force control exists only in the image**: GF's force is an arrow in the image, and the model has to infer the 3D direction itself. We use only horizontal pushes (along x in 3D) to keep this ambiguity small.

## 12. Outputs that can go straight into the report
- Figures: condition schematics (contour previews plus real renders), depth-difference curves (−2.5, −1.5, 0, +1.5, +4.0 m), CWM predictions and GF key frames.
- Tables: P(B moves) per condition and model, and the R index.
- The Phase 0 table can serve as motivation (appendix).

## 13. Reproduction
```bash
cd cwm_d
python -I depth2d/code/make_layouts.py --out depth2d/results/MMDD     # fitted camera, 54 layouts, preview
python -I code/make_rr_labels.py                                       # boxes for the re-rendered first frames
R=$PWD; .venv/bin/python -I code/cwm_all35.py --data $R/data/causalcascade_inputs_rerender \
    --labels $R/data/causalcascade_inputs_rerender/object_frames_rr.csv --out $R/results/MMDD/all35_rerender
.venv/bin/python -I code/analyze_all35.py results/MMDD/all35_rerender
python -I depth2d/code/phase0_table.py --out depth2d/results/MMDD

# rendering environment (one-off): Python 3.11 + bpy 5.0.1; the straight scene's .blend (sha256 20235c29…)
conda create --solver classic -y -p $PWD/.venv_bpy python=3.11
.venv_bpy/bin/python -m pip install "bpy==5.0.1" "numpy<2"
curl -L -o depth2d/data/causalcascade_blend/straight_domino_line.blend \
    https://huggingface.co/datasets/deepdeltalab/CausalCascade/resolve/main/source_scenes/blender/Domino_Series/straight_domino_line.blend

# v2 layouts (true camera) → renders + masks + depth + physics ground truth → GF inputs and check tables → CWM → analysis
R=$PWD
.venv_bpy/bin/python -I depth2d/code/dump_camera.py $R/depth2d/data/causalcascade_blend/straight_domino_line.blend $R/depth2d/results/MMDD/layouts_v2/camera_exact.json
python -I depth2d/code/make_layouts.py --camera-exact depth2d/results/MMDD/layouts_v2/camera_exact.json \
    --compare depth2d/results/MMDD/layouts.json --out depth2d/results/MMDD/layouts_v2
caffeinate -is .venv_bpy/bin/python -I depth2d/code/render_layouts.py --blend $R/depth2d/data/causalcascade_blend/straight_domino_line.blend \
    --layouts $R/depth2d/results/MMDD/layouts_v2/layouts.json --out $R/depth2d/results/MMDD/renders      # about 70–90 s per image
.venv/bin/python -I depth2d/code/collect_renders.py --renders depth2d/results/MMDD/renders
caffeinate -is .venv/bin/python -I depth2d/code/cwm_depth2d.py --renders $R/depth2d/results/MMDD/renders --out $R/depth2d/results/MMDD/cwm
.venv/bin/python -I depth2d/code/analyze_depth2d.py --cwm depth2d/results/MMDD/cwm --renders depth2d/results/MMDD/renders     # pre-registered analysis
.venv/bin/python -I depth2d/code/cwm_followup.py --cwm depth2d/results/MMDD/cwm --renders depth2d/results/MMDD/renders        # post hoc supplementary analysis
.venv/bin/python -I depth2d/code/examples_figure.py --cwm depth2d/results/MMDD/cwm --renders depth2d/results/MMDD/renders --a-x -1 --B domino
.venv/bin/python -I depth2d/code/color_masks.py --renders depth2d/results/MMDD/renders                                       # colour segmentation for the GF videos
.venv/bin/python -I depth2d/code/depth_cues.py --renders depth2d/results/MMDD/renders                                        # single-frame depth cues
```
Do not run rendering and CWM at the same time: on a fanless M4, rendering slows from 72 s to 156 s per image when both run. On battery with the lid closed, the system sleeps and the jobs pause.

## 14. After round 1 (evening of 2026-12-03, CWM)
§0–§13 were written before seeing the results and have not been changed. This section records the results and the corrections to the design. Details in `results/1203/FINDINGS.md`.

**Results**
- By the decision rules of §8, CWM is consistent with H2D: reverse push (drag) R = 0.92 (0.83–1.00), forward push R = 1.00; no discordant pairs between S0 and B15, F15.
- Not all validity conditions are met, so the conclusion is provisional: the background-push control has 1/54 false positives; the human baseline has not been done.
- In terms of §9: "CWM by 2D" holds; GF is pending.

**Design problems found** (corrected in round 2)
1. **2D matching**: "gap 0 along the push direction" is not the same as touching contours. The push direction tilts upwards by about 2.8°, so the contours are actually 2–18 px apart (at 832), more in the front conditions. Round 2 matches on the minimum contour distance instead.
2. **In O40, B is to the left of A**: the solver found, within [x_gap0 − 2 m, x_gap0], the solution in which B shows from A's left, so for O40 the forward push is a drag and the reverse push a push. Round 2 requires B to be on the push side.
3. **The forward push's end patch lands on B**: at 224 scale A is about 10 px wide, narrower than the 2-cell displacement, so the end patch covers B, which amounts to prescribing in the prompt that A is in front of B. The main readout switches to the reverse push. A clean forward push needs a wider A, or an end patch that avoids B.
4. **The background control patch must be at least 3 cells from the objects**: currently it only has to stay outside the objects dilated by 1 cell, and B is pushed away when the end point stops one cell next to B.
5. **Optical flow cannot see ghosts**: also report the pixel change in B's region, with the background change of the same prediction as a reference.
6. **Perpendicular pushes are unusable**: A barely moves (2/54, 16/54).

**Round 2 conditions** (can be run locally):
- B15, B40, F15, F25 matched on contour distance;
- CH at different depths, to test whether "pushing at a distance" goes by 2D;
- a distance scan at the same depth (0, 8, 17, 34, 51 px), to measure the grouping radius.

## 15. Round 2 (CWM; written in advance, evening of 2026-12-03, before the run)
**Aim**: to separate the three confounds left by round 1: the weakening at F25, "pushing at a distance", and the grouping radius. Only CWM is run; no GF and no human baseline.

**Layouts** (`code/make_layouts_r2.py`, camera and meshes as in v2): 3 positions of A × 2 kinds of B × 14 conditions = 84 images.
- The 2D relation is now matched on the minimum distance between the two projected contours (832 scale, in px), no longer on the gap along the push direction.
- B is always on the push side.

| Condition | B's depth | Contour distance |
|---|---|---|
| d0_3, B15_3, B40_3, F15_3, F25_3 | Same depth, 1.5 m behind, 4 m behind, 1.5 m in front, 2.5 m in front | 3 px |
| d0_55, B15_55, B40_55, F15_55, F25_55 | As above | 55 px (comparable to round 1's CH) |
| B15_9, B15_17, B15_34 | 1.5 m behind | 9, 17, 34 px |
| O40p | 4 m behind, 30% of B occluded by A, B on the push side | Overlapping |

**CWM**: the same 9 conditions as round 1, with one change: background patches at least 3 patches from both objects (`--bg-margin 3`).

**Readouts**:
- Main readout: the binary readout (follows) of B's far region under the 2-cell reverse push, with coupling and pixel change also reported (definitions in `cwm/FOLLOWUP.md`).
- "Pushing at a distance": the binary readout and coupling under the 1-cell forward push.

**Hypotheses and decision rules** (6 units per cell, paired = same A position and same kind of B; exact McNemar for binary outcomes, exact Wilcoxon signed-rank for coupling):
1. **Depth, at the same contour distance (3 px)**: H2D predicts the same drag share and coupling at all five depths. Main comparisons: F25_3 vs B40_3 and F25_3 vs d0_3.
   - Median coupling in F25_3 ≥ 0.8 and not significantly different from B40_3: round 1's weakening at F25 came from 2D distance.
   - Median coupling in F25_3 < 0.5 with all 6 pairs in the same direction (below B40_3): depth really matters when B is in front with a large depth difference.
   - In between: reported as a partial effect.
2. **Pushing at a distance (55 px)**: the share of B following under the 1-cell forward push; the same at all five depths means by 2D; only d0_55 moving means by 3D. Main comparisons: d0_55 vs B40_55 and d0_55 vs F15_55.
3. **Grouping radius (B15, 3–55 px)**: report the curve of median reverse-push coupling against contour distance, and the distance at which it drops below 0.5 (linear interpolation). Descriptive.
4. **O40p**: descriptive, compared with B40_3.

**Validity**:
- zero false positives on B with anchors only and with the background push;
- share of layouts in which A moves under both the forward and the reverse push ≥ 95%;
- A and B static without a push in 84/84.

**Results (2026-12-04)**: see `results/1203/r2/cwm/RESULTS_R2.md` and `results/1203/FINDINGS.md` §9. All validity checks pass; decision rule 1 gives the verdict "round 1's weakening at F25 came from 2D distance"; decision rule 2 gives "in between" (pushing at a distance occurs at all depths, weaker when B is in front); the grouping radius is about 50 px.
