# D: CWM supplementary experiments (10/29 plan, "Four-person division of work")

Task as written: get CWM running, build displacement prompts, evaluate motion in unprompted regions; run small-scale control experiments.
Deliverables: CWM experiment code, motion-completion results, cross-model comparison and presentation material.

## Contents
| Path | Contents |
|---|---|
| `code/cwm_smoke.py` | Smoke test: Goal Force force → CWM displacement prompt → predicted frame → RAFT optical flow → per-object statistics |
| `third_party/cwm_dynamics/` | Official code neuroailab/cwm_dynamics @ `c3a4d6a` (sparse checkout: `cwm/`, `external/`), unmodified |
| `weights/stanford_neuroai_models/cwm/3frame_cwm_8x8.pth` | Official weights, 1,331,340,207 bytes; sha256 in `.sha256` in the same folder |
| `weights/torch/hub/checkpoints/` | torchvision RAFT-large weights (20.1 MB, download.pytorch.org) |
| `data/causalcascade_inputs_main/` | The 4 factual scenes copied from B's repository (first frames, force CSVs, previews) and C's `object_frames.csv`; sources in `SOURCE.txt` |
| `results/1203/smoke/` | Smoke-test outputs: `SUMMARY.md`, `smoke_report.json`, panel figures, predicted frames per condition |
| `data/causalcascade_gt/` | Event graphs of the 4 scene families (copied verbatim from main@d6a4156), used to assign physical roles to objects |
| `code/cross_model*.py` | CWM vs Goal Force cross-model comparison: main table, robustness checks, diagnostic figures |
| `results/1203/cross_model/` | Cross-model outputs: `FINDINGS.md` (conclusions and limitations), `SUMMARY.md`, `CHECKS.md`, `objects.csv`, `diag/` |
| `.venv/` | Separate environment: reuses Anaconda's torch 2.7.1 (`--system-site-packages`); only timm 1.0.31 and einops 0.8.2 installed on top |
| `depth2d/` | 2D adjacency vs 3D contact experiment: `DESIGN.md` (design and decision rules), `code/` (layouts, rendering, CWM, analysis), `results/1203/` (conclusions in `FINDINGS.md`) |
| `depth2d/data/causalcascade_blend/` | The straight scene's `.blend` (the CausalCascade dataset on Hugging Face, CC-BY-4.0; sha256 and source in `SOURCE.txt`) |
| `.venv_bpy/` | Rendering environment: Python 3.11.18 + bpy 5.0.1 + numpy 1.26.4 (`conda create --solver classic`; the libmamba solver of this machine's conda does not work) |

## Running
```bash
cd cwm_d
.venv/bin/python -I code/cwm_smoke.py --out results/MMDD/smoke
```
Uses MPS by default; add `--device cpu` to switch to the CPU. On an M4, one CWM forward pass takes about 1.3–2.7 s (MPS and CPU are similar; it varies with system load); all 4 scenes take about 2 minutes, with peak memory 1.9 GB.

## Working around the official code (the script handles all of these)
1. Do not run `pip install -e .`: `setup.py` pins torch==2.0.0, numpy==1.23.5 and gradio==4.31.0.
2. Importing `cwm.model.model_pretrain` triggers `external/__init__.py`, which automatically git-clones RAFT and CutLER, pip-installs pydensecrf and downloads DINO. Before the import, the script replaces `external` with a stand-in module: optical flow uses torchvision RAFT instead, and `FlowSampleFilter` is the class taken directly from the official source.
3. The weights are loaded with `torch.load(weights_only=True)`; only numpy scalars/dtypes and `argparse.Namespace` are added to the allowlist, so there is no arbitrary deserialisation.
4. Although the displacement argument of `get_intervention_outcome` is named `[x1,y1,x2,y2]`, the actual order is (row, column) pixel coordinates. It modifies its input in place and supports only batch=1. The script passes patch-centre coordinates.
5. Force conventions: in B's CSVs, `projectile_coordy` is measured upwards from the bottom of the image, and `projectile_force_angle` is a mathematical angle (counter-clockwise positive, y axis up). The 854×480 first frame must first be **resized** (not cropped) to 832×480. All of this was checked against B's previews.
6. `get_segment` depends on DINO (CutLER) weights, which have not been downloaded, so it is not used for now.
7. Minor: `pos_embed` is not a buffer, so `model.to('mps')` does not move it to the GPU and it is copied from the CPU on every forward pass; the effect is small.

## All 35 scenes (2026-12-03)
```bash
caffeinate -i .venv/bin/python -I code/cwm_all35.py --out results/MMDD/all35   # about 13 minutes, resumable
.venv/bin/python -I code/analyze_all35.py results/MMDD/all35                    # writes SUMMARY.md and all35_rows.csv
```
Three additions compared with the smoke test:
- an exclusive-region metric: each object's box minus the parts that overlap other objects;
- two control pushes in the perpendicular directions;
- cosines computed against the direction actually moved in each condition.

Results in `results/1203/all35/SUMMARY.md`. Key points:
- **Controls**: none of the 239 objects moves.
- **Pushed objects**: for k=1, k=2 and the reverse push, 35/35 translate as a whole, by about the prompted displacement. For k=3, 29/35; all 6 failures are falling-ball scenes, which show smearing.
- **Unprompted objects**: 162 of 204 never move. 20 move only under the forward push (push-like), all of them in the L-shaped domino scene.
- **Mass edits**: mass cannot be seen in a single image. The first frames before and after a mass edit differ only by render noise (mean |difference| 1.4–2.2/255), and CWM changes no object's state in any of the 10 pairs. (12-06 correction: the earlier statement "the first frames are byte-identical" was wrong; only the re-rendered batch is byte-identical; see the end of `results/1203/cross_model/FINDINGS.md`.)

## Cross-model comparison: CWM vs Goal Force (2026-12-03)
```bash
.venv/bin/python -I code/cross_model.py --out results/MMDD/cross_model          # SUMMARY.md + objects.csv
.venv/bin/python -I code/cross_model_checks.py --out results/MMDD/cross_model   # CHECKS.md
.venv/bin/python -I code/cross_model_diag.py <gen> --out results/MMDD/cross_model/diag
```
- **Inputs**: CWM uses the results in `results/1203/all35`; Goal Force uses C's `object_frames.csv` (35 generated videos); physical roles come from the event graphs.
- **Two decision rules for CWM**: the same pixel rule as GF's, and an optical-flow rule that counts only real motion.
- Conclusions in `results/1203/cross_model/FINDINGS.md`. Key points:
  - **Pushed object**: both models push it along the force direction. GF moved it in 32/35, with median direction cosine 0.92.
  - **Early agreement**: overall κ about 0.5, but almost all of it comes from a single scene family, l_turn; in the other families, neither model moves the non-pushed objects early on.
  - **How CWM propagates**: CWM moves the objects that are adjacent in the image and lie in the push direction (including Domino_7, which in 3D is behind the pushed object), not along 3D contact.
  - **The pixel rule overestimates**: it also counts CWM's blurring and fading as motion. False positives in the background control: 13%, against 0% for the optical-flow rule.
  - **GF over long horizons**: the chain mostly does not complete; only 17/58 next-stage objects eventually move.
  - **Counterfactual edits**: neither model responds reliably.
  - **Sample size**: the 14 factual scenes have only 4 distinct first frames, so this counts only as a case study.
- The most useful next step is to get the 35 GF videos and run the optical-flow rule on GF as well.

## 2D adjacency vs 3D contact (2026-12-03)
Design document: `depth2d/DESIGN.md`. The aim is to test whether, when one object is pushed, the models (CWM, Goal Force) decide what moves along by "adjacent in the image" or by "in contact in 3D". The decision rules were written before seeing the results (§8).

**CWM round 1 conclusions** (details in `depth2d/results/1203/FINDINGS.md`):
- CWM decides what moves along by image adjacency, not by 3D contact.
  - When B is right next to A in the image (contours within about one patch), whether B is 1.5 m or 4 m behind A or 1.5 m in front, pushing A away from B almost always drags B away as a whole, by about A's displacement (median coupling 0.95–1.00).
  - B separated in the image (CH, FAR) is not carried along.
  - Depth cues in a single frame are strong (B's ground contact is 2–4 patches higher or lower than A's), so it is not that the image lacks depth information.
- Pre-registered decision rules: reverse push (drag) R = 0.92 (95% interval 0.83–1.00), forward push R = 1.00, both consistent with H2D. B40 vs FAR, reverse push p = 0.031.
- The only weakening is 2.5 m in front (F25), but there B is drawn as a ghost, which is not the physically correct "stays put" either. Whether this weakening comes from depth or from 2D distance cannot yet be separated.
- **The conclusion is provisional**:
  - the human baseline has not been done;
  - the background-push control has 1/54 false positives. The cause: the background patch stopped one cell next to B and pushed B away.
- Other findings:
  - the forward-push readout is confounded (the push's end patch lands on B), so the reverse push is primary;
  - with B held fixed, A cannot be pushed either in 6/36 layouts;
  - at the same depth, B 3–4.5 patches away in the image is "pushed at a distance" under the forward push.

**CWM round 2 (2026-12-04; decision rules written in advance in DESIGN §15; details in FINDINGS §9)**:
- 84 layouts, matched on the minimum distance between A's and B's projected contours (two levels, about 4 px and about 56 px, plus a distance scan with B 1.5 m behind); background patches at least 3 cells from the objects.
- All validity checks pass: false positives in both controls 0/84, A always moves, 84/84 static without a push.
- At the same contour distance, B is dragged away at all five depths (same depth, 1.5/4 m behind, 1.5/2.5 m in front): 6/6, 6/6, 5/6, 6/6, 4/6, median coupling 0.94–1.01. By the decision rule, round 1's weakening at F25 came from 2D distance, not depth.
- Pushing at a distance (about 56 px, forward push of 1 cell) occurs at all depths, weaker when B is in front (6/6, 6/6, 6/6, 4/6, 3/6).
- The grouping radius is about 3 patches (about 50 px). At 17–34 px some B are drawn as smears, and optical flow then gives inflated displacements.
- Outputs: `results/1203/r2/` (`layouts/`, `renders/`, `cwm/RESULTS_R2.md`, `cwm/coupling_r2.png`); code `code/make_layouts_r2.py`, `code/run_r2.sh`, `code/analyze_r2.py`.
- Paper main figure (12-05, redrawn only, not re-run): `results/1205/fig_cwm_drag.png`, code `code/fig_cwm_drag.py`; from `force-physics-research`, run `python -I cwm_d/depth2d/code/fig_cwm_drag.py`.

**Steps and outputs** (commands in DESIGN §13)
1. **Layouts**: v1 uses a fitted camera (`results/1203/layouts.json`, kept); v2 reads the camera and meshes directly from the `.blend` (`results/1203/layouts_v2/`): 54 layouts, 2D gap error ≤ 0.1 px in the main conditions.
2. **Local rendering**: `code/render_layouts.py`, environment `.venv_bpy`, 2026-12-03. Compute time about 50 minutes (about 32 s per image on mains power, 75–80 s on battery).
   - Settings copied from B's rerender.
   - Each layout has a first frame, visible/full instance masks, depth and Bullet physics ground truth, in `results/1203/renders/`.
   - Checks: `RENDER_CHECKS.md` (150 ms ground truth 54/54, Bullet whole-clip ground truth 50/54), `DEPTH_CUES.md`, `COLOR_MASKS.md`.
3. **GF inputs ready**: `renders/gf_inputs_P2/` (main conditions, 54), `gf_inputs_P1/` (24); priorities in `manifest.csv`, instructions in `renders/README_GF.md`. Needs a teammate with a GPU.
4. **Human-baseline materials**: `results/1203/human_baseline/` (54 images in shuffled order and an answer sheet; the answer key is stored separately and must not be shown to the raters).
   - Scoring (written 12-05, before any answer sheet existed): from `force-physics-research`, run `python -I cwm_d/depth2d/code/score_human_baseline.py --answers answers1.csv answers2.csv answers3.csv`; the output goes to `cwm_d/depth2d/results/<MMDD of that day>/human_baseline/RESULTS_HUMAN.md`.
   - Decision rule (DESIGN §7): human accuracy on question 1 ≥ 90% in every condition. Each condition has 18 answers; 2 wrong gives 89%.
5. **CWM**: `code/cwm_depth2d.py` → `results/1203/cwm/` (about 10 seconds per layout).
   - Pre-registered analysis: `code/analyze_depth2d.py` → `cwm/RESULTS.md`, `p_B_follows_by_cell.png`.
   - Post hoc supplementary analysis: `code/cwm_followup.py` → `cwm/FOLLOWUP.md`, `coupling_by_cell.png`.
   - Example figure: `code/examples_figure.py` → `cwm/examples_a-1_domino.png`.
6. **Phase 0** (motivation): CWM's results on 15 re-rendered first frames are in `results/1203/all35_rerender/`; summary table `depth2d/results/1203/phase0_table.md`. The 3 objects that touch in the image but are 4.0–5.3 m apart in 3D are dragged under both the forward and the reverse push. (12-06 correction: this previously said 4; one of them, the platform scene's pillar Tower_Base, has its origin 3.2 m from the pushed block, but it is the pillar holding that block, in real contact, and should not count.)

**To do** (ordered by information gain):
1. Human baseline (3 people, about 10 minutes each);
2. GF's 78 videos;
3. ~~CWM round 2 targeting the confound~~: done on 2026-12-04, see above.
4. Raising the camera.

## Known limitations
- CWM predicts only one frame 150 ms ahead, so long domino chains cannot be tested.
- It uses a 224×224 square crop, so objects on the right of the image may be cropped out.
- The per-object statistics of the 35 scenes and of the cross-model comparison use C's axis-aligned boxes, which overlap. depth2d switched to rendered instance masks; the 35 scenes have no masks yet.
- The pixel rule (pixels with grey-level difference > 0.08 covering ≥ 10% of the box) counts CWM's blurring and fading as motion. To judge whether CWM moved an object, use optical flow.
- Conversely, optical flow cannot see "ghosts": when CWM is unsure whether an object moves, it draws it blurred, and the optical flow is close to 0. depth2d therefore also reports pixel change (`cwm/FOLLOWUP.md` §6).
- CWM's "push" requires the moved patch to reappear unchanged at the destination. When the pushed object is narrower than the displacement at 224 scale, the destination patch covers an adjacent object, which amounts to prescribing the occlusion relation in the prompt. So depth2d uses the reverse push as the primary readout.
- Pushes in the perpendicular direction barely move objects (only 2 and 16 of 54 layouts), so they cannot be used to test dragging.
