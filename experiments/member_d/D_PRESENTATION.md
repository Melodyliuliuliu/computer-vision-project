# Member D: presentation outline (CWM supplement + VLM planners)

Draft, 2026-12-06. Five slides, about 5 minutes. Slide text is in English; every number is from `D_PAPER_SECTION.md`. The visuals already exist, and their paths are given per slide. GIFs flip between the input frame and CWM's prediction. The examples in them were fixed by a rule before generation (`cwm_d/results/1206/presentation/SELECTION.md`).

---

## Slide 1 — Where does the difficulty lie?
**On the slide**
- Question: does a model use the scene's physical structure (3D position, contact, clear paths), or image-level shortcuts?
- Two models that are easier to control than Goal Force:
  - a counterfactual world model (CWM): it predicts the effect of a push;
  - small vision-language models (VLMs): they choose which ball to push.
- Plus the geometry of our own scenes.

**Speaker note**
Goal Force is expensive to run and hard to probe. So we asked the same question of two cheaper model classes. Each experiment had its hypotheses and decision rules written down before it ran.

## Slide 2 — CWM vs Goal Force on the same inputs (case study)
**Visual**: `cwm_d/results/1206/presentation/cwm_causalcascade.gif`

**On the slide**
- Same first frame, same push: both models move the pushed object (CWM 35/35, Goal Force 32/35).
- Their agreement on the other objects comes from a single scene.
- CWM drags along objects that touch the pushed one in the image, even 4–5 m away in 3D, and even when the push goes the other way.
- How "moved" is measured matters: a pixel-difference rule flags 13% of objects in a control where nothing should move; optical flow flags 0%.
- Goal Force's response to an edit is about as large as its response to an irrelevant change in the input encoding: the outcome changes in 6/10 edited pairs, and in 6/19 physically identical pairs.

**Speaker note**
This is a case study. The 14 factual inputs contain only 4 different first frames, and Goal Force ran with one seed. Its main use was to suggest the controlled test on the next slide.

## Slide 3 — CWM groups by image adjacency, not by 3D contact
**Visual**: `cwm_d/results/1206/presentation/cwm_depth.gif`; backup `cwm_radius.gif` or Fig. A (`cwm_d/depth2d/results/1205/fig_cwm_drag.png`)

**On the slide**
- 138 rendered minimal pairs: the image layout stays fixed, and only B's depth changes. A is pushed *away* from B, so physically B never moves.
- When the two objects are 4 px apart in the image, B is dragged along at every depth (4–6 of 6 layouts per depth) and moves about as far as A.
- The grouping reaches about 50 px, roughly 3 model patches. Beyond 18 px, part of the effect is smearing rather than rigid drag.
- The depth information is in the frame: a 4B VLM tells front from behind 98–100% correctly.

**Speaker note**
In the GIF, every panel should stay still apart from A. One example per depth was chosen by a fixed rule, so the "2.5 m in front" panel happens to be one of the 2 layouts where B stays. The conclusion is provisional until the human baseline is done.

## Slide 4 — VLM planners: choosing needs reasoning, executing needs geometry
**Visual**: Fig. C (`vlm_qa/results/1205/precision_windows.png`); Fig. B (`vlm_qa/results/1205/blocked_choice_vs_exec_s15.png`)

**On the slide**
- Answering in one pass, three open VLMs choose the unblocked ball in 46–62% of blocked scenes, which is chance.
- With explicit reasoning, Qwen3.5-4B switches in 12/13 blocked scenes, against 4/13 without it; a second sampling seed again gives 12/13. When it must give a numeric angle instead, it chooses correctly in only 7/13.
- The only legal push in a blocked scene lies in a window 1.6–5.8° wide, about half the original's. None of 8 compass directions can succeed. The reasoning model executes 2/13, and 1/13 with its thinking budget doubled to 8,192 tokens.
- Checked with rigid-body physics (Bullet, in the scenes' own Blender files): windows slightly wider (median 5.7°), every claim holds.

**Speaker note**
A planner can choose the right ball and still fail to aim it. A single success rate mixes these two failures.

## Slide 5 — A strong modular reference, and what it means for the main experiment
**On the slide**
- Pipeline: the 4B only outputs object boxes, and code computes the push.
  - Succeeds in 13/13 blocked scenes and 39/39 other scenes.
  - Holds under sampling too: 65/65 blocked runs over five seeds.
  - Holds under two other prompt wordings: 13/13 each.
  - The same boxes give the path relations automatically: 104/104 match the scene oracle.
- Pitfall: if the detection prompt lists the expected objects, the obstacle gets labelled as one of them, and success drops to 4/13.
  - Seen only in Qwen3.5-4B; Gemma-4-E2B labels it correctly either way, but its boxes are about 10 px off and success is 9/13.
  - Its size depends on the wording: 5/13 and 10/13 under two other wordings.
- For the main experiment:
  - report choice and execution separately;
  - control for execution difficulty;
  - measure motion with optical flow plus a control;
  - report per scene, and compare edit effects against a reference.
- Limits:
  - open VLMs of at most 4B;
  - one CWM checkpoint and one camera;
  - the cross-model comparison is a case study;
  - the human baseline is pending.

**Speaker note**
This sets a high bar. Goal Force's value is in what this pipeline lacks (no hand-written geometry, no scene vocabulary, generated dynamics), not in choosing and aiming as such.

---

**Timing**: Slides 2 and 3 about 1.5 minutes each; the other slides about 40 seconds each. If time is short, merge Slides 4 and 5.
