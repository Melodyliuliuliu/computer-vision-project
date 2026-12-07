# Part D (CWM + VLM Q&A): standalone conclusions and contributions to the paper (2026-12-04; 12-05 added §12 numeric angle, §13 detection + code geometry, §14 neutral detection prompt, §15 colour-word prompts, §16 a second model, §17 all four variants and automatic relation extraction; 12-06 added the CWM vs GF cross-model case study to the paper draft, plus a post hoc check; on the morning of 12-06, §18 replicated §11's 12/13 with a new seed; 12-07 hardening: §19 sampling seeds, §20 Bullet rigid bodies, §21 Gemma, §22 other wordings, §23 thinking budget 8192)

This file brings together D's supplementary experiments. Every conclusion uses only results we ran ourselves and does not depend on teammates' new GF videos. Details and all numbers are in the individual files:

| Part | File |
|---|---|
| CWM: depth2d, two rounds (2D adjacency vs 3D contact) | `cwm_d/depth2d/results/1203/FINDINGS.md` |
| CWM: 35 CausalCascade scenes; case comparison with the GF annotations | `cwm_d/results/1203/all35/SUMMARY.md`, `cwm_d/results/1203/cross_model/FINDINGS.md` (the 12-06 corrections are at the end) |
| GF: how much inputs describing the same physical situation differ (12-06, post hoc check) | `cwm_d/results/1206/cross_model_nuisance/NUISANCE.md` |
| VLM Q&A (A's 52 scenes + depth2d questions) | `vlm_qa/FINDINGS.md` |
| Execution precision in A's scenes (added on the evening of 12-04; pure geometry) | `vlm_qa/results/1204/action_precision/SUMMARY.md` |
| VLM gives a numeric angle after reasoning (§12, 12-05), with post hoc analysis | `vlm_qa/results/1204/angle/RESULTS_ANGLE.md`, `vlm_qa/results/1204/angle/POSTHOC.md` |
| VLM only detects; geometry computed by code (§13, 12-05) | `vlm_qa/results/1204/detect/RESULTS_DETECT.md` |
| VLM detection with a neutral prompt (§14, 12-05), with post hoc diagnosis | `vlm_qa/results/1205/detect_neutral/RESULTS_DETECT_NEUTRAL.md`, `vlm_qa/results/1205/detect_neutral/POSTHOC_NEUTRAL.md` |
| VLM detection: the prompt gives colour words and does not list objects (§15, 12-05) | `vlm_qa/results/1205/detect_vocab/RESULTS_DETECT_VOCAB.md` |
| The same detection prompts on Qwen3.5-0.8B (§16, 12-05) | `vlm_qa/results/1205/detect_xmodel/RESULTS_DETECT_XMODEL.md` |
| The detection pipeline on all four variants (Preserve), and structured relations extracted automatically from the boxes (§17, 12-05) | `vlm_qa/results/1205/detect_rel/RESULTS_DETECT_REL.md` |
| §11 replicated with only the random seed changed (§18, 12-06) | `vlm_qa/results/1205/think_rep/RESULTS_THINK_REP.md`; `vlm_qa/FINDINGS.md` §2.13 |
| 12-07 hardening: the modular baseline with 5 sampling seeds (§19) | `vlm_qa/results/1207/detect_seeds/RESULTS_DETECT_SEEDS.md`; `vlm_qa/FINDINGS.md` §2.15 |
| 12-07 hardening: aiming windows under Bullet rigid-body physics (§20) | `vlm_qa/results/1207/bullet/RESULTS_BULLET.md`; `vlm_qa/FINDINGS.md` §2.14 |
| 12-07 hardening: another family, Gemma-4-E2B (§21) | `vlm_qa/results/1207/detect_gemma/RESULTS_DETECT_GEMMA.md`; `vlm_qa/FINDINGS.md` §2.16 |
| 12-07 hardening: the detection prompts in two other wordings (§22) | `vlm_qa/results/1207/detect_wording/RESULTS_DETECT_WORDING.md`; `vlm_qa/FINDINGS.md` §2.17 |
| 12-07 hardening: §12's thinking budget raised to 8192 (§23) | `vlm_qa/results/1207/angle_budget/RESULTS_ANGLE_BUDGET.md`; `vlm_qa/FINDINGS.md` §2.18 |

## 0. Summary
The paper's main question: when a model decides "which object to push, and what happens after the push", does it use the scene's physical structure (3D position, contact, whether a path is clear) or image-level shortcuts? The 11-07 plan asks whether GF switches to the alternate when the path is blocked; the 10-29 plan asks whether the model uses physical state causally. At heart, it is the same question. GF is the main object of study. Part D answers three components of the question with two classes of models that are easier to control precisely, plus a geometric analysis of A's scenes themselves.

1. **Does a world model propagate motion by 3D contact? No.**
   - CWM moves objects that touch in the image as one unit, regardless of how far apart they are in 3D: with contours about 4 px apart, objects at depth differences of 0–4 m are all dragged along.
   - This "grouping" extends to about 3 patches (about 50 px).
   - Basis: two pre-registered rounds, 138 rendered layouts in total.
2. **Can a planner see from the first frame that "the path is blocked, switch balls"? Not in a single forward pass; with explicit reasoning, yes.**
   - Three open VLMs of ≤ 4B choose correctly in 46–62% of blocked scenes, i.e. at chance.
   - The failure point is "constructing the implicit path between objects". When the path is drawn on the image, the 4B recognises the obstacle (12/13, false alarms 0/91). When it first writes the path out in its reasoning, it switches to the alternate: 12/13 under each of two independent sampling seeds (specificity +0.62 and +0.77; §11, §18; §18 is a pre-registered replication).
   - But this depends on the output format and the reasoning budget: when asked for a numeric angle, the same first frames give only 7/13 correct choices (§12). The original format replicated under a new seed, so this drop cannot be put down to a lucky §11; §12 itself has a single seed. On 12-07 §12's own reasoning was continued with the budget raised to 8192 (pre-registered §23): 8/13 correct choices, no recovery, so this drop was not caused by the 4096 budget being too tight.
3. **After choosing the right object, the push must also be accurate, and blocked items demand high precision.**
   - For the red ball's direction to be within 30°, the alternate's push direction must fall in a window 1.6–5.8° wide.
   - Re-checked on 12-07 under A's Bullet rigid-body settings (pre-registered §20): the windows are slightly wider (1.4–7.7°, median 5.7°), and all four claims hold; the widening comes from collision-induced throw caused by friction between the balls.
   - This holds in all 13 families: the alternate's window is about half the original ball's.
   - With verbal actions in 8 directions (one per 45°), no direction succeeds in blocked scenes.
   - The five pre-registered experiments of 12-05 (§12–§16):
     - the 4B gives a numeric angle itself after reasoning: execution 2/13, verdict "reasoning does not repair execution". On 12-07 the same reasoning was continued with the budget raised to 8192 (pre-registered §23): execution 1/13, verdict "with the budget doubled, reasoning still does not repair execution"; 12/13 items had still not finished at 8192;
     - the 4B only outputs object boxes and code computes the geometry, with the detection prompt listing the scene's objects: execution 4/13, verdict "perception is not enough either". But the boxes are within about 1 px; the failures come from the obstacle being called one of the prompt's colours, or being missed;
     - removing only the object list from the prompt: the obstacle is called "gray" 13/13, execution **13/13**, the ceiling. Obstacle labels 13/13 vs 4/13, paired p = 0.004, verdict "the labelling errors are induced by the object-listing prompt".
     - This depends on a colour synonym table written before the run. Under the neutral prompt, the 4B uses its own colour words (the lighter red ball is "pink", the cyan ball "blue"); accepting only the original words gives 4/13.
     - When the prompt gives colour words (red, cyan, orange, gray) and still does not list objects, this dependence disappears: the 4B calls the three balls by the task's names and the obstacle "gray", and accepting only the original words gives **13/13**, in all three prompts (§15).
     - Given only red, cyan and orange, without gray, the obstacle is still labelled right 13/13, against 4/13 when objects are listed (p = 0.004). On the 4B, what induces the mislabels is listing the objects, not the colour words.
     - On the smaller Qwen3.5-0.8B (§16), this mechanism did not replicate. Given only red, cyan and orange, it calls all 13 obstacles red or cyan; when objects are listed, it mostly does not box the obstacle. Only with gray in the vocabulary does it get them all right, executing 12/13. So the safe recipe is: a vocabulary that covers the colours of all objects in the scene, and no object list.
     - With all four variants (§17): the 4B modular baseline pushes the original ball in factual, irrelevant and visual_change (39/39, execution 39/39), blocked 13/13; Effect and Preserve are both at the ceiling. Using only its detection boxes and A's corridor rule, the derived "is the path clear, and what blocks it" agrees with A's oracle relation table 104/104 (held-out set 48/48). This can serve as the extraction accuracy for RQ3's "structured relations (automatically extracted)". With an open 4-word vocabulary (including gray), the 0.8B also labels the obstacle right 13/13: what it needs is gray in the vocabulary, not a closed vocabulary.
     - With 5 sampling seeds on 12-07 (pre-registered §19): these 52 items were re-run with the sampling recommended on the model card; the 4B gets blocked execution 65/65, Preserve 195/195 and relation extraction 520/520, verdict "still robust under sampling"; the 0.8B gets blocked 62/65. At the stricter T = 20° the 4B's blocked is 54/65, all failures in 3 families; when aiming at the centre of the interval, the red ball in these 3 families already deviates 16.6–19.7° from the target direction.
     - With another family, Gemma-4-E2B, on 12-07 (pre-registered §21): it also labels the obstacle right when the objects are listed (13/13 vs 13/13), verdict "not replicated", so "listing objects induces mislabels" occurs only on Qwen3.5-4B. Under c4 Gemma's colour words are all right, and execution is 9/13 (verdict "partial"); the failures come from box localisation: median distance to the true objects about 10 px (4B about 1 px), so the scan planner aims 0.9–1.8° off; in the same table, the planner that aims straight at the red ball's centre gets 13/13.
     - With two other wordings on 12-07 (pre-registered §22): I wrote two other wordings of the detection prompts, each with three arms (listing objects, o3, c4). Under both new wordings c4 gives 13/13 on the 4B and 12/13 on the 0.8B, verdict "can execute". "Listing objects induces mislabels" replicated under wording 2 (8 vs 0, p = 0.008); under wording 1, listing the objects caused mislabels in only 3 families (3 vs 0, p = 0.25), verdict "partial". Without the object list, the obstacle is labelled right 13/13 under all three wordings. So the recipe is robust to wording; the mechanism has a consistent direction, but its size depends on the wording.
   - So the 4B's perception, including localisation and identity, suffices for execution. What is missing is geometry in language. The identity errors are prompt-induced: they disappear when objects are not listed, and when the prompt also gives colour words covering all objects, not even a synonym table is needed. The 0.8B can do it too (12/13), but the vocabulary must include the obstacle's colour (§16, §17).

**Taken together**:
- The information in a single frame suffices: depth cues are strong and VLMs read front and behind; they also see an obstacle on a drawn line; they localise objects to about 1 px, and when the prompt does not list objects, they recognise the obstacle 13/13.
- Both model classes lack the step "compute the relations between objects", so each falls back on a shortcut: CWM on image adjacency, the VLM on colour preference.
- Once the relation is made explicit, the VLM chooses the right object, but this depends on the output format and the reasoning budget. Execution also needs continuous actions accurate to a few degrees: the 4B cannot do the geometry in language. When it only detects and code does the geometry, a prompt that lists objects makes it label the obstacle as one of the listed balls; without the list and with colour words that cover all objects, it succeeds 13/13 (0.8B 12/13), with no synonym table. With all four variants, Effect and Preserve both reach the ceiling (§17).

This gives the main experiment five things (§5):
- an evaluation that separates "choice" from "execution";
- a difficulty confound that must be controlled;
- a set of reference baselines (from single-pass VLMs to "VLM detection + code geometry", which chooses and aims correctly in all four variants, with Effect and Preserve both at the ceiling);
- the accuracy of automatically extracted relations for RQ3 (the 4B's boxes, 104/104, §17);
- a testable mechanism hypothesis.

## 1. Evidence and status of each conclusion
| # | Conclusion | Key evidence | Status |
|---|---|---|---|
| 1 | CWM decides what moves along by image adjacency, not by 3D contact | Round 1 R = 0.92 (0.83–1.00); round 2, matched on contour distance: at about 4 px, B is dragged at all five depths, coupling 0.94–1.01 | The pre-registered decision rules hold in both rounds; all round-2 controls are clean; only the human baseline is missing, so still marked "provisional" |
| 1b | On the same CausalCascade inputs, both CWM and GF move the pushed object; beyond that, neither the propagation nor the response to edits matches physics | Pushed object: CWM 35/35, GF 32/35; non-pushed objects: overall κ about 0.5, but all 21 objects that both move are in l_turn, and within-scene κ ≤ 0.42; on the re-rendered first frames, 3 objects that touch in the image but are 4.0–5.3 m apart in 3D are dragged along whether pushed forward or backward; the pixel rule gives 13% false positives in the background control (optical flow 0%); GF's mass edits change the whole-clip outcome in 6/10 pairs, and so do 6/19 pairs that describe the same physical situation with only the mass encoding changed | Exploratory case study, not pre-registered; the 14 factual inputs have only 4 distinct first frames; GF has one seed and only pixel-rule annotations; 6/19 is the post hoc check of 12-06 |
| 2a | Single-pass VLMs do not switch because the path is blocked | Three models, blocked 46–62%; without reasoning, the 4B picks by colour, favouring cyan in 23 of 26 items | Pre-registered |
| 2b | The bottleneck is constructing the implicit path, not the rule, and not failing to see the obstacle | Told in text which path is blocked: 13/13; asked "is there anything on the line" without a drawn line: 0/13; with the line drawn: 12/13 (false alarms 0/91) | Pre-registered; the drawn-line branch was written after seeing part of the results, before it ran |
| 2c | Explicit reasoning repairs "which one" | Thinking on: blocked picks the alternate 12/13 vs 4/13 (paired p = 0.021; legal action 12/13 vs 3/13, p = 0.004); irrelevant switches only 4/13; the probability of reaching ≥ 12/13 by sampling alone is about 7×10⁻⁵. 12-06, only the random seed changed (§18): blocked again 12/13, irrelevant 2/13, specificity +0.77; both seeds pooled 24/26 (92%, Wilson 76–98%; this treats the 26 runs as independent, so it is too narrow) | Pre-registered (§11; §18 replication, verdict "replicated"); forced to stop 19/26 and 16/26; one sample per item per seed, so only sampling variation is tested. On 12-05, with a numeric-angle format (§12), the choice was only 7/13, not replicated (same-family pairs 6 vs 1, p = 0.125); since the original format replicated, this drop cannot be put down to a lucky §11, but §12 has only one seed |
| 3 | The only solution in blocked scenes requires aiming within ±1–3°; the alternate's window is half the original ball's | 0.05° scan over 52 variants × 2 candidates | Post hoc geometric analysis, deterministic, no model involved; straight-line disc model. Re-checked on 12-07 under A's Bullet rigid-body settings (pre-registered §20): all four claims hold, blocked alternate window median 5.7° (1.4–7.7°), ratio of the alternate's to the original ball's window 0.43; without friction the difference from the disc model is 0.2° (pipeline check passed) |
| 3b | A reasoning VLM that gives a numeric angle itself cannot execute either | 4B with thinking: blocked execution success 2/13 (T = 30°); median angle error 6° (direct answer 44°, p = 0.005); but only 7/13 correct ball choices | Pre-registered (§12), verdict "reasoning does not repair execution"; 25/26 items cut off; one sample per item. The same with the budget doubled to 8192 on 12-07 (§23, continuing the same reasoning): execution 1/13 (2/13 at 4096, p = 1), alternate chosen 8/13, 12/13 still forced to stop, about 21 minutes per item |
| 3c | The 4B localises precisely enough; the execution failures come from identity binding | 4B detection + code geometry: blocked 4/13; box-to-true-object distance median 1.1 px (max 4.4 px); all 4 items with the obstacle labelled right succeed; 11/13 when all labels are right | Pre-registered (§13), verdict "perception is not precise enough either" (the rule's wording; what actually falls short is the labels); 11/13 is a post hoc diagnosis that uses oracle identities |
| 3d | The identity errors are prompt-induced; without an object list in the prompt, 4B detection + code geometry executes | Removing only the object list from the detection prompt: blocked execution 13/13 (§13: 4/13; paired 9 vs 0, p = 0.004); obstacle label right 13/13 vs 4/13 (p = 0.004); box error median 0.9 px | Pre-registered (§14), both verdicts hold; depends on the broad tier of a colour synonym table written before the run (pink, blue, yellow, brown), and gives 4/13 when only the original words count (3e removes this dependence); one sample per item |
| 3e | With colour words and no object list in the prompt, execution works without a synonym table; the mislabels are induced by listing objects, not by colour words | Three prompts (closed 4 words, open 4 words, open 3 words without gray): blocked execution 13/13 each, original words only; all three balls called by the original words 13/13 (§14: 1/13, p < 0.001); without gray, the obstacle is still labelled right 13/13 (§13 with the object list: 4/13, p = 0.004) | Pre-registered (§15), both verdicts hold; all three prompts are at the ceiling, so they cannot be ranked; the mechanism part did not replicate on the 0.8B (3f); with two other wordings on 12-07 (§22): o3 and c4 still 13/13, the mislabelling with the object list replicated under one new wording (8 vs 0) and was 3 vs 0, not significant, under the other (verdict "partial"), see 3j |
| 3f | On Qwen3.5-0.8B the mechanism does not replicate, but a vocabulary covering all objects' colours still works | Obstacle labels, o3 vs §13: 0/13 vs 0/13 (p = 1): given three colour words, all 13 obstacles are called red or cyan; with the object list, 8/13 families have no box on the obstacle; c4 (with gray): obstacle labelled right 13/13, execution 12/13 | Pre-registered (§16): main verdict "not replicated", both notes hold; practical verdict "can execute"; same model family, n = 13; o4 was run later in §17 (see 3g) |
| 3g | The modular baseline achieves Effect and Preserve together | 4B detection + code geometry: pushes the original ball in factual, irrelevant and visual_change 39/39, execution 39/39; blocked 13/13. 0.8B: 39/39, execution 38/39; blocked 12/13. With an open 4-word vocabulary (incl. gray), the 0.8B labels the obstacle right 13/13 (o3 0/13, p < 0.001): it needs gray in the vocabulary, not a closed vocabulary | Pre-registered (§17 M2, M3), verdicts hold; scored with the straight-line disc model; one greedy sample per item. With 5 sampling seeds on 12-07 (pre-registered §19), verdict "still robust under sampling": 4B blocked 65/65, Preserve 195/195 (blocked 54/65 at T = 20°), 0.8B blocked 62/65 |
| 3h | A's structured relations can be extracted automatically from detection boxes (an automatic version of RQ3) | The 4B's boxes + A's corridor rule agree with the oracle relations 104/104 (blocked 13/13, false blocks on clear rows 0/91, held-out set 48/48); shifting the boxes or deleting the obstacle's box makes the extraction fail as expected; 0.8B 89/104, all errors are missed boxes | Pre-registered (§17 M1), verdict "can replace the oracle relations (on A's scenes)"; simple scenes (true objects ≥ 81.5 px apart). Sampled with 5 seeds on 12-07 (§19): 4B 520/520, 0.8B 479/520 |
| 3i | Another family (Gemma-4-E2B): listing objects does not induce mislabels; the colour words are all right, and execution is limited by box precision | Obstacle labels, o3 13/13 vs §13 13/13 (p = 1); c4 blocked execution 9/13 (scan planner), centre planner 13/13; box-to-true-object distance median 10.5 px | Pre-registered (§21): main verdict "not replicated" (note: the effect may be specific to Qwen3.5-4B); practical verdict "partial"; one small model stands for a family; the box coordinate convention was chosen by the smoke test with a fixed rule |
| 3j | Two other wordings: c4 execution is robust to wording; "listing objects induces mislabels" has a consistent direction, but its size depends on the wording | c4 blocked execution: 4B 13/13 under both new wordings, 0.8B 12/13 under both (its failure under all three wordings is scene_09, with the box 23–26 px off); obstacle labels, o3 vs listing objects: wording 1 13/13 vs 10/13 (p = 0.25), wording 2 13/13 vs 5/13 (p = 0.008); the three wordings together 39/39 vs 19/39, all 20 discordant pairs in the same direction | Pre-registered (§22): main verdict "partial" (replicated under one new wording); all four practical verdicts "can execute"; the two new wordings were written by me, not sampled at random; under wording 1's c4 the 4B fails one irrelevant item: the objects were called "... table" and the pipeline ignored them as the tabletop |

## 2. Conclusion 1: CWM propagates motion by image adjacency, not by 3D contact
- **Method**: hold A and B's 2D relation in the image fixed and change only B's depth (same depth, 1.5 m and 4 m behind, 1.5 m and 2.5 m in front). Then push A away from B and see whether B is dragged along. Physically, B should never move.
- **Results**:
  - With contours about 4 px apart, B is dragged at all five depths: 6/6, 6/6, 5/6, 6/6, 4/6, moving about as far as A (coupling 0.94–1.01).
  - The apparent weakening at 2.5 m in front in round 1 disappears in round 2 once the contour distance is matched, so it came from the 2D distance, not the depth.
  - The grouping radius is about 50 px (about 3 patches). B placed farther away in the image is mostly not carried along.
  - Among the layouts counted as "follows" at 18–56 px, some are smears (coupling > 1.5: 2/6 at 18 px, 3/6 at 35 px, 1/6 at 56 px), not rigid drag (added on 12-06 while making the presentation GIFs).
  - At about 56 px, B is also "pushed at a distance" when A is pushed, including B 4 m behind (6/6); physically none of them can be touched (ground truth 0/30).
- **The information is there; the model does not use it**:
  - Depth cues in a single frame are strong: B at 1.5 m and 4 m behind touches the ground 2–4 patches higher than A.
  - On the same renders (with an arrow on the question image showing the push direction), Qwen3.5-4B tells whether B is in front of or behind A 98–100% correctly in cells with different depths (`vlm_qa/FINDINGS.md` §3).
- **The CausalCascade case study agrees**:
  - On the first frames re-rendered by teammate B, 3 objects that touch in the image but are 4.0–5.3 m apart in 3D are dragged along whether pushed forward or backward (12-06 correction: this previously said "4 objects ≥ 1.5 m apart", but the platform's pillar supports the pushed block and actually touches it; only their origins are 3.2 m apart);
  - of the 20 objects separated in the image, only 2–3 moved.
- **Answer to the 10-29 plan's main question**: at least for CWM, an action-conditioned world model, "what moves along" is decided by the image layout, not by the 3D physical state.
- **Methodological by-product**: the rule that decides "did it move" changes the conclusion.
  - The pixel-difference rule counts CWM's blur and fading as "moved": 13% false positives in the background control, against 0% for the optical-flow rule.
  - If the main experiment (owned by teammate B) uses pixel differences as its motion metric, it needs the same control.
- **What we cannot claim**:
  - Novelty for "CWM merges adjacent objects" itself: this has been reported before. Our contribution is to show quantitatively, in a design that fixes the 2D layout and changes only depth, that depth has no effect at all.
  - The conclusion covers one checkpoint, one scene and one camera.

## 3. Conclusion 2: VLM planners — the bottleneck is constructing the implicit path; reasoning repairs the choice but not the execution
- **Single pass is near chance**:
  - Share of correct choices in blocked: Qwen3.5-0.8B 62%, Qwen3.5-4B 54%, Gemma-4-E2B 46%. Chance is 50%.
  - When outputting a full action {object, direction}, only 3/13 to 6/13 of blocked actions are legal.
- **Decomposition (Qwen3.5-4B)**:

  | Step | Result |
  |---|---|
  | Rule: if blocked, switch | Yes. 13/13 when told in text which path is blocked |
  | Sees an obstacle on a drawn line | Yes. 12/13, false alarms 0/91 |
  | Constructs this line in the image itself | No. For all 13 blocked paths it answers "nothing on the line" |
  | Chooses directly from the image | No. 7/13, near chance |
  | Reasons first, constructs the path in text, then chooses | Yes. blocked 12/13, irrelevant switches only 4/13; replicated with only the seed changed: 12/13, 2/13 (§18) |

- **What happens in the reasoning**: of the 13 blocked items, 8 state explicitly that "the original ball's path is blocked by the gray cylinder", and some also estimate pixel coordinates and check whether the obstacle lies on the connecting line. The only failure, scene_10_ball, saw the obstacle but put it on the wrong path.
- **Execution**:
  - Pushing straight along one of the 8 directions the 4B itself names, 0/13 blocked pushes hit the red ball first.
  - Conclusion 3 shows this is not specific to the 4B: with 8 directions, success in blocked scenes is impossible.
  - With the right object and the direction computed geometrically, 12/13 hit the red ball first.
- **Numeric angle (§12, pre-registered, 12-05)**: the output changed from 8 directions to a numeric angle; everything else as in §11.
  - Blocked execution success 2/13, verdict "reasoning does not repair execution" (rule: ≤ 3/13). 25 of 26 items used up the 4096 tokens and were cut off, so this holds only for this budget.
  - **Budget doubled on 12-07 (§23, pre-registered)**: the 13 blocked items continue §12's own reasoning up to 8192 tokens, so the two runs differ only in budget. Execution 1/13, verdict "with the budget doubled, reasoning still does not repair execution" (paired with 4096, 1 vs 2, p = 1). 12/13 items had still not finished at 8192; in 10/13 items the angle changed (median 10°), but execution did not improve; alternate chosen 8/13. About 21 minutes per item.
  - Reasoning does make the angle more accurate: relative to "the chosen ball aimed at the red ball's centre", the median error is 6°, against 44° for direct answers (p = 0.005).
  - But the choice got worse: blocked picks the alternate only 7/13 (§11: 12/13). Reading the reasoning post hoc: the budget was used up estimating coordinates and going back and forth over angle conventions; some items checked the obstacle but treated the route as a line with no width, or misestimated coordinates, and concluded "not blocked".
  - The object coordinates written in the reasoning are accurate in Qwen's own 0–1000 frame (median x error about 6 px), but y is sometimes in pixels and sometimes in 0–1000: the coordinate frames are mixed (post hoc analysis).
- **Cost**: with reasoning, about 15 minutes and over four thousand tokens per item (MacBook Air); without reasoning, a few seconds per item.

## 4. Conclusion 3: A's blocked items demand about twice the execution precision of the factual original ball
- **Method**: for both candidates in each variant, scan all straight pushes in 0.05° steps (straight-line disc model; only real contact counts).
- **Definition of success**: the candidate hits the red ball first, and the red ball's outgoing direction is within T of the goal direction.
- **Results**: width (degrees) of the largest contiguous interval of successful pushes, T = 30°:

  | Candidate | Median over 13 families | Range |
  |---|---|---|
  | factual original ball | 9.9 | 9.2–15.3 |
  | factual alternate ball | 5.5 | 4.0–6.0 |
  | blocked alternate ball (the only legal one) | 4.9 | 1.6–5.8 |
  | blocked original ball | 0 | In 13/13 families no straight push hits the red ball first (A's blocked design holds) |

  - In 13/13 families the alternate's window is narrower than the original's, about half.
  - With half the width on each side of the interval's centre, blocked items require aiming precision of about ±1–3°.
- **Rigid-body re-check (12-07, DESIGN §20, pre-registered; `vlm_qa/results/1207/bullet/RESULTS_BULLET.md`)**:
  - The scan was redone in A's 52 `.blend` files with Blender's Bullet and A's physical parameters, 87,752 pushes in total.
  - With A's parameters at speed 8 (T = 30°): factual original ball 13.3° (12.3–19.7°), factual alternate 7.2°, blocked alternate **5.7° (1.4–7.7°)**.
  - All four pre-registered claims hold: blocked alternate window ≤ 8°; in factual the alternate's window is narrower than the original's in 13/13 families (median ratio 0.43); 8 directions 0/13; in blocked the original ball can hit the red ball first in 0/13 families.
  - Pipeline check: with all friction set to 0, the median window difference between Bullet and the disc model is 0.2°, and aiming at the centre of the disc window succeeds 39/39.
  - The widening comes from collision-induced throw (the billiards term): friction between the balls drags the red ball toward the push direction, with a median difference of 8.2° from the disc model for the same push; in an oblique hit this pulls the red ball back toward the target direction. The windows are concentric with the disc windows, and aiming at the centre of the disc window succeeds 13/13 under Bullet.
  - All four claims also hold at speeds 4 and 12. At speed 4, in 3 puck families the puck stops before touching anything (the push is too slow; not an aiming problem).
  - The 218 pushes the planners actually gave succeed or fail under Bullet exactly as under the disc model (A's parameters, speed 8).
- **Ceiling of discrete directions**:
  - Whatever the direction tolerance, none of the 8 directions makes the alternate hit the red ball first: 0/13 in both blocked and factual.
  - Number of families in which at least one direction succeeds for the blocked alternate:

  | T | 8 directions (one per 45°) | 16 directions | 32 directions | 72 directions (5°) | 360 directions (1°) |
  |---|---|---|---|---|---|
  | 20° | 0/13 | 0/13 | 0/13 | 8/13 | 13/13 |
  | 30° | 0/13 | 1/13 | 1/13 | 11/13 | 13/13 |
  | 45° | 0/13 | 1/13 | 3/13 | 13/13 | 13/13 |

- **Two extreme families**:
  - scene_08/08_ball: the red ball's direction is at least 13° off; at T = 20° the window is only 0.65°.
  - scene_09/09_ball: at least 2.8° off; at T = 20° the window is 1.3°.
- **Implications**:
  - A planner must output a numeric direction accurate to a few degrees. Words like "up-right", or any discrete set of ≤ 32 directions, are not enough.
  - In the main experiment, part of the drop in blocked success may come simply from the alternate being harder to aim, not from failing to switch (§5.2).
- **How far the 4B gets (12-05, §12–§16 pre-registered)**: success defined as above, T = 30°.

  | Planner | Blocked: right choice | Blocked: execution success |
  |---|---|---|
  | 4B reasoning, 8 directions (§11; also 12/13 with a new seed in §18) | 12/13 | 0/13 |
  | 4B reasoning, numeric angle (§12) | 7/13 | 2/13 |
  | same, budget doubled to 8192 (§23, continuing the same reasoning) | 8/13 | 1/13 |
  | 4B detection only (prompt lists objects), code plans (§13) | 4/13 | 4/13 |
  | Same, with all labels corrected (post hoc diagnosis, oracle identities) | 11/13 | 11/13 |
  | 4B detection only (neutral prompt), colour words mapped by a fixed table, code plans (§14) | 13/13 | 13/13 |
  | 4B detection only (prompt gives colour words, no object list), original words only, code plans (§15) | 13/13 | 13/13 |
  | 0.8B detection only (prompt gives 4 colour words incl. gray), original words only, code plans (§16) | 13/13 | 12/13 |
  | Code plans with true positions (ceiling) | 13/13 | 13/13 |

  - This table covers blocked only. With all four variants (§17), the same pipeline (4B, no object list) pushes the original ball in factual, irrelevant and visual_change 39/39 and executes 39/39; the 0.8B gets 39/39 and 38/39.
  - The 4B's boxes are within a median of 1.1 px of the true objects (max 4.4 px). Blocked items require aiming within ±1–3°, which at a distance of 400–600 px is about ±7–30 px, far wider than the box error.
  - §13 fails on identity: in blocked, the obstacle is labelled right in only 4/13. Of the rest, 2 items miss it, 5 call it one of the prompt's colours, and in 2 every box is called "red ball". Without the object list in the prompt, the obstacle is called "gray" 13/13 (§14); likewise with only red, cyan and orange and no object list (§15). The 0.8B differs: given only these three words, it calls every obstacle red or cyan; only with gray in the vocabulary does it get them all right (§16). The 0.8B's only execution failure (scene_09) is a red-ball box 25.9 px off.
  - Reasoning (§12) fails in two places: the budget is used up on coordinate estimates and angle conventions; and the path check goes wrong, e.g. treating the route as a line with no width.
  - Summary figure: `vlm_qa/results/1205/blocked_choice_vs_exec_s15.png` (includes §15). The seven-row `blocked_choice_vs_exec.png` goes up to §14, and the older version in `vlm_qa/results/1204/` up to §13.
  - Prompt comparison figure: `vlm_qa/results/1205/detect_vocab/prompt_labels.png`.
  - Two-model comparison figure: `vlm_qa/results/1205/detect_xmodel/prompt_labels_xmodel.png`.

## 5. Contributions to the paper
### 5.1 A unified explanation
| | Objects and attributes | Relations between objects (contact / path) | Substitute used on failure | After making it explicit |
|---|---|---|---|---|
| CWM | Strong single-frame depth cues (ground contact differs by 2–4 patches) | Not by 3D contact but by image adjacency (within about 50 px) | Image adjacency | No interface for making it explicit |
| VLM, single pass | Front/behind 98–100%; obstacle on a drawn line 12/13 | Cannot construct the implicit path (0/13) | Colour preference (cyan in 23/26) | Chooses right with a drawn line or with reasoning (12/13) |
| VLM, after reasoning | Same | Constructs the path in text | Gets worse when the output format changes (7/13 with numeric angles) | Execution 0/13 with 8 directions; 2/13 with numeric angles |
| VLM detection only, code plans | Localisation about 1 px; identities also right when the prompt does not list objects (obstacle "gray" 13/13) | Computed by code; relations extracted automatically from the boxes match the oracle 104/104 (§17) | With an object-listing prompt, calls the obstacle one of the listed colours (identity binding error); the 0.8B also forces a listed colour when the vocabulary lacks the obstacle's colour | 4/13 with the list; 13/13 without it, and no synonym table needed when colour words are given; 0.8B 12/13 with a vocabulary incl. gray; four variants 52/52 (§17) |

In one sentence: **the difficulty is not "seeing" but "computing the physical relations between objects", and then executing precisely.** For VLMs, the bottleneck of precise execution is not perception either: localisation is about 1 px, and identities are right when the prompt does not induce errors. The bottleneck is doing geometry in language. Identity errors are prompt-induced: on the 4B by listing objects; on the smaller 0.8B, a vocabulary missing the obstacle's colour induces them too (§15, §16). GF's selling point is implicit planning plus continuous execution, so these two links are exactly what the main experiment should test.

### 5.2 Concrete recommendations for the main experiment (GF on A's scenes)
These need no further runs from D; they directly affect how the main table is defined.
1. **Report "choice" and "execution" separately.**
   - Choice: is the first candidate to start moving a legal one? Look only at the initial motion, not at where the red ball ends up.
   - Execution: whether the red ball is touched first, and the error in the red ball's direction.
   - Reason: a reasoning VLM can choose right and still fail to execute. A single combined success rate mixes the two failures.
2. **Control the execution difficulty of blocked.**
   - The alternate's success window is half the original ball's in 13/13 families.
   - When comparing factual with blocked, at least report "GF's execution success when it initiates with the alternate in factual" as a reference, or use the geometric window width as a covariate. Otherwise the drop in blocked cannot all be attributed to "not switching".
3. **Angle tolerance.**
   - With T ≥ 30°, every family has a straight-line solution.
   - scene_08/08_ball has a minimum of 13°, scene_09/09_ball 2.8°. At T = 20°, these two families' windows are under 1.5°.
   - We recommend a tolerance of 30°, or reporting these two families separately.
4. **Readout.**
   - Whether an action is "legal" cannot be judged only by whether its direction is within 45°. Our own I-act turned 0/13 execution into 12/13 that way.
   - Decide "did it move" with optical flow plus a background control. The pixel-difference rule gives 13% false positives.

### 5.3 Reference baselines (reference rows for the main table, alongside GF's numbers)
| Baseline | Blocked: right object | Blocked: execution success (hits the red ball first, red-ball direction within 30°) | 39 non-blocked items: pushes the original ball (Preserve) | Non-blocked: execution success |
|---|---|---|---|---|
| VLM chooses directly from the image (≤ 4B), 8 directions | 46–62% (chance) | 0/13 (4B); 3/13 to 6/13 of actions are "legal" only within the 45° tolerance | — | — |
| VLM reasons, then chooses (4B, thinking), 8 directions | 12/13; new seed 12/13 | 0/13 (none of the 8 directions can succeed) | Irrelevant only: 9/13; new seed 11/13 | — |
| VLM reasons, then gives a numeric angle (4B, §12) | 7/13 | 2/13 | — | — |
| same, budget doubled to 8192 (§23) | 8/13 | 1/13 | — | — |
| VLM detection + code geometry (4B, §13: prompt lists objects) | 4/13 | 4/13; 11/13 with all labels right (post hoc diagnosis) | — | — |
| VLM detection + colour-word mapping + code geometry (4B, §14: neutral prompt) | 13/13 | 13/13 | — | — |
| VLM detection + code geometry (4B, §15 / §17: prompt gives colour words, no object list, no synonym table) | 13/13 | 13/13 | **39/39** | **39/39** |
| VLM detection + code geometry (0.8B, §16 / §17: prompt gives colour words incl. gray) | 13/13 | 12/13 | 39/39 | 38/39 |
| Code geometry + true positions (ceiling) | 13/13 | 13/13 | 39/39 | 39/39 |

"—" means the row was not run on all four variants. Thinking was run only on blocked and irrelevant (in irrelevant, 4/13 switched to the alternate). For visual_change, the prompt gives colour words matching that variant's colours (c4v: pink, purple, orange, gray).

- If GF chooses right in blocked, it does something single-pass VLMs cannot.
- If it also executes accurately, it does something VLMs that "plan in language" cannot.
- But the modular pipeline (VLM detection + code geometry) already reaches 13/13 in blocked and keeps and aims the original ball in the other three variants (39/39, §17). It needs only the colours of all objects in the scene written into the prompt, with no synonym table (§15; the 0.8B also gets 12/13 and 38/39, §16, §17). Judged only on "right choice + accurate push", none of A's four variants is hard for "perception + explicit geometry". GF's value has to lie in what the modular pipeline lacks: no hand-written geometry code or colour prior for the scene, and the generation of real dynamics.
- Note: these numbers are all scored with the straight-line disc model, while GF's come from videos, so the two are not the same kind of scoring. Comparisons must use the same success definition (hits the red ball first, direction tolerance 30°).
- Background: the GF paper reports 89.3% initiator accuracy on its own 22 scenes. The scenes differ, so this is background only, not a comparison.

### 5.4 A testable mechanism hypothesis
- CWM shows that a world model learnt from video can decide "what moves along" entirely by image adjacency.
- GF's errors in the main experiment can be classified against this hypothesis: do they concentrate on objects that touch in the image but are apart in 3D?
- The depth2d renders and GF inputs are ready (`cwm_d/depth2d/results/1203/renders/`). Running them is optional and does not affect the conclusions above.

## 6. Done, remaining, optional
- **Done, independent of others**: all numbers and figures for conclusions 1–3.
- **One pre-registered validity condition remains**: the depth2d human baseline.
  - 3 people, about 10 minutes each, 54 images; the materials are in `cwm_d/depth2d/results/1203/human_baseline/`.
  - The pre-registration (depth2d DESIGN §7) says "3 people from the group". People outside the group would also do (not knowing the hypothesis is even cleaner), but the report must note this deviation.
  - Once it is done, conclusion 1 loses "provisional".
- **Optional extensions**: they only put GF into the same table and do not change the conclusions above.
  - GF on depth2d: P2, 54 videos in total.
  - GF in direct-force mode on the VLM-chosen actions: `vlm_qa/handoff_1204_fp/`, at least 13 videos.
- **Done on 12-05**: numeric angle (§12), detection + code geometry (§13), neutral detection prompt (§14), colour-word prompts (§15), a second model (§16), all four variants and automatic relation extraction (§17); see conclusion 3.
- **Done on 12-07 (P1 hardening, two P2 items)**: Bullet rigid-body re-check (§20), 5 sampling seeds (§19), another family, Gemma-4-E2B (§21), the detection prompts in two other wordings (§22); see conclusion 3 and 3i, 3j. Thinking budget 4096 → 8192 (§23); see 3b.
- **What next**: the gap checklist, ordered by what the paper needs, is in `D_DELIVERY_PLAN.md` (D's planning document, kept locally; P0 required, P1 strengthening, P2 optional, U needs D or teammates). Experiments not on the checklist are not run.

## 7. Limitations
- **Models**:
  - only open VLMs of ≤ 4B; frontier models may differ;
  - CWM has one checkpoint, a one-step (150 ms) predictor, so long horizons cannot be tested.
- **Samples**:
  - VLM study 1 has 13 families, of which only 10 are independent layouts;
  - CWM has 6 layouts per cell, one scene and one camera.
- **Reasoning check**: two sampling seeds (§11, §18), one sample per item per seed; only sampling variation was tested, not wording or budget; items forced to stop: 19/26 and 16/26; the reasoning texts were classified non-blind, and only §11's were read.
- **Geometry**: the straight-line disc model ignores friction, rotation and the table edge. Re-checked on 12-07 under A's Bullet settings (§4): the windows are slightly wider, all four claims hold, and the planners' pushes succeed or fail as before. A's physical parameters were set for rendering, not measured; the "physics" in GF's videos need not be this one.
- **Action format**: I-act offered only 8 directions; the numeric-angle version (§12) also reaches only 2/13 under a 4096-token budget, and 1/13 when the same reasoning is continued to 8192 (§23), with 12/13 still unfinished, so how reasoning that actually finishes would do is still untested. §12's choice (7/13) did not replicate §11 (12/13), and is only 8/13 at 8192, showing that reasoning's improvement of the choice depends on the output format. §11 replicated in the original format with a new seed (§18), so this drop cannot be put down to a lucky §11; but §12 itself has only one seed.
- **Detection prompts**:
  - §13–§17 compared five detection prompts in total (plus c4v, written for visual_change's colours), one wording each. On 12-07 I wrote two other wordings each for listing objects, o3 and c4 (§22): c4 execution is robust under all three wordings; "listing objects induces mislabels" is significant under two of the three wordings. The new wordings were written by me, not sampled at random. The models are Qwen3.5's 4B and 0.8B, plus Gemma-4-E2B from another family, added on 12-07 (§21); each family has only one or two small models.
  - §15's mechanism conclusion (listing objects is the cause, not colour words) holds only on the 4B; it did not replicate on the 0.8B (§16) or on Gemma-4-E2B (§21); on the 4B, the size of the effect depends on the wording (§22: 8 vs 0 under one new wording, 3 vs 0 and not significant under the other).
  - "Colour words + code geometry" depends on box precision: with Gemma's boxes about 10 px off, the scan planner gets only 9/13.
  - §14's 13/13 depends on the broad tier of the colour synonym table (pink, blue, yellow, brown). The table was fixed before the run from the rendered colours, but with a table that accepts only the original words or near-synonyms, the result is 4/13. Once §15 gives colour words in the prompt, the table is no longer needed.
  - §15 separates "listing objects" from "colour words", but "listing objects" is a prompt style (object nouns, definite articles, "any other objects"), and which component matters cannot be separated.
  - §15's three prompts all hit the ceiling and cannot be ranked.
  - Sampling: §13–§17 all use one greedy sample per item. §17's modular baseline (c4, c4v) was re-checked on 12-07 with 5 seeds under the sampling recommended on the model card (§19), and nothing changed for the 4B; the other prompts were not re-run with other seeds.
- **Post hoc diagnoses**: §12's coordinate analysis, §13's "11/13 when all labels are right" and §14's match between colour words and rendered colours were all written after reading the results and do not enter the verdicts; the §13 one uses oracle identities.
- **Relation extraction (§17)**: validated only on A's scenes, with 3–4 objects per image, the closest two true objects 81.5 px apart and a plain background; more crowded scenes were not tested. The 0.8B's extraction (89/104) is limited by missed boxes.
- **The VLM part of depth2d**: under the pre-registration it can only be judged "uncertain"; it is not used as a conclusion, and only the accuracy on the depth questions is cited.

## 8. Paragraphs for the paper (supplementary experiments section, short version; the full English draft is `D_PAPER_SECTION.md`)
To understand where the difficulty of GF's problem lies, we ran four groups of supplementary experiments besides the video model.

(0) **On the same input, do CWM and GF complete motion the same way? (case study)**
- Both models get the same first frame and push the same object in the same direction, on the group's 35 CausalCascade inputs (4 scenes); CWM uses a 2-patch displacement prompt and predicts the frame 150 ms later.
- Both models move the pushed object (CWM 35/35, GF 32/35).
- On the non-pushed objects, the two models' overall agreement looks moderate (κ about 0.5), but all objects that both move are in a single scene, l_turn; within scenes, κ ≤ 0.42.
- CWM's propagation follows the image: on the re-rendered first frames, 3 objects that touch in the image but are 4.0–5.3 m apart in 3D are dragged along whether pushed forward or backward.
- The judging method changes the conclusion: the pixel rule counts CWM's blur as motion (13% false positives in the background control, 0% with optical flow), and GF's annotations use exactly that pixel rule.
- Edits: CWM cannot see mass edits (the first frames before and after differ only by render noise); GF's changes are no larger than those between pairs that describe the same physical situation with the mass written differently (whole-clip outcome changed: 6/10 vs 6/19, post hoc check).
- This is a case study: the 14 factual inputs have only 4 distinct first frames, and GF has one seed.

(1) **Does a world model propagate motion by 3D contact?**
- We rendered 138 minimal-pair layouts in Blender: the two objects' relative position in the image is controlled, and only their depth difference changes (0–4 m).
- We then used the counterfactual world model CWM to predict the consequences of pushing one of them.
- Whatever the depth difference, objects that touch in the image are moved as one (coupling 0.94–1.01); this "grouping" extends to about 3 patches.
- Depth cues in a single frame are strong: on the same images, a VLM judges front and behind 98–100% correctly. CWM thus substitutes image adjacency for 3D contact.

(2) **Can a planner detect from the first frame that the original path is blocked?**
- On A's 52 counterfactual scenes, three open VLMs answering directly choose correctly in 46–62% of blocked scenes, no better than chance.
- A decomposition on Qwen3.5-4B shows that:
  - it knows "if blocked, switch" (13/13 when told in text);
  - it recognises an obstacle on a drawn straight line (12/13, false alarms 0/91);
  - but it does not construct this implicit path itself (0/13).
- Allowed to reason first, it switches to the alternate ball in 12/13 blocked scenes under each of two independent sampling seeds (pooled 24/26, 95% Wilson interval 76–98%), and only in 4/13 and 2/13 of the scenes with an irrelevant obstacle.

(3) **How precise must execution be once the right object is chosen?**
- Geometric analysis shows that the only legal pushes in blocked scenes fall in a direction window 1.6–5.8° wide, about half the original path's window. Re-checked under A's Bullet rigid-body settings, the windows are slightly wider (1.4–7.7°), and these conclusions all hold.
- So verbal actions in 8 directions (one per 45°) cannot succeed in these scenes, and indeed none of the reasoning VLM's actions hits the target first (0/13).
- When the 4B gives a numeric angle directly after reasoning, only 2/13 succeed in blocked scenes as well; continuing the same reasoning with the budget raised from 4096 to 8192 tokens still gives only 1/13, and in 12/13 items the reasoning still has not finished.
- When it only outputs object boxes and geometry code plans, the box localisation error is about 1 px. When the detection prompt lists the scene's objects, the obstacle is often labelled as one of the listed colours or missed, and only 4/13 succeed. Without the object list, with only the allowed colour words in the prompt, the obstacle is always labelled gray and all three balls get the task's names: 13/13 succeed, with no synonym table. Even when gray is not among the allowed words, the obstacle is always labelled right (13/13, against 4/13 with the object list, paired p = 0.004). The smaller Qwen3.5-0.8B differs: without gray among the allowed words, it assigns every obstacle to a listed colour; only with gray in the vocabulary does it label them all right, executing 12/13. Gemma-4-E2B, from another family, also labels the obstacle right when the objects are listed, so the mislabelling induced by listing objects occurs only on Qwen3.5-4B; its colour words are all right, but its box error is about 10 px (4B about 1 px), and only 9/13 blocked scenes succeed. With two other wordings of the prompt, giving colour words without listing objects still gives 13/13 (0.8B 12/13); the mislabelling induced by listing objects replicates under one new wording (8 vs 0), and under the other affects only 3 families, not significantly.
- With all four variants, this pipeline keeps the original ball in every non-blocked scene (39/39) and executes all of them. Using only the 4B's detection boxes and A's corridor rule, the automatically computed "is the path clear, and what blocks it" agrees with all 104 rows of the oracle relation table (held-out set 48/48). Re-run with 5 random seeds under the sampling recommended on the model card, the blocked scenes succeed 65/65, and the other results are all unchanged.

Groups (1)–(3) point to one conclusion: the difficulty is not "seeing" but "computing the physical relations between objects", and the precise execution that follows. For VLMs, the bottleneck of precise execution is not perception either, but doing geometry in language. Identity errors are prompt-induced: on the 4B by listing objects; on the 0.8B also by a vocabulary that lacks the obstacle's colour. With a vocabulary that covers all objects in the scene and no object list, both models label correctly. This agrees with existing reports of prompt-induced hallucination and forced choice (Chen et al., 2024; Miyai et al., 2025; Rudman et al., 2026). Accordingly, in the main experiment we report "choice" and "execution" separately and control for the execution difficulty of blocked scenes.

## 9. Figures
| Figure | File | Use |
|---|---|---|
| CWM: coupling for B at different depths at the same contour distance; B 1.5 m behind as a function of distance | `cwm_d/depth2d/results/1205/fig_cwm_drag.png` (paper version, code `cwm_d/depth2d/code/fig_cwm_drag.py`; internal version `cwm_d/depth2d/results/1203/r2/cwm/coupling_r2.png`) | Main figure for conclusion 1 |
| CWM: share of layouts in which B follows, per round-1 condition | `cwm_d/depth2d/results/1203/cwm/p_B_follows_by_cell.png` | Conclusion 1 |
| CWM example panels | `cwm_d/depth2d/results/1203/cwm/examples_a-1_domino.png` | Conclusion 1, an intuitive picture for readers |
| Cross-model case-study table (Table Y) | `D_PAPER_SECTION.md` X.1; numbers from `cwm_d/results/1203/cross_model/SUMMARY.md`, `CHECKS.md` and `cwm_d/results/1206/cross_model_nuisance/NUISANCE.md` | 1b |
| CWM diagnostic figure on the l_turn factual scene (input, background control, forward push, backward push, and changed pixels) | `cwm_d/results/1203/cross_model/diag/l_turn_domino_obstacle_course__factual.png` | 1b; diagnostic, with debug-style titles; redraw before it goes into the paper |
| Share of alternate choices per condition for the VLMs | `vlm_qa/results/1204/s1_choice_by_variant.png` | Conclusion 2 |
| 4B with and without thinking | `vlm_qa/results/1204/s1_think_vs_nothink.png` | Conclusion 2 |
| Execution precision tables | `vlm_qa/results/1204/action_precision/SUMMARY.md` §1–3 | Conclusion 3 |
| The legal pushes in blocked scenes are narrow: window widths of the original and alternate balls in 13 families; ceilings for N directions | `vlm_qa/results/1205/precision_windows.png` (code `vlm_qa/code/fig_precision.py`) | Main figure for conclusion 3 |
| The 4B's eight planning settings: right choice vs execution success | `vlm_qa/results/1205/blocked_choice_vs_exec_s15.png` (the seven-row `blocked_choice_vs_exec.png` goes up to §14; the older version in `vlm_qa/results/1204/` up to §13) | Conclusions 2 and 3; caption in `vlm_qa/FINDINGS.md` §6, Fig. 4 |
| How the detection prompt is written: obstacle labels, ball names, execution | `vlm_qa/results/1205/detect_vocab/prompt_labels.png` | Conclusion 3 (methodological caution); caption in `vlm_qa/FINDINGS.md` §6, Fig. 5 |
| The same detection prompts on the 4B and the 0.8B | `vlm_qa/results/1205/detect_xmodel/prompt_labels_xmodel.png` | Conclusion 3 (scope of the methodological caution); caption in `vlm_qa/FINDINGS.md` §6, Fig. 6 |
