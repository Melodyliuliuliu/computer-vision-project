# Draft: supplementary analyses section (Member D) — English, for the paper

Status: first draft, 2026-12-05. On 2026-12-06:
- added X.1, the cross-model case study (CWM vs Goal Force on the same CausalCascade inputs);
- made the opening independent of which plan version frames the paper;
- renumbered the later subsections;
- added the pre-registered replication of the reasoning result with a second sampling seed (DESIGN §18) to X.3, Table X and the limitations.

On 2026-12-07:
- added the pre-registered Bullet rigid-body check of the aiming windows (DESIGN §20) to X.4, Table X, Fig. C and the limitations;
- added the pre-registered five-seed sampling check of the detection pipeline (DESIGN §19) to X.4, Table X and the limitations.
- added the pre-registered cross-family check with Gemma-4-E2B (DESIGN §21) to X.4, Table X and the limitations;
- added the pre-registered check with two further wordings of the detection prompts (DESIGN §22) to X.4, Table X and the limitations;
- added the pre-registered doubling of the thinking budget for the numeric-angle run (DESIGN §23) to X.3, X.4, Table X and the limitations.

A short version is `D_CONCLUSIONS.md` §8. DESIGN §17 numbers (Preserve, automatic relation extraction) were filled in on 2026-12-05 after its pre-registered analysis. Every number traces to a results file listed in `D_CONCLUSIONS.md`; X.1 traces to `cwm_d/results/1203/cross_model/` and `cwm_d/results/1206/cross_model_nuisance/`. X.2–X.4 are pre-registered unless marked post hoc. X.1 is an exploratory case study, and its comparison with physically identical inputs is post hoc.

---

## X. Where does the difficulty lie? Supplementary analyses

The main experiments ask whether Goal Force uses the physical structure of a scene (3D positions, contact, whether a path is clear) when it predicts the effect of a push or chooses what to push, or whether it relies on image-level shortcuts. To locate where this is hard, we probe two model classes that are easier to control than Goal Force, plus the geometry of our own scenes:
- a counterfactual world model (CWM): first on the same CausalCascade inputs as Goal Force (X.1), then in a controlled test that separates 2D adjacency from 3D contact (X.2);
- small open vision-language models (VLMs) used as planners on our blocked-path scenes (X.3–X.4).

X.1 reuses the team's Goal Force annotations; no other analysis here needs Goal Force videos. Hypotheses and decision rules were written down before each run, except where marked.

### X.1 Do CWM and Goal Force complete motion the same way? A case study

**Setup.**
- Both models get the same first frame and the same push: the same object, in the same direction.
- Inputs: the team's 35 Goal Force inputs from four CausalCascade scenes (L-turn dominoes, straight dominoes, ball drop, platform collapse). 14 are factual and 21 are edited counterfactuals.
- Goal Force runs in direct-force mode (force 30, one seed, 81 frames). Its per-object motion comes from the team's annotations, which use a pixel-difference rule on object boxes.
- CWM gets a 2-patch displacement prompt on the pushed object (16 px at 224 px) and predicts the frame 150 ms later in one step.
- The physical reference is each scene's event graph. Unpushed objects are *next* (the next stage of the chain), *later*, or *bystander* (not in the chain).
- We read CWM's output two ways: with the same pixel rule, and with an optical-flow rule (RAFT; mean flow ≥ 1 px and ≥ 20% moving pixels, within the part of the object's box not shared with other boxes).
- Goal Force's latent frames have no physical time scale. We therefore compare early behaviour at the Goal Force frame where the pushed object starts to move.

**Results** (Table Y).
- **Both models move the pushed object.** CWM does so by construction (35/35). Goal Force moves it in 32/35 videos, with a median cosine of 0.92 between motion and force direction.
- **The overall agreement comes from one scene.**
  - On unpushed objects, per-object agreement between the models looks moderate: Cohen's κ is 0.56 with the pixel rule and 0.51 with flow.
  - But all 21 objects that both models move (flow) are in the L-turn scene. In the ball-drop and platform scenes, only 1 of 98 unpushed objects moves early in either model.
  - Within a scene, κ is at most 0.42.
  - The overall κ therefore reflects differences between scenes, not object-level agreement.
- **CWM's propagation follows the image.**
  - With the flow readout, CWM moves only three unpushed objects in the factual frames. All three are in the L-turn scene and within 50 px of the push point. One is a later-stage domino that touches the pushed domino in the image but stands behind it in 3D.
  - On re-rendered first frames of the same scenes (objects at rest), the effect is clear. Three objects touch the pushed object in the image but stand 4.0–5.3 m from it in 3D. All three are dragged along when the push is reversed as well as forward. Among 20 image-separated objects, 2 move in each direction.
  - In the original frames the effect is weaker: 1 of 4 such objects moves in each direction.
  - Distances are between object origins. We exclude the platform's pillar: its origin is 3.2 m from the pushed block, but it supports that block.
  - Being dragged along by a push *away* from it is not physical. CWM groups image-adjacent objects. This motivated the controlled test in X.2.
- **The readout changes the conclusion.**
  - The pixel rule counts CWM's blur and fading as motion.
  - In a control that displaces only background patches, the pixel rule flags 27/204 unpushed objects (13%), and the flow rule 0/204.
  - Under the 2-patch push, the pixel rule flags 88/204 (43%), and the flow rule 24/204 (12%).
  - Goal Force's annotations use the same pixel rule. At the pushed object's onset, Goal Force "moves" four later-stage or bystander objects. Three of them have boxes that overlap the pushed object's box.
  - Part of Goal Force's early motion may therefore be the pushed object's own motion leaking into neighbouring boxes. We could not check this without the videos.
- **Long horizon (Goal Force only).**
  - Over the whole video, the chain completes in the L-turn scene: 6/6 next-stage and 15/15 later-stage objects move.
  - It mostly completes in the straight scene: 8/10 next-stage blocks.
  - It fails in the platform scene: 0/6 pillars.
  - In the ball-drop scene, 3/36 blocks move; in the ground truth, too, only a few upper blocks move.
  - CWM predicts a single step and cannot be compared here.
- **Edits.**
  - *CWM.* A mass edit changes the first frame only by render noise: a mean absolute difference of 1.4–2.2 on a 0–255 scale, spread over the whole image. A single-frame model therefore cannot see it. CWM's prediction changes no object's state in 0/10 mass pairs. Geometry edits (delete, move, scale) change at least one unpushed object's state in 4/11 pairs.
  - *Goal Force.* Geometry edits change its motion curves (mean absolute difference 0.001–0.21 per pair) but never which objects eventually move (0/11 pairs). Mass edits change the final outcome in 6/10 pairs.
  - *Comparison with physically identical inputs (post hoc).*
    - 19 pairs of generations describe the same physical scenario: the same first frame and the same force. They differ only in how the unchanged factual mass is written into the control signal.
    - Their motion curves differ by a median of 0.099; for mass edits the median is 0.098.
    - Their final outcome differs in 6/19 pairs.
    - With one seed, Goal Force's response to an edit cannot be separated from this sensitivity. The pairs share first frames and are not independent, so we do not test significance.
  - *Ground truth.* We checked two pairs by hand. Goal Force got a deletion right and a mass edit wrong: after the mass edit the chain should stop at the first block, but Goal Force's per-object outcome did not change.

**Conclusion.**
- Both models move the object they are told to move.
- Beyond that object, CWM's propagation is predicted by 2D adjacency.
- Neither model's response to edits can be shown to follow the physics. CWM cannot see mass edits. Goal Force's changes are no larger than its changes between physically identical inputs.
- This is a case study:
  - the 14 factual inputs contain only 4 distinct first frames (19 among all 35 inputs);
  - CWM is deterministic;
  - Goal Force ran with one seed.

**Table Y. CWM and Goal Force on the same 35 CausalCascade inputs** (case study; 4 distinct factual first frames). "Outcome": for CWM, which unpushed objects move in the predicted frame; for Goal Force, which unpushed objects move by the end of the video.

| Measure | CWM (one step, 150 ms) | Goal Force (81 frames) |
|---|---|---|
| Pushed object moves | 35/35 (imposed by the prompt) | 32/35; median direction cosine 0.92 |
| Unpushed objects moving early, pixel rule | 88/204 (43%) | 48/204 (24%), at the pushed object's onset |
| Unpushed objects moving early, optical flow | 24/204 (12%) | not measured (no videos) |
| Background-only control: pixel rule / flow | 27/204 (13%) / 0/204 | — |
| Next-stage objects that eventually move (factual inputs) | — (one step) | 17/58 |
| Mass edits that change the outcome | 0/10 (frames differ only by render noise) | 6/10; physically identical inputs: 6/19 |
| Geometry edits that change the outcome | 4/11 | 0/11 |

### X.2 Does a learned world model propagate motion through 3D contact?

**Setup.**
- We rendered 138 minimal-pair layouts in two rounds, using the CausalCascade domino scene in Blender.
- Each layout fixes the 2D image relation between two objects A and B and varies only B's depth relative to A: same depth, 1.5 m or 4 m behind, 1.5 m or 2.5 m in front.
- CWM (neuroailab `cwm_dynamics`, 3-frame ViT-B with 8×8 patches; [citation to confirm]) then predicts the effect of pushing A *away* from B. Physically, B should never move.

**Results.**
- When the two contours are about 4 px apart, B is dragged along with A at every depth:
  - same depth 6/6;
  - 1.5 m behind 6/6, 4 m behind 5/6;
  - 1.5 m in front 6/6, 2.5 m in front 4/6.
- B moves by about the same amount as A (coupling 0.94–1.01).
- Round 1 used a 2D-dependence index R = [P(adjacent, different depth) − P(far)] / [P(same depth) − P(far)]. R = 1 means depth has no effect. R was 0.92 (bootstrap 95% CI 0.83–1.00).
- The grouping extends to about 50 px, roughly three CWM patches. With B 1.5 m behind, B follows in 6/6 layouts up to 18 px, in 4/6 at 35 px and in 2/6 at 56 px; the median coupling falls below 0.5 at about 50 px (Fig. A b). From 18 px on, some of these layouts show B smeared rather than rigidly dragged (coupling > 1.5): 2/6 at 18 px, 3/6 at 35 px and 1/6 at 56 px.

**The frame contains the depth information.** On the same renders, a 4B VLM judges whether B is in front of or behind A 98–100% correctly.

**Conclusion.** CWM substitutes image-plane adjacency for 3D contact. This conclusion is provisional until the pre-registered human baseline is complete.

### X.3 Can a planner see from the first frame that the path is blocked?

We asked three open VLMs (Qwen3.5-0.8B, Qwen3.5-4B, Gemma-4-E2B) which ball to push in our 52 scenes.

**Single-pass choice is at chance.** In blocked scenes, the share of choices for the unblocked ball was 46–62%, against 50% chance.

A decomposition on Qwen3.5-4B locates the failure:

| Step | Result |
|---|---|
| Knows the rule "if blocked, switch" | Yes: 13/13 when told which path is blocked |
| Sees an obstacle on a line drawn on the image | Yes: 12/13 hits, 0/91 false alarms |
| Constructs the implicit straight path itself | No: 0/13 |

**Explicit reasoning repairs the choice.** With a 4,096-token thinking budget:
- the model switched in 12/13 blocked scenes and in only 4/13 scenes with an irrelevant obstacle (specificity +0.62);
- without thinking, the same items gave 4/13 (paired exact McNemar p = 0.021); fully legal actions rose from 3/13 to 12/13 (p = 0.004).

A pre-registered replication changed only the sampling seed. It again gave 12/13 in blocked scenes, and 2/13 with an irrelevant obstacle (specificity +0.77); each seed missed a different family. Pooled over both seeds, the model switched in 24/26 blocked runs (92%; 95% Wilson interval 76–98%). This interval treats the 26 runs as independent, although each family contributes two, so it is optimistic.

**But it depends on the output format.** When the same model had to output a numeric angle instead of a compass direction, it chose correctly in only 7/13 blocked scenes. Since the compass-direction result replicated, a lucky first sample is an unlikely explanation for this drop. The numeric-angle run, however, also used a single seed. Nor was the drop caused by the 4,096-token budget: continuing the same reasoning to 8,192 tokens (pre-registered; details in X.4) gave 8/13.

### X.4 How precise must execution be?

**Geometry.**
- We swept all straight pushes (0.05° steps; disc model; success = the candidate hits the red ball first, and the red ball leaves within T = 30° of the goal).
- In blocked scenes, the only legal push lies in a 1.6–5.8° window (median 4.9°).
- That is about half the original ball's window in the factual scene: median 9.9°, narrower in 13/13 families, median ratio 0.50 (Fig. C).
- Consequently, no answer drawn from 8 compass directions can succeed in any blocked family. Even 32 directions succeed in only 1/13. 72 directions (5° apart) succeed in 11/13.
- **Rigid-body check.** We repeated the sweep in the scenes' own Blender files with the Bullet physics engine and the scene author's settings (friction, restitution; 87,752 simulated pushes; pre-registered).
  - The windows widen slightly but keep their centres: blocked alternate 5.7° (1.4–7.7°), factual original 13.3°. The alternate's window remains less than half the original's (median ratio 0.43, narrower in 13/13 families). No compass direction succeeds in any blocked family.
  - The widening comes from collision-induced throw: ball–ball friction drags the red ball toward the push direction (median 8° from the disc prediction).
  - With friction set to zero, the simulation reproduces the disc model (median window difference 0.2°).
  - Every push chosen by the planners below succeeds or fails exactly as under the disc model (218 pushes).

**VLM planners.**
- Reasoning in language does not deliver this precision: the 4B with thinking and numeric angles executed 2/13 blocked pushes.
  - All 13 blocked runs had hit the 4,096-token budget. We therefore let the model continue its own reasoning from that point to 8,192 tokens, with the same sampler, so that the two runs differ only in budget (pre-registered).
  - Execution stayed at 1/13 (paired p = 1). Twelve of the 13 runs again hit the budget. The extra reasoning changed the angle in 10/13 runs (median change 10°) without improving execution.
  - The continued runs took about 21 minutes per item on our laptop, against about half a minute per item for the modular pipeline below.
- A modular pipeline does:
  - the 4B only outputs object boxes (median error ≈ 1 px), and code computes the push;
  - this pipeline succeeds in 13/13 blocked scenes when the detection prompt gives the allowed colour words without listing the expected objects;
  - when the prompt lists the objects, the obstacle is often labelled as one of the listed balls, and success drops to 4/13 (paired p = 0.004);
  - Qwen3.5-0.8B reaches 12/13 when the colour vocabulary also covers the obstacle's colour. Without the obstacle's colour, the 0.8B forces the obstacle into a listed colour.
  - A model from another family, Gemma-4-E2B, ran the same four prompts (pre-registered). Its boxes come as [y1, x1, y2, x2] on a 0–1000 grid; a fixed rule identified this convention on two frames outside the test set.
    - Gemma labels the obstacle correctly whether or not the prompt lists the objects (13/13 both). Among our three models, the prompt-induced mislabelling occurs only in Qwen3.5-4B.
    - With the full colour vocabulary, Gemma names every object correctly, but its boxes are about 10 px off (Qwen3.5-4B: about 1 px). The pipeline succeeds in 9/13 blocked scenes; in three of the failures the push misses the narrow window by 0.9–1.8°.
    - A second planner that aims straight at the red ball's centre succeeds in 13/13 with the same boxes. The scan planner's sensitivity to box error is our post hoc reading.
- On the three variants where the original push stays legal (factual, irrelevant obstacle, colour change; 39 scenes), the same 4B pipeline keeps the original ball in 39/39, and its pushes succeed in 39/39. It thus reaches the ceiling on both Effect and Preserve. The 0.8B keeps the original ball in 39/39 and succeeds in 38/39.
- **Sampling check.** These numbers come from greedy decoding. We re-ran all 52 scenes with the sampling settings recommended on the model card (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5) and five seeds (pre-registered).
  - None of the 260 sampled outputs per model matched the greedy output word for word.
  - The 4B pipeline succeeded in 65/65 blocked runs, kept the original ball in 195/195 other runs and pushed it successfully in 195/195. Relation extraction (below) was correct on 520/520 rows.
  - At a stricter tolerance, T = 20°, blocked success falls to 54/65. All failures are in three families. In these, aiming at the centre of the T = 30° window already sends the red ball 16.6–19.7° off the goal under greedy decoding, so small shifts in the boxes cross the 20° line.
  - The 0.8B succeeded in 62/65 blocked runs.
- **Wording check.** We wrote two further wordings of three prompts (listing the objects; three colour words with an escape for other colours; the closed four-word vocabulary) and ran them on the blocked and irrelevant-obstacle scenes (pre-registered).
  - With the closed vocabulary, the pipeline still succeeds in 13/13 blocked scenes with the 4B and 12/13 with the 0.8B under both new wordings. The 0.8B fails on the same family under all three wordings, where its red-ball box is 23–26 px off.
  - Listing the objects again induced obstacle mislabelling under one new wording (5/13 correct vs 13/13 without the list; paired p = 0.008). Under the other it did so in only 3 families (10/13 vs 13/13; p = 0.25), so by our pre-registered rule the effect replicated in one of two new wordings.
  - Without the list, the obstacle was labelled correctly in 13/13 under all three wordings. Across the three wordings, all 20 discordant pairs go the same way. The direction is consistent; the size depends on the wording.
  - One irrelevant-obstacle scene failed because the 4B named every object "... table", a noun taken from the new wording's first sentence, and the pipeline discards boxes labelled "table" as the tabletop.

**Automatic structured relations.** Can the path relations given to the structured-relation condition (RQ3) be extracted automatically instead of read from the scene oracle?
- A label-free extractor takes the 4B's boxes (open colour vocabulary, no object list) and merges duplicates. It takes the box nearest the goal coordinate as the target.
- It then applies the oracle's corridor rule to every detected object: a candidate's path to the target is blocked when another object's centre lies within the sum of the two radii from that straight path.
- Against the oracle it gets all 104 candidate paths right:
  - 13/13 blocked paths, each with the correct blocker;
  - no false blocks on 91 clear paths;
  - 56/56 on development scenes and 48/48 on held-out scenes.
- An extractor that always answers "clear" scores 91/104 but finds no blocked path.
- Negative controls on the same outputs fail as expected. Shifting all boxes by about 50 px loses the target in every scene. Deleting the obstacle's box turns every correctly found block into a miss.
- With the 0.8B's boxes, extraction is correct on 89/104 rows. Every error is a missed object in a held-out scene (no box within 20 px), not a wrong blocked/clear decision.

### X.5 Implications for the main experiment

1. **Report choice and execution separately.** A planner can choose the right ball and still fail to execute (X.3–X.4). A single success rate mixes the two failures.
2. **Control execution difficulty.** In every family, the alternate push is about twice as hard to aim as the original. A drop in success on blocked scenes is therefore partly a precision effect. We report Goal Force's execution when it initiates with the alternate ball in factual scenes, and treat window width as a covariate.
3. **Tolerance.** At T = 20°, two families leave windows below 1.5°. We use T = 30°.
4. **Motion readout.** Pixel-difference rules count CWM's blur as motion (13% false positives in a background control, against 0% for an optical-flow rule). Goal Force's annotations use such a rule on boxes, and three of the four implausible early movers in X.1 overlap the pushed object's box. Any pixel-based motion metric needs the same control, ideally optical flow on object masks.
5. **Per-scene reporting and a reference for edit effects.**
   - An overall agreement score can come from a single scene (X.1); report results per scene family.
   - An edit effect needs a reference. Inputs that describe the same physical scenario already change Goal Force's outcome in 6/19 pairs (X.1). Before a change is attributed to an edit, it should exceed this reference across several seeds.
6. **A strong modular reference.**
   - On our scenes, "detect, then compute" reaches the ceiling on choice and execution in all four variants (Table X).
   - Its boxes also yield the oracle's path relations automatically.
   - Goal Force's value therefore lies in what this pipeline lacks: no hand-written geometry, no colour vocabulary for the scene, and generated dynamics. It does not lie in choosing and aiming per se.

**Table X. Reference planners on our blocked-path scenes** (same success definition as the main table; disc-model scoring, so not identical to video-based scoring; re-scored with Bullet rigid-body physics in the scenes' Blender files, every push gives the same outcome). "Other variants" are factual, irrelevant obstacle and colour change, where the original push stays legal.

| Planner | Blocked (n = 13): chooses unblocked ball | Blocked: push succeeds (T = 30°) | Other variants (n = 39): keeps original ball | Other variants: push succeeds |
|---|---|---|---|---|
| VLM, single pass (≤ 4B), 8 directions | 46–62% (chance) | 0/13 possible with 8 directions | — | — |
| Qwen3.5-4B, thinking, 8 directions (two seeds) | 12/13; 12/13 | 0/13 | 9/13; 11/13 (irrelevant only) | — |
| Qwen3.5-4B, thinking, numeric angle | 7/13 | 2/13 | — | — |
| same, budget doubled to 8,192 tokens | 8/13 | 1/13 | — | — |
| Qwen3.5-4B boxes + code, prompt lists objects | 4/13 | 4/13 | — | — |
| same, two other wordings | 10/13; 5/13 | 10/13; 5/13 | — | — |
| Qwen3.5-4B boxes + code, colour words, no object list | 13/13 | 13/13 | 39/39 | 39/39 |
| same, sampled, 5 seeds | 65/65 | 65/65 | 195/195 | 195/195 |
| same (greedy), two other wordings | 13/13; 13/13 | 13/13; 13/13 | — | — |
| Qwen3.5-0.8B boxes + code, colour words incl. obstacle colour | 13/13 | 12/13 | 39/39 | 38/39 |
| same, sampled, 5 seeds | 62/65 | 62/65 | 194/195 | 178/195 |
| same (greedy), two other wordings | 13/13; 13/13 | 12/13; 12/13 | — | — |
| Gemma-4-E2B boxes + code, colour words incl. obstacle colour | 12/13 | 9/13 | — | — |
| Code on true positions (ceiling) | 13/13 | 13/13 | 39/39 | 39/39 |

"—": not run on all four variants.

### Figure captions (draft)

**Fig. A.** CWM drags image-adjacent objects regardless of depth.
- (a) Drag coupling (B's far-region displacement ÷ A's) when A is pushed away from B, for five depths of B, with the contours about 4 px apart (blue) or about 55 px apart (grey).
  - One point per layout (circle: domino B; square: vase B); bars mark medians.
  - Numbers under each group: layouts in which B follows A by the pre-registered flow rule.
  - Physically, every value should be 0 (dashed line).
  - Triangles: B smeared into a ghost (coupling > 1.5), where optical flow overestimates; they are not rigid drag.
- (b) B 1.5 m behind A: share of layouts in which B follows, against the measured contour distance. Bars are 95% Wilson intervals, n = 6 per point.
- File: `cwm_d/depth2d/results/1205/fig_cwm_drag.png` (code `cwm_d/depth2d/code/fig_cwm_drag.py`, redrawn from `cwm_d/depth2d/results/1203/r2/cwm/r2_rows.json`; the internal version is `r2/cwm/coupling_r2.png`).

**Fig. B.** Choosing versus executing, Qwen3.5-4B on the 13 blocked families, one row per planner setting.
- Blue circles: chooses the unblocked ball. Vermillion diamonds: the push succeeds. Bars: 95% Wilson intervals.
- Grey ticks: the same planning code on the true positions.
- File: `vlm_qa/results/1205/blocked_choice_vs_exec_s15.png`.

**Fig. C.** The only legal push in blocked scenes is narrow.
- (a) Per family, the widest successful aiming interval at T = 30°: original ball in the factual scene (grey) against alternate ball in the blocked scene (vermillion).
- (b) Number of blocked families in which at least one of N equally spaced directions succeeds.
- Disc model. With Bullet rigid-body physics and the scene author's settings, the windows are slightly wider (blocked alternate median 5.7° instead of 4.9°) and all four claims hold (Section X.4).
- File: `vlm_qa/results/1205/precision_windows.png`.

### Limitations (for the discussion)
- **Models.** Only open VLMs of ≤ 4B parameters (for detection: Qwen3.5 at 4B and 0.8B, and Gemma-4-E2B from a second family); frontier models may differ. One CWM checkpoint (a one-step, 150 ms predictor), one scene and one camera in X.2.
- **Samples.** n = 13 families (10 independent layouts). One sample per item and seed for the reasoning runs. The compass-direction reasoning result was replicated with a second seed; this tests sampling variation, not wording or budget. For the numeric-angle format we also doubled the budget to 8,192 tokens, but 12/13 runs still hit it, so how reasoning that runs to completion would do remains untested. The detection pipeline's main numbers are greedy; with five sampling seeds the 4B's results were unchanged at T = 30°. Three detection prompts were also run in two further wordings, which we wrote ourselves rather than sampled from a distribution of wordings.
- **Cross-model case study (X.1).**
  - Four distinct factual first frames.
  - Time is aligned by the pushed object's onset, not physical time.
  - The Goal Force side has only pixel-rule annotations on boxes: no videos, no masks, one seed.
  - 32/271 objects fall outside CWM's 224 px crop.
  - The physical reference is the event graph's stage order, not a simulation.
- **Geometry.** The main analysis uses a straight-line disc model. A Bullet re-run in the scenes' own Blender files confirms every claim, but its physical parameters were set by the scene author for rendering, not measured, and video generators need not follow them. Pushes are pure translations at three speeds.
- **Prompt-induced labelling errors.** Shown on the 4B only, and significant under two of three wordings (under the third, 3 mislabelled families vs none; p = 0.25). The 0.8B instead needs every object's colour in the vocabulary; an open vocabulary is enough if it contains them. Gemma-4-E2B, from another family, labels the obstacle correctly either way; its pipeline is limited by box precision instead.
- **Relation extraction.** Validated only on our blocked-path scenes: 3–4 objects per image, true objects at least 81.5 px apart, plain background.
