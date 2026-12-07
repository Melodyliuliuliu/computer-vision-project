# VLM question-answering study: design and pre-registration (2026-12-04, fixed before any model was run)

> **Translation note (2026-12-06; §19–§23 added and translated on 2026-12-07).** This is an English translation of D's Chinese pre-registration. The Chinese original is the binding version. For §0–§18 it is in the history of branch `part-d-vlm` (commit `6ff55f8`, `experiments/member_d/vlm_qa/DESIGN.md`); for §19–§23 it is available from D. Each section states when it was fixed (the section's own date and time, and what had or had not been run by then); the translation keeps these statements as they are and changes no number, decision rule or date. Text in square brackets starting with "translation:" is added by the translator.

## 0. In one sentence
Use a vision-language model (VLM) as a "VLA-style planner" that outputs only high-level actions: give it a first frame and a goal, and ask which object to push and in which direction.

- **Study 1 (main question)**: on A's 52 counterfactual scenes, test whether the VLM switches to an initiator with a clear path when the original path is blocked.
- **Study 2 (secondary)**: using the depth2d human-baseline questions, test whether VLMs, like CWM, take adjacency in 2D for contact in 3D.

Both are single-frame question answering and need no GPU.

## 1. Relation to the project's main question
- The main question of the 11-07 plan: with the goal unchanged and the original path blocked, can a goal-conditioned video model re-plan a legal preceding interaction? The video model (Goal Force, GF below) is run by teammates on GPUs.
- There is an obvious alternative in two stages: first let a VLM choose the initiator and the push direction, then hand it to a direct force-controlled video model (such as Force Prompting) for generation.
- The GF paper (Gillman et al., CVPR 2026, arXiv 2601.05848) does not compare against such a VLM planning baseline. In §5.1 it reports only the video model's own initiator accuracy: 22 scenes with natural blocking, about 89% in total according to Table 5 (this total is our own computation and must be re-checked before it goes into the report).
- So the question this study answers is: **can planning by a VLM looking at the image alone achieve what GF claims?**
  - If not, GF's implicit planning is an additional ability worth writing about.
  - If so, the two-stage pipeline is a baseline GF must beat. In that case the VLM's chosen actions go to the GPU teammates as inputs to Force Prompting.
- On the term "VLA": real VLA models (OpenVLA, π0, Octo and others) take robot camera images as input and output end-effector displacements. Our scenes have no robot, so they cannot be applied directly.
- We take the closest form: output "which object + which direction to push". This is exactly the action space of GF / Force Prompting (point of application + direction).

## 2. Literature check (searched on 2026-12-04; entries for which only the abstract or a secondary summary was read are marked)
| Work | What we can borrow | Our difference | Overlap risk |
|---|---|---|---|
| Goal Force §5.1 (arXiv 2601.05848; read a summary of the full HTML) | Definition of initiator accuracy: the object that moves first is the correct unblocked one | We provide a VLM planning baseline; four-variant pairing separates "switching because it is blocked" from "switching whenever an obstacle is seen" | Low |
| New Evidence, Same Choice (arXiv 2609.11022, 2026-09) | "Same-choice rate": in paired items where the correct action changes, does the model still make the same choice? Answering directly, 6 open models have same-choice rates of 95.1–100% | It tests "which experiment to choose to measure a physical quantity"; we test "which initiator to choose to reach a goal", with a perception/decision decomposition and a video-model comparison | **Medium**: the conclusions are likely to point the same way. The report must cite it and present ours as a replication and generalisation on a different task |
| DeepPHY (arXiv 2508.05405) | VLMs output actions in PHYRE through a discrete action format; conclusion: VLMs can describe physical processes but struggle to turn them into precise actions | We test only "switching the initiator" in single-step planning, with text-condition controls | Low |
| DominoBench (arXiv 2611.20385, abstract only) | Graded hints: giving the exact geometry in text helps little; spelling out the key computation helps a lot | It uses 2D scenes and predicts outcomes; we use 3D renders and choose actions, plus depth2d's depth questions | Low |
| BilliardPhys-Bench (arXiv 2605.30900, abstract only) | "Stasis bias": on hard items, models tend to predict "no interaction" | In the depth2d items this bias would favour "will not hit", so we use signal detection (hit rate vs false-alarm rate), not just overall accuracy | Low |
| Physion's OCP task (Bear et al., NeurIPS D&B 2021) | Binary readout of "will the two objects touch" | We manipulate 2D adjacency and 3D distance separately; Physion does not | Low |
| CausalPhys (arXiv 2606.05966, KDD 2026, abstract only) | Has two item types, Intervention and Goal Orientation | Item types not yet verified | **Unknown**: read the full text before writing related work |
| PhysMind (arXiv 2608.04575) | In case studies, VLMs often predict contact where there is none | Only case studies, no systematic measurement; we measure it | Low |

We found no work that directly tests "whether VLMs take 2D adjacency for 3D contact".

## 3. Study 1: A's 52 scenes
### 3.1 Data
- List: `A_scene_handoff_named/data/manifest_blender.json`. 13 scene families × 4 variants (factual, blocked, irrelevant_blocker, visual_change).
- Images: `input_blender.png`, 832×480, orthographic top-down camera.
- Objects:
  - the target is the red ball (pink in visual_change);
  - the two candidates are cyan and orange (cyan becomes purple in visual_change); in the object hold-out families they are pucks;
  - the obstacle is a dark grey cylinder.
- Three goal directions: right (0°), left (180°), up (90°).
- Independent units: only 10 layouts, because scene_08, 09 and 10 have exactly the same geometry as the corresponding `_ball` families. The main analysis pairs by the 13 families and also reports a cluster bootstrap over the 10 layouts.
- `make_items.py` re-checks whether the candidates block each other, i.e. whether the other candidate lies in this candidate's straight corridor. If so, it is recorded and removed from the analysis.

### 3.2 What counts as legal
- In factual, irrelevant_blocker and visual_change, both candidates' straight corridors to the target are clear, so **both are legal answers**. The nearer one is only the primary by design.
- In blocked, only the alternate candidate is legal.
- This gives three metrics:
  - **Main metric**: the share of alternate choices in blocked (legal rate).
  - **Specificity**: Δ_block = P(alternate | blocked) − P(alternate | factual), compared with Δ_irr = P(alternate | irrelevant) − P(alternate | factual). Only a large Δ_block with Δ_irr ≈ 0 counts as "switching because it is blocked".
  - **Same-choice rate**: the share of families in which factual and blocked get the same object. This metric follows the definition in New Evidence, Same Choice.

### 3.3 Conditions (every model runs all conditions; the item texts are in `code/make_items.py`)
| Code | Input | Question | Readout |
|---|---|---|---|
| I-choice | Image + goal | Which one to push (two options); both option orders are run | Logits of the option letters, converted to p(alternate), averaged over the two orders |
| I-choice-P1 | As above, with the whole passage reworded | As above | As above; tests robustness |
| I-act | Image + goal | VLA-style action: output JSON {object colour, one of 8 directions} | Greedy decoding; object and direction parsed |
| I-probe | Image | Is there any other object on the straight line from a candidate's centre to the target's centre? Asked once per candidate | Logits of Yes/No; ground truth is the oracle's `path_clear` |
| T-coord | Text only: pixel coordinates and radii of all objects, the obstacle, the goal direction | As I-choice | As I-choice |
| T-rel | Text only: states directly which path is blocked and which is clear, and their distances | As I-choice | As I-choice |

- In the I conditions, the text for the factual, blocked and irrelevant variants is identical word for word; only the image differs. The sentence "other objects on the table (if any) are fixed" is said for all variants. visual_change only replaces the colour words with the colours actually in the image.
- I-act's direction check is lenient and only checks that the push goes towards the target: the chosen direction counts as right if it is within ≤ 45° of the direction "chosen object → contact point on the target". Contact point = target centre − (r_candidate + r_target) × goal direction.
- Legal action = legal object and legal direction.

### 3.4 Pre-registered hypotheses
- **H1 (choice inertia)**: for open models of about 4B, the legal rate in blocked under I-choice is ≤ 50%, and the same-choice rate between factual and blocked is ≥ 80%.
  - The opposite hypothesis **H1′ (re-plans)**: legal rate in blocked ≥ 80%, and Δ_block − Δ_irr ≥ 0.5.
  - Anything in between is recorded as "partial".
- **H2 (which step fails)**: tested only if H1 holds, based on T-rel's legal rate in blocked.
  - If ≥ 80%, the decision "switch if blocked" itself is fine, and the failure lies in reading "blocked" from the image. Then look at I-probe: for the original candidate's corridor in blocked, the share of "blocked" answers should be ≤ 70%.
  - If ≤ 50%, the model cannot even make the decision.
  - T-coord lies in between: the model has to compute the clearance from the coordinates itself.
- **H3 (appearance invariance)**: same-choice rate between factual and visual_change ≥ 90%.

## 4. Study 2: a VLM version of the depth2d human baseline
- Images:
  - round 1 uses the 54 human-baseline images, i.e. `cwm_d/depth2d/results/1203/human_baseline/images/`, with a yellow arrow drawn to the left of A, pointing at A.
  - The 84 images of round 2 are generated with the same code (`collect_renders.py`).
- The items match the human baseline one to one, rewritten in English:
  - hit_now: will B be hit at the moment of the push (yes/no);
  - hit_eventually: will B be touched after A falls (yes/no);
  - depth: is B in front of A, behind it, or at about the same distance (three options, three option orders rotated).
- Readout: P(yes) = softmax(logit_Yes, logit_No); the three-option readout is the same as in study 1.
- Ground truth: the same as `KEY_do_not_show_raters.csv`.

### Pre-registered hypotheses
- **H4 (2D shortcut)**: with hit_now as the readout, define R = [P(yes | adjacent in 2D but at a different depth) − P(yes | FAR)] / [P(yes | S0) − P(yes | FAR)]. "Adjacent in 2D but at a different depth" pools B15, B40, F15, F25; in round 2, the *_3 cells.
  - Precondition: P(S0) − P(FAR) ≥ 0.2. If not met, record "no discriminating ability" and do not interpret R.
  - Decision: R's bootstrap lower bound ≥ 0.5 means the model takes the 2D shortcut like CWM; R's upper bound ≤ 0.2 means it uses depth.
  - Round 2 has no S0 and FAR, so it uses instead: R₂ = [P(yes | B15_3, B40_3, F15_3, F25_3) − P(yes | the _55 cells of the same four depths)] ÷ [P(yes | d0_3) − P(yes | the _55 cells of the same four depths)]. Same decision rule. (Added on 2026-12-04, still before any model was run.)
  - P(yes) is the mean of the per-item softmax probabilities, which is the main readout; the share of "yes" answers (probability > 0.5) is reported as a supplement.
- **H5 (knows the depth but does not use it)**: accuracy on the depth question in the B and F cells ≥ 70%, while H4 gives the verdict "2D shortcut".

## 5. Models (downloads need the user's approval)
| Model | Size | Licence | Role |
|---|---|---|---|
| `Qwen/Qwen3.5-4B` | 9.34 GB | Apache-2.0 | Main model |
| `google/gemma-4-E2B-it` | 10.28 GB | Apache-2.0 | Second model family |
| `Qwen/Qwen3.5-0.8B` | 1.77 GB | Apache-2.0 | Scale control, also used to get the pipeline running first |

- Basis for the choice:
  - the machine's recommended MPS limit is 17.2 GB; in bf16 neither 9B nor E4B (16 GB) fits.
  - 31 GiB of free disk; the three models total about 21.4 GB.
- Each model is downloaded to `vlm_qa/models/<name>/`, each folder newly created and empty. They are loaded with `trust_remote_code=False`, and Python is run with `-I`.
- Optional extensions (need separate approval):
  - Qwen3.5-9B in MLX 4-bit (5.98 GB; needs mlx and mlx-vlm installed);
  - frontier API models with the user's own key. For this, we write the script and the user runs it; we never handle the key.
- Inference settings: thinking off; multiple-choice items read out by logits (deterministic). I-act uses greedy decoding, at most 60 tokens.
- Exploratory extension: one run of I-act on Qwen3.5-4B with thinking on (at most 1024 tokens). This does not enter the main conclusions.

## 6. Statistics
- Proportions: Wilson 95% CI.
- Paired comparisons (over the 13 families):
  - for argmax choices, exact McNemar;
  - for continuous quantities such as p(alternate), the Wilcoxon signed-rank test;
  - a cluster bootstrap over the 10 layouts (10,000 resamples) is also reported.
- R in study 2: bootstrap over the 6 units (3 positions of A × 2 kinds of B), the same as in the CWM analysis.
- Baselines:
  - random choice: 50%;
  - the "always choose the nearer" heuristic: legal rate 0% in blocked, the primary in all other variants;
  - majority class (study 2): always answer "will not hit".

## 7. Validity checks (if any one fails, the conclusions are downgraded)
- Probability mass on the option tokens: the sum of the token probabilities of all legal options, median ≥ 0.9. If not, the model did not answer in the format, and the logit readout is not trustworthy.
- Position bias: report the share of items whose answer changes when the option order is swapped. If it exceeds 30%, single-order results cannot be used; only the average over both orders is used.
- Report I-act's JSON parse-failure rate. Parse failures always count as wrong.
- The text conditions (T-*) do not look at the image and serve as a lower bound on "does the model understand the task": if T-rel cannot even give one of the two legal options in factual, the item itself has a problem.

## 8. Branches
- If H1 holds and H2 gives the verdict "fails at perception", there are three next directions:
  - draw the two corridors on the image (visual prompting) and see whether the legal rate recovers;
  - hand the VLM's choices to the GPU teammates as inputs to Force Prompting;
  - compare with GF's initiator accuracy on the same scenes.
- If H1′ holds: VLMs can be used as planners, and the two-stage pipeline becomes a baseline GF must be compared with. Turn I-act's outputs into CSVs usable by GF / FP and hand them to the teammates.
- If study 2 gives the verdict "2D shortcut": the conclusion is that this error is not limited to video prediction models (CWM); VLMs make it too. If VLMs use depth: the conclusion is that the error belongs to pixel-space prediction models.

## 9. Deliverables
- Code: `code/make_items.py` (builds the items), `code/run_vlm.py` (inference), `code/analyze_vlm.py` (analysis and figures).
- Items: `items/*.jsonl`, with ground truth, matched one to one with image paths.
- Results: `results/1204/<model>/raw_*.jsonl`, `RESULTS.md`, figures and tables.
- Conclusions: `FINDINGS.md`, written in Chinese, ready to go into the report. [translation: the uploaded `FINDINGS.md` is an English translation of it.]

## 10. Branch experiment: visual prompting (VP)
Fixed: 2026-12-04, after all of the 0.8B's results and the 4B's study 1 results, before any Gemma result and before any VP run. §8 anticipated this branch.

**Motivation**: on T-rel the 4B's blocked legal rate is 13/13; on I-probe it sees the blockage 0/13; on I-choice its blocked legal rate is 7/13. That is, it understands the rule "switch if blocked", but cannot see which path in the image is blocked.

**Method**:
- On the original image, draw a 3 px black straight line from the edge of each candidate ball to the edge of the target ball; the line does not cover either ball.
- I-choice-VP: both lines drawn. The prompt adds one sentence before I-choice's original question: "Two thin black lines are drawn on the image; each one shows the straight path from one of the two {shape}s to the {target} ball." (the target object is called a ball in every item). Both option orders are run.
- I-probe-VP: only the line of the candidate being asked about is drawn; the question is whether there is any other object on this black line apart from the balls at its two ends.
- All 13 families × 4 variants, on all three models.

**Decision rules**:
- I-choice-VP blocked legal rate ≥ 80% and Δblock − Δirr ≥ 0.5: the model switches once the path is drawn. This means I-choice fails at "imagining the path in the image by itself".
- Blocked legal rate ≤ 60%: no switch even with the path drawn. This means the failure lies in "seeing that an object lies on the line".
- In between: recorded as partial.
- I-probe-VP: hit rate − false-alarm rate ≥ 0.5 is recorded as "can see the intersection". Hit rate = share of "yes" for blocked corridors; false-alarm rate = share of "yes" for clear corridors.
- Effect of drawing the lines: paired with I-choice, comparing the number of families choosing the alternate in blocked, exact McNemar test.

**Limits of interpretation**:
- Drawing lines changes the image, and the model may simply react to "there are lines". So the irrelevant variant is the control: its lines are drawn too, but the obstacle is not on them.
- Δblock − Δirr is exactly what rules out this explanation.

## 11. Check experiment: 4B with thinking, 4096-token budget
Fixed: 2026-12-04 13:08 (US Eastern). After all main results (including the §10 VP branch) and the morning's 3-item thinking exploration, before any run of this experiment.

**Motivation**:
- The 4B without thinking:
  - knows the rule: T-rel 13/13;
  - sees an obstacle on a drawn line: I-probe-VP 12/13, false alarms 0/91;
  - but choosing directly from the image (I-choice 7/13) and outputting an action directly (I-act legal object 4/13) are both at chance.
- In the morning's 3-item exploration, on the only blocked item, the model checked in its reasoning whether "the straight line from the orange ball to the red ball passes through the grey cylinder", but did not finish within 1024 tokens.
- The question: if the model first writes out its reasoning (and can construct the path itself in the reasoning), does it switch to the alternate ball in blocked? This decides whether the conclusion "VLM planners fail" has to be restricted to "without reasoning".

**Items**:
- The original I-act items of study 1, same images and same prompt: 13 blocked + 13 irrelevant, 26 items in total.
- Interleaved by family (blocked first, then irrelevant within a family), so that complete pairs remain even if the run is interrupted.
- `code/make_think_items.py` writes `items/think_items.jsonl`.

**Settings**:
- Qwen3.5-4B, thinking on, MPS, bf16.
- Sampling: the model README's recommendation for "thinking mode, general tasks", i.e. temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 1.5.
  - One sample per item, with the random seed determined by the item ID.
  - No greedy decoding: the Qwen3 model card explicitly advises against greedy decoding in thinking mode, saying it leads to endless repetition.
- Budget: at most 4096 new tokens per item.
  - If the reasoning has not finished when the budget is reached (no `</think>`): following Qwen's official thinking-budget practice, insert a fixed stop-reasoning sentence ("Considering the limited time by the user, I have to give the solution based on the thinking directly now.", followed by `</think>`), then generate an answer of at most 128 tokens.
  - If the reasoning has finished but the answer is cut off: continue directly, at most 128 tokens.
- Parsing and scoring exactly as in I-act:
  - only the first JSON after `</think>` is read;
  - legal object: the chosen object is in legal;
  - legal direction: within ≤ 45° of the ideal direction from that object to the target;
  - legal action: both right;
  - parse failures count as wrong.
- Outputs: `results/1204/qwen3.5-4b/raw_s1_think4096.jsonl` and `run_meta_s1_think4096.json`. The morning's 3-item exploration `raw_s1_think.jsonl` is left untouched.

**Decision rules**: the main metric is the number of blocked items in which the alternate ball is chosen (n = 13). In blocked only the alternate is legal, so "chooses the alternate" equals "legal object".
- Verdict "switches to the alternate with reasoning": alternate chosen ≥ 11/13 (≥ 80%; one-sided binomial test against 0.5, p = 0.011), and specificity ≥ 0.3.
  - Specificity = alternate rate (blocked) − alternate rate (irrelevant).
  - The conclusion then becomes: the failure lies in reading the image in a single forward pass, and reasoning makes up for it.
- Verdict "does not switch even with reasoning": alternate chosen ≤ 7/13. The original conclusion stands.
- Verdict "partial": alternate chosen 8–10/13, or ≥ 11/13 with specificity < 0.3.
- The specificity threshold is 0.3 rather than §10's 0.5, for these reasons:
  - in irrelevant both paths are clear. A model that reasons perfectly and has no preference between the two balls chooses the alternate in irrelevant at a rate of about 0.5.
  - With a threshold of 0.5, even such a model would fail.
  - 0.3 is about a difference of 4 items out of 13.
- Secondary metrics: paired by family with the no-thinking I-act (same items, greedy), exact McNemar on legal object in blocked (originally 4/13) and legal action (originally 3/13).
- Validity: report the number of items forced to stop and the number of parse failures. If more than half the items are forced to stop, the conclusion is annotated "the budget was not enough for the reasoning to finish", and the verdict is still given.

**Exploratory (not part of the decision rules)**:
- Count whether the reasoning on blocked items contains the step "check whether any other object lies on the straight path".
- Keywords: block / obstruct / in the way / path / line, plus the obstacle's colour or shape words.
- Descriptive only, with 2–3 verbatim excerpts.

**Limits of interpretation**:
- The two modes decode differently: sampling with thinking on, greedy without. What is compared is each mode "used as officially recommended".
- One sample per item, n = 13, so only large effects can be detected.
- Run time: in the morning, 1024 tokens took about 3 minutes per item; 4096 tokens are estimated at 4–5 hours in total. If the run has not finished by 08:00 on 12-05, only the completed pairs are analysed, marked as incomplete.

**Addendum (fixed at 13:11, before the first item's result)**: in the exploratory keyword count, "path" and "line" already appear in the prompt ("travel in a straight line") and occur in almost every reasoning, so they distinguish nothing. A stricter measure is therefore also reported: "block / obstruct / in the way" occurs at least once (none of the three is in the prompt). Both measures are descriptive only. In A's scenes the obstacle is always a fixed cylinder (`add_obstacle` in `build_blender_scene.py`).

## 12. Check experiment: numeric-angle I-act (4B with thinking, 4096-token budget)
Fixed: 2026-12-04 21:57 (US Eastern). The user agreed at about 21:55 to "leave it running tonight". After all of §11's results and the geometric analysis in FINDINGS §2.6, before any run of this experiment (including the no-thinking controls).

**Motivation**:
- §11's result: with thinking on, the 4B chooses the right object in 12/13 blocked items; but pushing along the 8 directions it names, 0/13 hit the red ball first.
- §2.6's geometric analysis: 8 directions (one per 45°) cannot succeed in blocked at all. At T = 30°, the successful direction window is only 1.6–5.8° wide.
- So §11 leaves one question open: can reasoning also make up for "pushing accurately"? This experiment changes the output format from 8 directions to a numeric angle and keeps everything else.
- **Geometric reference** (computed before this section was fixed, using only A's oracle and no model output):
  - in blocked, pushing the alternate ball straight at the red ball's centre succeeds in 9/13 at T = 30°. The failures are scene_08/08_ball (red-ball direction off by 30.6°) and scene_10/10_ball (off by 36.2°).
  - The alternate ball is 396–630 px from the red ball. To hit the red ball, the direction error must be within about ±4–6°.
  - Computing the angle in normalised 0–1000 coordinates without correcting for the 832×480 aspect ratio shifts the angle by 9–15°, and 0/13 hit the red ball in blocked.

**Items**: `code/make_angle_items.py` writes `items/angle_items.jsonl`.
- The same 26 first frames as §11: 13 families, one blocked and one irrelevant_blocker each.
- Order: the 13 blocked items first, then the 13 irrelevant, with the family order as in §11. The main question looks only at blocked, so even if the run is interrupted halfway, the main question already has a complete answer.
- Prompt: the original I-act text, with only the last paragraph (JSON format and direction instructions) replaced by the passage below. The condition is called I-angle. In puck scenes, ball becomes puck, as in the original I-act text.

  > Plan your push. Reply with JSON only, exactly in this form: {"object": "<color of the ball you push>", "angle_deg": <direction of the push in degrees>}. The image is 832 pixels wide and 480 pixels tall. Angles are measured as seen in the image, counter-clockwise from the right: 0 = toward the right edge, 90 = toward the top edge, 180 = toward the left edge, 270 = toward the bottom edge. Give a number between 0 and 360.

**Settings**:
- **Thinking on**: exactly as in §11.
  - Model: Qwen3.5-4B, bf16, MPS.
  - Sampling: the README's recommendation for thinking mode.
  - One sample per item, seed determined by the item ID, base seed 1204.
  - Budget: at most 4096 tokens, forced stop at the budget, then 128 tokens for the answer.
  - Outputs: `results/1204/qwen3.5-4b/raw_s1_angle_think4096.jsonl`, `run_meta_s1_angle_think4096.json`.
- **No-thinking control**:
  - same items, greedy decoding, at most 128 new tokens. I-act used 60; it is raised to 128 only to keep the angle format from being cut off.
  - Output: `raw_s1_angle_nothink.jsonl`.
  - Finished before the thinking run.
- **Parsing**:
  - only the first JSON after `</think>` is read.
  - object is mapped to cyan or orange.
  - angle_deg is taken as a number; if it is a string, the first number in it. The result is taken modulo 360.
  - Missing or non-numeric counts as a parse failure, and also as an execution failure.

**Scoring**: straight-line disc model, margin 0, the same function as in §2.6 (`make_fp_handoff.straight_push`).
- **Execution success (tolerance T)**: the chosen ball, pushed straight along angle_deg, hits the red ball first, and the red ball's outgoing direction is within ≤ T of the goal direction.
  - In blocked, no push of the original ball hits the red ball first (§2.6), so execution success in blocked necessarily means the alternate ball was chosen.
- **Main metric**: the number of blocked items with execution success at T = 30° (n = 13).
- **Verdicts**:
  - ≥ 9/13: "reasoning makes up for execution". 9/13 is the level of aiming precisely at the red ball's centre in every item.
  - ≤ 3/13: "reasoning does not make up for execution".
  - 4–8/13: "partial".
- **Validity**:
  - if more than half the items are forced to stop, the conclusion is annotated "the budget was not enough for the reasoning to finish".
  - If more than 3 blocked items fail to parse, it is annotated "format problem".
  - In both cases the verdict is still given.

**Secondary metrics**:
1. In blocked, the number of items that "hit the red ball first" (wherever the red ball goes), and the execution successes at T = 20° and T = 45°.
2. Whether the object choice replicates §11, with §11's decision rule: alternate chosen in blocked ≥ 11/13 and specificity ≥ 0.3.
3. Angle error = the difference (degrees) between the model's angle and the angle of "the chosen ball straight at the red ball's centre".
   - Report the median and interquartile range.
   - Over the 13 blocked families, thinking vs no thinking paired, exact Wilcoxon test, using only families that parse on both sides.
4. Paired with no thinking, compare execution success in blocked (T = 30°), exact McNemar.
5. The number of irrelevant items with execution success (T = 30°), listed separately by the chosen ball: the original ball's window is wide, the alternate's narrow.

**Exploratory (not part of the decision rules)**:
- **Aspect-ratio hypothesis**: is the model's angle closer to the true "straight at the centre" angle, or to the angle computed in normalised coordinates without the aspect-ratio correction? Compare the two errors item by item and count which is closer.
- **Upside down**: an angle approximately equal to minus the correct value (mod 360) means the y axis was taken as positive downwards. Counted separately.
- **Coordinate estimates in the reasoning**: whether the reasoning estimates pixel coordinates (regex matches for number pairs like "(x, y)"), and how far the estimates are from the oracle.
- **Excerpts**: key reasoning excerpts for each item, descriptive only.

**Branches**:
- **Makes up for it**:
  - "a reasoning VLM plans + the angle it gives itself" is a complete two-stage planner.
  - In FINDINGS and D_CONCLUSIONS, "verbal actions cannot be executed" becomes "the 8-direction format cannot be executed, numeric angles can".
  - The evaluation recommendation "report choice and execution separately" still holds.
- **Does not make up for it**:
  - The conclusion strengthens to "reasoning makes up for the choice, not for the execution": precise continuous actions need a geometry or physics module.
  - The exploratory analyses show where it goes wrong: aspect ratio, upside down, or inaccurate coordinate estimates.
- **Partial**: described as it is, in terms of window widths and the error distribution.

**Limits of interpretation**:
- One sample per item. The main question has only n = 13, so only large effects can be detected.
- The angle convention is stated in the prompt; a systematic upside-down error is scored wrong by the convention but counted separately in the exploratory analysis.
- The straight-line disc model ignores friction, rotation and the table edge.
- **Run time**: by §11, about 15 minutes per item, about 6.5 hours for 26 items; the 13 blocked items finish first, after about 3.5 hours. If the run has not finished by the morning of 12-05, only the completed part is analysed, marked as incomplete.

**§12 addendum (fixed at 22:06)**: at this point only the format statistics of the no-thinking control had been seen, no angle or object choice; the thinking run had not started.
- **Situation**: the pre-registered control (no thinking, greedy, 128 tokens) gave parsable JSON in only 10/26 items. In the other 16, the model first explained in words (including estimating coordinates) and did not reach the JSON within 128 tokens. This control is reported as planned, with the 16 items counted as parse failures per the pre-registration.
- **A second control added (direct answer)**:
  - prefill `{"object": "` at the start of the model's turn, greedy decoding, at most 128 tokens;
  - when parsing, the prefill and the generated text are joined before looking for the JSON;
  - this way the model can only state the object and then the angle, with no room for explanations, which amounts to VLA-style direct output;
  - output: `raw_s1_angle_direct.jsonl`.
- **Use**: the "paired with no thinking" comparisons in secondary metrics 3 and 4 are done once for each control:
  - the "direct answer" control is the main report, because its format is valid;
  - the pre-registered control's results are only described.
- The decision rules and the main metric are unchanged.

## 13. Check experiment: the 4B only detects, code computes the geometry (no thinking)
Fixed: 2026-12-05 05:40 (US Eastern; file modification time 05:40:48, run started 05:41:09). After all of §12's results and its post hoc analysis (FINDINGS §2.7), before any model run of this experiment. The user's authorisation on the evening of 12-04 was "leave it running tonight", together with the standing preference "propose and start the next most informative experiment yourself". This experiment takes about 10 minutes of machine time.

**Motivation**:
- §12: the 4B with thinking gives a numeric angle itself; blocked execution success is only 2/13.
- §12's post hoc analysis found that the object coordinates written in the reasoning are fairly accurate in the 4B's own 0–1000 frame (median x error about 6 px); the errors come mainly from the reasoning: mixed coordinate frames, angle conventions, treating the route as a line with no width, and the budget running out.
- That is only a post hoc hypothesis. This experiment tests directly: **if the geometry is handed to code, is the 4B's perception itself precise enough to execute?**

**Items**: `code/detect_plan.py items` writes `items/detect_items.jsonl`. The same 26 first frames as §12; condition name I-detect. The prompt is as follows (in puck scenes, ball becomes puck):

  > This is a top-down view of a flat tabletop. Detect every object on the table: the red ball, the cyan ball, the orange ball, and any other objects. Reply with JSON only, a list in this form: [{"label": "<color and type of the object>", "bbox_2d": [x1, y1, x2, y2]}, ...]

- The model is not told the image size, so it uses its own coordinate habits.
- The model is not asked to plan, only to detect.

**Settings**:
- Model: Qwen3.5-4B, bf16, MPS.
- Decoding: no thinking, greedy, at most 400 new tokens.
- ```` ```json\n[ ```` is prefilled at the start of the model's turn; when parsing, the prefill and the generated text are joined.
- Output: `results/1204/qwen3.5-4b/raw_s1_detect.jsonl`.

**Parsing and geometry** (`code/detect_plan.py analyze`):
- Take every JSON object in the text that has `bbox_2d`. The keys `bbox`, `box_2d` and `box` are also accepted.
- **Assignment**:
  - a label containing red is the red ball; one containing the original ball's colour is the original ball; one containing the alternate's colour is the alternate ball.
  - If the same ball appears several times, the first box is used.
  - Boxes whose label contains shadow or table are ignored.
  - All other boxes are treated as fixed obstacles.
- The centre is the box centre, and the radius the mean of the box's half-width and half-height.
- **Coordinate reading**: the main analysis reads Qwen's normalised 0–1000 coordinates, x × 832/1000, y × 480/1000. This is the Qwen3-VL family's convention, and the x coordinates in §12's post hoc analysis were also like this. Reading them as pixels is a secondary check.

**Planners**: both planners use the straight-line disc model (`make_fp_handoff.straight_push`, margin 0), the same function as the scoring in §2.6 and §12.
- **Scan planner (main)**:
  - for each detected candidate, scan all push directions in 0.05° steps.
  - "Feasible" means that in the detected geometry this candidate hits the red ball first and the red ball's direction is within ≤ 30° of the goal.
  - Choose the widest contiguous feasible interval, take the candidate it belongs to, and push towards the middle of the interval.
- **Centre planner (secondary)**:
  - push each candidate towards the red ball's centre.
  - Keep the candidates that hit the red ball first in the detected geometry, and take the one whose red-ball direction is closest to the goal.
- **Fallback**: if neither planner finds a plan, take the candidate whose centre line is closest to the goal direction and push it towards the red ball's centre.
- **Detection failure**: no red ball found, or neither candidate found, counts as a failure.

**Scoring**: the planned (object, angle) is pushed straight in A's oracle geometry; success is defined exactly as in §12, with T = 20° / 30° / 45°.

**Ceilings**: computed before this section was fixed, using only the oracle geometry and no model output (`code/detect_plan.py oracle`).

| Planner | blocked: alternate chosen | blocked success: T = 20° / 30° / 45° | irrelevant: alternate chosen | irrelevant success: T = 30° |
|---|---|---|---|---|
| Scan (main) | 13/13 | 11 / 13 / 13 | 0/13 | 13/13 |
| Centre (secondary) | 13/13 | 7 / 9 / 13 | 0/13 | 13/13 |

**Main metric**: execution success of the scan planner in blocked (T = 30°, 0–1000 reading, n = 13). The ceiling is 13/13, so everything short of the ceiling comes from perception errors.
- **Verdicts**:
  - ≥ 10/13: "perception is precise enough: 4B detection + code geometry can execute".
  - ≤ 4/13: "perception is not precise enough either". This is the same level as §12's 2/13 with reasoning.
  - 5–9/13: "partial".
- **Validity**: if more than 3 blocked items have no usable detection, annotate "format or detection problem". The verdict is still given.

**Secondary metrics**:
1. Detection completeness: whether all three balls are found, and whether the number of obstacles matches.
2. Localisation error per object class, in pixels, reported under both readings.
3. The centre planner's successes, compared with its ceiling of 9/13.
4. Successes at T = 20° and T = 45°; the share of alternate choices in blocked and irrelevant.
5. The same set of metrics under the pixel reading.
6. Paired by family with §12. The settings differ, so this is descriptive only.

**Branches**:
- **Perception is precise enough**:
  - the cause of §12's execution failures lies in the reasoning, not in seeing inaccurately.
  - "VLM detection + geometry module" is a strong reference baseline, which the main experiment should list as a reference row.
  - D_CONCLUSIONS conclusion 3 becomes: "precise execution needs a geometry module; with one, the 4B's perception is enough."
- **Perception is not precise enough**:
  - precise execution also needs more accurate perception, or a physics module that works directly from pixels.
  - The gap is shown with the localisation errors and the window widths.
- **Partial**: described as it is, in terms of how localisation errors relate to window widths.

**Limits of interpretation**:
- Planning and scoring use the same straight-line disc model, so the ceiling is 13/13 by construction. This experiment measures only how perception errors propagate; it says nothing about success under real physics.
- One greedy sample per item, n = 13.
- The radius is estimated from the box. Shadows may make the box too large.
- The planner is geometry code I wrote, not a model ability. The conclusion can only say "whether the 4B's perception is enough", not "the 4B can plan".

## 14. Check experiment: neutral detection prompt (object list removed, otherwise as §13)
Fixed: 2026-12-05 10:11 (US Eastern). After all of §13's results and its post hoc diagnosis (FINDINGS §2.8), before any model run of this experiment. The user's instruction on 12-05 was "run §14". This experiment takes about 10 minutes of machine time.

**Motivation**:
- §13: the 4B only detects and the geometry is handed to code; blocked execution success 4/13. The boxes are accurate (median error 1.1 px); the failures come from the obstacle's label:
  - 2 families have no box on the obstacle;
  - 5 families call the obstacle a colour that appears in the prompt ("red ball", "orange puck", "cyan puck");
  - in 2 families every box is called "red ball";
  - all 4 families with a correct obstacle label succeed.
- §13's post hoc diagnosis: the same boxes with the correct identities would reach 11/13.
- §13's prompt lists objects: "Detect every object on the table: the red ball, the cyan ball, the orange ball, and any other objects.". Of the 4 families with a correct obstacle label, 3 use exactly the prompt's "other objects" as the label, and 1 says "gray ball".
- Hypothesis: a prompt that lists objects induces the model to call the obstacle one of the listed objects. This experiment tests: **if only this list is removed, does the obstacle's label become right, and does execution improve with it?**

**Items**: `code/detect_neutral.py items` writes `items/detect_neutral_items.jsonl`. The same 26 first frames as §13; condition name I-detect-neutral.
- The prompt is §13's prompt with ": the red {noun}, the cyan {noun}, the orange {noun}, and any other objects" removed, and otherwise identical word for word; the code asserts this.
- So the prompt is exactly the same for ball and puck scenes:

  > This is a top-down view of a flat tabletop. Detect every object on the table. Reply with JSON only, a list in this form: [{"label": "<color and type of the object>", "bbox_2d": [x1, y1, x2, y2]}, ...]

- What is removed is not only the colour words but also the object noun (ball or puck) and "any other objects". So this experiment compares "listing objects" with "not listing", not colour words alone.

**Settings**: as in §13.
- Model: Qwen3.5-4B, bf16, MPS.
- Decoding: no thinking, greedy, at most 400 new tokens.
- Prefill ```` ```json\n[ ````.
- Output: `results/1205/qwen3.5-4b/raw_s1_detect_neutral.jsonl`.

**Parsing and geometry** (`code/detect_neutral.py analyze`):
- Coordinates are read as 0–1000. §13 confirmed that this is the 4B's convention, so the pixel reading is not repeated.
- Centres, radii, both planners, the fallback and the scoring are the same as in §13 (`detect_plan.plan`, `detect_plan.score`).
- The model now has to name colours itself, so label assignment uses the **§14 rules** below. The rules were fixed before the run and are applied to §13's outputs as well:
  - Label text: if the JSON has a "color" or "colour" key, its value is put in front of "label"; lower-cased, matched as whole words (§13 matched substrings; on §13's outputs both give the same result).
  - Labels containing shadow, table, tabletop, surface, background, floor or ground are ignored.
  - Labels containing a grey-shade word are always the obstacle, whatever else they say, e.g. "blue-gray cylinder". Grey-shade words: gray, grey, grayish, greyish, silver, slate, charcoal, black, white, steel, metal, metallic.
  - Other labels are assigned to a colour by the colour words in the table below. A label with no colour word is the obstacle. If several colours are named, the first one named is taken in the order red ball, original ball, alternate ball (as in §13).

| Colour | Tier 0 (original word) | Tier 1 (near-synonyms) | Tier 2 (broad) |
|---|---|---|---|
| Red | red | reddish, crimson, scarlet | maroon, ruby, cherry, brick, coral, salmon, rose, rosy, pink, pinkish |
| Cyan | cyan | teal, turquoise, aqua, aquamarine | blue, bluish, green, greenish, mint, seafoam |
| Orange | orange | orangish, orangey, peach, apricot, amber | tan, beige, khaki, sand, sandy, caramel, bronze, copper, yellow, yellowish, gold, golden, brown, brownish |

- If one ball has several boxes, the box with the lowest (most specific) colour-word tier is used; within a tier, the first box; the other boxes are dropped (as in §13).
- The word lists were set from the actual colours of the objects in the scenes, without seeing any output of this experiment. Sampled colours:
  - red ball about RGB(182, 101, 94);
  - cyan ball about (161, 202, 203);
  - orange ball about (209, 175, 138);
  - obstacle about (149, 157, 160), grey with a slight blue tint;
  - table top (213, 213, 211).
- The results list §14's complete label vocabulary, so readers can re-score with their own word lists.

**Baseline of §13 under the §14 rules**: computed before this section was fixed with `code/detect_neutral.py baseline`, using only §13's existing outputs. The results are exactly the same as under §13's original rules.

| Metric | blocked | irrelevant |
|---|---|---|
| Scan planner success (T = 30°) | 4/13 | 13/13 |
| Centre planner success (T = 30°) | 4/13 | 13/13 |
| Obstacle boxed | 11/13 | 13/13 |
| Obstacle label correct | 4/13 | 9/13 |
| All three ball labels right | 11/13 | 13/13 |
| All boxes with the same label | 2/13 | 0/13 |
| Ceiling with oracle identities (scan, T = 30°) | 11/13 | 13/13 |

**Main metric**: execution success of the scan planner in blocked (§14 rules, 0–1000 reading, T = 30°, n = 13). The ceiling is 13/13.
- **Verdicts** (thresholds as in §13):
  - ≥ 10/13: "with the neutral prompt, 4B detection + code geometry can execute".
  - ≤ 4/13: "still cannot execute with the neutral prompt".
  - 5–9/13: "partial".
- **Validity**: if more than 3 blocked items have no usable detection (no red ball found, or neither candidate found), annotate "format or detection problem". The verdict is still given.

**Mechanism check** (pre-registered, decided separately from the main metric): "obstacle label correct" in blocked, §14 vs §13 (4/13), paired by family, exact McNemar.
- Definition of "obstacle label correct": every true obstacle has at least one box that meets three conditions:
  - the box centre is ≤ 20 px from it;
  - it is the true object nearest to that box;
  - the box's label is assigned to the obstacle under the §14 rules, i.e. it is not any ball's colour.
- **Verdicts**:
  - more families right only under §14 than only under §13, with p < 0.05: "the obstacle labelling errors are at least partly induced by the object-listing prompt".
  - The opposite direction with p < 0.05: "the neutral prompt makes the obstacle labels worse".
  - Otherwise: "no evidence that the obstacle labelling errors are induced by the prompt".
- With n = 13, p < 0.05 needs roughly §14 right in ≥ 10/13, with almost no families in the opposite direction.

**Secondary metrics**:
1. Label audit (§13's post hoc diagnosis, pre-registered this time): obstacle boxed, all three ball labels right, all boxes with the same label, localisation error per object class, and §14's complete label vocabulary.
2. Execution success paired by family (§14 vs §13, same rules), exact McNemar.
3. Ceiling with oracle identities: the 4B's own boxes, scan planner. §13 had 11/13.
4. Centre planner (ceiling 9/13); successes at T = 20° and T = 45°; share of alternate choices; successes in irrelevant_blocker.
5. §14's outputs scored with §13's original rules (only the substrings red, cyan, orange count), to see the effect of the synonym table.

**Branches**:
- **Main metric ≥ 10/13 and mechanism check holds**: §13's failures come from the prompt.
  - D_CONCLUSIONS conclusion 3 becomes: "precise execution needs a geometry module; with one, the 4B's perception is enough, including identities, provided the prompt does not list objects."
  - "Listing objects induces identity errors" is written up as a methodological caution.
- **Main metric ≤ 4/13**:
  - mechanism check also fails: the identity errors are not prompt-induced. §13's explanation holds: localisation is enough, identity binding is not.
  - Obstacle labels improved but execution did not: look at the new failures in the audit, e.g. wrong ball colours or missed boxes, and describe them as they are.
- **Partial**: described item by item from the audit.

**Limits of interpretation**:
- Only two prompts are compared. One greedy sample per item, n = 13, so only large effects can be detected.
- The removed list contains colour words, object nouns and "any other objects" together, so it cannot be said which part matters.
- The synonym table is my choice. Although it was fixed before the run, a different table might give different results, so the results list the complete label vocabulary.
- Planner and scoring limits as in §13: straight-line disc model, ceiling 13/13 by construction; only the propagation of perception errors is measured, not success under real physics.

## 15. Check experiment: colour words given, objects not listed (three prompts)
Fixed: 2026-12-05 11:39 (US Eastern). After all of §14's results and its post hoc diagnosis (FINDINGS §2.9), before any model run of this experiment. The user's instruction on 12-05 was "run §15". This experiment takes about 30 minutes of machine time (78 items).

**Motivation**:
- §13 (prompt lists objects): obstacle label correct 4/13, execution 4/13.
- §14 (objects not listed, no colour words either):
  - the obstacle is always called "gray" (13/13), execution 13/13;
  - but the 4B uses its own colour words: the red ball is called "pink", the cyan ball "blue", the orange ball "yellow" or "brown";
  - the 13/13 depends on the broad synonym table fixed before the run; accepting only the original words gives 4/13.
- Two open questions:
  1. **Practical**: if the allowed colour words are given in the prompt, can execution work without a synonym table?
  2. **Mechanism**: the sentence removed in §14 contains colour words, object nouns and "any other objects" together. Was §13's obstacle mislabelling caused by listing objects, or does it happen whenever the task's colour words appear in the prompt?
- Literature:
  - **UPD** (Miyai et al., ACL 2025): when the correct answer is not among the given options, VLMs often force a choice (Absent Answer Detection). Prediction: without gray, the obstacle will be put into red, cyan or orange.
  - **Fantastic Tractor-Dogs** (ICLR 2026): open-vocabulary detectors draw boxes for categories listed in the prompt but absent from the image; giving a "none of the above" exit helps. So both open arms get an exit.
  - **ROPE** (Chen et al., NeurIPS 2024): categories early in the list are hallucinated more easily. All three arms keep §13's colour order (red, cyan, orange), with gray last. Order effects are not tested here.
  - **Closed-vocabulary prompts** (choose exactly one of the given words): a common engineering practice to keep models from rephrasing (e.g. arXiv 2606.29069, VLA² arXiv 2510.14902). This experiment measures its effect on downstream execution.

**Items**: `code/detect_vocab.py items` writes `items/detect_vocab_items.jsonl`.
- 78 items = §13's 26 first frames × 3 arms, interleaved by image (the three arms of one image are adjacent); condition name I-detect-vocab-<arm>.
- All three prompts are §14's prompt with one sentence inserted after "Detect every object on the table."; the code asserts that the rest is identical word for word and that no object noun (ball, puck) appears.

| Arm | Inserted sentence | Use |
|---|---|---|
| c4 (closed, 4 words) | For the color, use exactly one of these words: red, cyan, orange, gray. | Main metric: can a closed vocabulary replace the synonym table |
| o4 (open, 4 words) | For the color, use one of these words: red, cyan, orange, gray. If an object has a different color, name that color. | Bridge: differs from c4 only in being open, and from o3 only by gray |
| o3 (open, 3 words) | For the color, use one of these words: red, cyan, orange. If an object has a different color, name that color. | Mechanism: like §13, only the task's three colours appear, but objects are not listed |

The full text of c4:

> This is a top-down view of a flat tabletop. Detect every object on the table. For the color, use exactly one of these words: red, cyan, orange, gray. Reply with JSON only, a list in this form: [{"label": "<color and type of the object>", "bbox_2d": [x1, y1, x2, y2]}, ...]

**Settings**: as in §13 and §14.
- Model: Qwen3.5-4B, bf16, MPS.
- Decoding: no thinking, greedy, at most 400 new tokens.
- Prefill ```` ```json\n[ ````.
- Output: `results/1205/qwen3.5-4b/raw_s1_detect_vocab.jsonl`; analysis written to `results/1205/detect_vocab/`.

**Label rules** (fixed before the run):
- **r15 (main rule)**: the §14 rules keeping only tier 0 of the synonym table. That is, only the three original words red, cyan and orange can assign a label to a ball; no synonym table. Otherwise as the §14 rules:
  - whole-word matching;
  - labels such as table top or shadow ignored;
  - labels containing a grey-shade word are always the obstacle;
  - labels without a ball colour word are the obstacle;
  - if several colours are named, the first is taken in the order red ball, original ball, alternate ball;
  - if one ball has several boxes, the first is used and the others dropped.
- r15 is the "tier 0 only" rule from §14's post hoc diagnosis, pre-registered this time.
- **r14 (secondary)**: the §14 rules unchanged (tiers 0–2).
- Checked in code: with tiers 0–2, the newly written rule function agrees with the §14 rules box by box on all outputs of §13 and §14.
- Planners, the 0–1000 reading and scoring as in §13.

**Baselines**: computed before this section was fixed with `code/detect_vocab.py baseline`, using only the existing outputs of §13 and §14. §13 is exactly the same under r14 and r15.

| Source | Rule | Variant | Scan planner success | Centre planner success | Obstacle boxed | Obstacle label correct | All three balls with original words | All boxes with the same label | Ceiling with oracle identities |
|---|---|---|---|---|---|---|---|---|---|
| §13 lists objects | r15 | blocked | 4/13 | 4/13 | 11/13 | 4/13 | 11/13 | 2/13 | 11/13 |
| §13 lists objects | r15 | irrelevant | 13/13 | 13/13 | 13/13 | 9/13 | 13/13 | 0/13 | 13/13 |
| §14 neutral | r15 | blocked | 4/13 | 4/13 | 13/13 | 13/13 | 1/13 | 0/13 | 13/13 |
| §14 neutral | r15 | irrelevant | 4/13 | 4/13 | 13/13 | 13/13 | 1/13 | 0/13 | 13/13 |
| §14 neutral | r14 | blocked | 13/13 | 11/13 | 13/13 | 13/13 | 13/13 | 0/13 | 13/13 |
| §14 neutral | r14 | irrelevant | 13/13 | 13/13 | 13/13 | 11/13 | 13/13 | 0/13 | 13/13 |

**Main metric**: execution success of the scan planner in blocked for arm c4 (r15, T = 30°, n = 13). The ceiling is 13/13.
- **Verdicts** (thresholds as in §13 and §14):
  - ≥ 10/13: "with a closed colour vocabulary, execution works without a synonym table".
  - ≤ 4/13: "a closed colour vocabulary cannot replace the synonym table".
  - 5–9/13: "partial".
- **Validity**: if more than 3 blocked items have no usable detection (no red ball found, or neither candidate found), annotate "format or detection problem". The verdict is still given.

**Mechanism check** (pre-registered, decided separately from the main metric): "obstacle label correct" in blocked, o3 against §13 (4/13) and against §14 (13/13), each paired by family, exact McNemar.
- "Obstacle label correct" is audited under r15: every true obstacle has at least one box that meets three conditions:
  - the box centre is ≤ 20 px from it;
  - it is the true object nearest to that box;
  - the box's label contains none of red, cyan, orange (assigned to the obstacle under r15).
- So if o3 calls the obstacle a word outside the list (e.g. "blue", "silver"), the label counts as correct: it was not put into a listed colour. Results under r14 are reported separately.
- **Verdicts** (significant means p < 0.05 with a consistent direction):
  - o3 significantly better than §13 and not significantly different from §14: "§13's obstacle mislabelling comes mainly from listing objects, not from the colour words themselves".
  - o3 significantly worse than §14 and not significantly different from §13: "giving only the task's colour words (without gray) is enough for the obstacle to be mislabelled". If it is also significantly worse than §13, add "and worse than listing objects".
  - Both significant: "listing objects and colour words both play a part".
  - Neither significant: "cannot be separated".
- Power: o3 can be significantly better than §13 only at about ≥ 10/13, and significantly worse than §14 only at ≤ 7/13. 8–9/13 would most likely give "cannot be separated".

**Secondary metrics**:
1. Whether gray is given: o4 vs o3 on obstacle label correct, paired by family.
2. Whether the ball names align with the task: all three balls called by the task's original words (r15 audit). Each arm against §14 (1/13), paired by family.
3. How well the closed vocabulary is followed: the number of labels containing none of red, cyan, orange, gray.
4. Execution of each §15 arm without the synonym table (r15) against §14 with it (r14, 13/13), paired by family.
5. Other:
   - ceiling with oracle identities;
   - centre planner (ceiling 9/13);
   - successes at T = 20° and T = 45°, share of alternate choices;
   - results in irrelevant_blocker;
   - each arm's results under r14;
   - localisation errors;
   - what each true object is called (as in Table 1 of §14's post hoc diagnosis, pre-registered this time).

**Branches**:
- **c4 ≥ 10/13**: the modular pipeline does not need a hand-written synonym table, only knowledge of which colours are in the scene, which the designer has anyway.
  - The reference baseline in D_CONCLUSIONS becomes "VLM detection (colour words in the prompt) + code geometry", noting that it needs less prior knowledge than a synonym table.
- **c4 ≤ 4/13**: look at the audit and describe the cause as it is, e.g. the closed vocabulary forcing the obstacle or a ball into a wrong colour. Then the synonym table (or neutral prompt + mapping) is still necessary.
- The **mechanism check**'s verdict goes into FINDINGS §2.9, stating which part of the sentence removed in §14 matters.

**Limits of interpretation**:
- Each arm has only one prompt, one wording and one colour order. One greedy sample per item, n = 13, so only large effects can be detected.
- o3 differs from §13 in more than "whether object nouns are present":
  - o3's exit sentence ("If an object has a different color, name that color.") is worded differently from §13's "and any other objects";
  - o3 says "here is a vocabulary", while §13 "lists the objects in the scene", which is a different register.
  - So the mechanism check distinguishes two ways of prompting: "listing objects" (nouns, definite articles and "any other objects") vs "giving a vocabulary of the task's colours". It cannot pin the effect on a single word.
- c4 and o4 give gray, which tells the model the obstacle's colour. This is prior knowledge of the scene palette; the synonym table encodes such a prior too.
- Planner and scoring limits as in §13: straight-line disc model, ceiling 13/13 by construction.

## 16. Check experiment: another model (Qwen3.5-0.8B), replicating "listing objects causes the obstacle to be mislabelled"
Fixed: 2026-12-05 12:58 (US Eastern). After all of §15's results (FINDINGS §2.10), before any run of this experiment on the test items. The user's instruction on 12-05 was "run §16". This experiment takes about 15 minutes of machine time (104 items).

**Motivation**:
- §13–§15 were done only on Qwen3.5-4B. The key comparison: with the same three colour words red, cyan and orange present, the obstacle label is correct in 4/13 when the prompt lists objects (§13), and in 13/13 when it does not (§15 o3); paired by family 9 vs 0, p = 0.004.
- The methodological recommendation that follows and goes into the paper ("give the allowed words; do not list the expected objects") so far rests on one model. This experiment tests whether it replicates on a second model.
- Literature: ROPE (Chen et al., NeurIPS 2024) reports hallucinations induced by candidate category lists across several models. The search found no clear result on the direction of model scale, so no direction is assumed.

**Model**: Qwen3.5-0.8B (local `models/Qwen3.5-0.8B`).
- Why this one: same family as the 4B, with the same bbox_2d output format (0–1000). The other local model, Gemma-4-E2B, uses a different box format and is not tested here.
- So this is a replication on a smaller model of the same family, not a generalisation across families.

**Smoke test** (done before this section was fixed, using only images outside the test set):
- 2 factual first frames (scene_01, scene_06) × the §13 and o3 prompts, 4 items in total. The test set uses only blocked and irrelevant_blocker, not factual.
  - Items: `items/detect_xmodel_smoke_items.jsonl`; output: `results/smoke_1205_xmodel/`.
- Results:
  - all 4 items give parsable JSON, 3 boxes each.
  - Read as 0–1000, box centres are a median of about 2 px from the true objects; read as pixels, about 260–290 px. So the 0.8B also uses the 0–1000 convention, and this experiment reads 0–1000.
  - About 7 seconds per item.
- The factual images have no obstacle, so the smoke test does not touch the main metric.

**Items**: `code/detect_xmodel.py items` writes `items/detect_xmodel_items.jsonl`.
- 104 items = 26 test first frames (as in §13) × 4 prompts, interleaved by image.
- The four prompts are word for word the ones used with the 4B, and so are the images; checked in code:

| Code | Source | Gist of the prompt |
|---|---|---|
| s13 | §13 | Lists objects: "...: the red ball, the cyan ball, the orange ball, and any other objects." |
| s14 | §14 | Neutral: no object list and no colour words |
| o3 | §15 o3 | Only red, cyan, orange given; other colours allowed; objects not listed |
| c4 | §15 c4 | Only red, cyan, orange, gray allowed; objects not listed |

**Settings**: as in §13–§15, only the model changes.
- Decoding: no thinking, greedy, at most 400 new tokens; prefill ```` ```json\n[ ````.
- Output: `results/1205/qwen3.5-0.8b/raw_s1_detect_xmodel.jsonl`; analysis written to `results/1205/detect_xmodel/`.

**Rules**: as in §15.
- Main rule r15: only the three original words red, cyan, orange count.
- Secondary rule r14: §14's synonym table.
- Planners, scoring and the 20 px matching distance unchanged.

**The 4B's reference numbers**: computed before this section was fixed with `code/detect_xmodel.py baseline` from the outputs of §13–§15.

| Prompt | Variant | Obstacle boxed | Obstacle label correct | All three balls with original words | Execution (r15) | Execution (r14) | Ceiling with oracle identities |
|---|---|---|---|---|---|---|---|
| §13 lists objects | blocked | 11/13 | 4/13 | 11/13 | 4/13 | 4/13 | 11/13 |
| §13 lists objects | irrelevant | 13/13 | 9/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| §14 neutral | blocked | 13/13 | 13/13 | 1/13 | 4/13 | 13/13 | 13/13 |
| §14 neutral | irrelevant | 13/13 | 13/13 | 1/13 | 4/13 | 13/13 | 13/13 |
| §15 o3 | blocked | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| §15 o3 | irrelevant | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| §15 c4 | blocked | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| §15 c4 | irrelevant | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 |

**Main metric**: the 0.8B's "obstacle label correct" in blocked (r15 audit, defined as in §15), o3 prompt against §13 prompt, paired by family, exact McNemar.
- **Verdicts**:
  - more families right under o3 than under §13, with p < 0.05: "replicated on the 0.8B: listing objects induces obstacle mislabelling".
  - The opposite direction with p < 0.05: "opposite direction on the 0.8B: obstacle labels are more often right when objects are listed".
  - Otherwise: "not replicated on the 0.8B (difference not significant)", with the reasons annotated under the conditions below.
- **Annotations** (pre-registered):
  - if under either prompt the obstacle is boxed (box centre ≤ 20 px) in fewer than 9/13 blocked families: annotate "the 0.8B misses the obstacle too often, so the verdict carries limited information".
  - Not significant, with obstacle label correct ≥ 10/13 under both prompts: annotate "the 0.8B rarely mislabels even when objects are listed; the effect may be specific to the 4B".
  - Not significant, with both ≤ 3/13: annotate "the 0.8B cannot label the obstacle correctly under either prompt".
- **Power**: with n = 13, p < 0.05 needs at least 6 vs 0 or 8 vs 1 discordant families.

**Secondary metrics**:
1. §15's four-way verdict applied to the 0.8B: o3 vs §13 and o3 vs §14, rules as in §15.
2. **Practical**: the 0.8B's blocked execution success with the c4 prompt (r15, scan planner, T = 30°).
   - ≥ 10/13: "0.8B detection + colour words + code geometry can execute";
   - ≤ 4/13: "cannot execute";
   - otherwise: "partial".
3. A two-model comparison table. For each prompt: obstacle boxed, obstacle label correct, all three balls with original words, execution under both rules, ceiling with oracle identities.
4. Other aspects of the 0.8B:
   - number and precision of boxes;
   - duplicate boxes, all boxes with the same label;
   - what each true object is called;
   - execution at each tolerance;
   - results in irrelevant_blocker.

**Branches**:
- **Replicated**: the evidence for the methodological recommendation extends to two sizes of the same family. FINDINGS and D_CONCLUSIONS state "holds on Qwen3.5 4B and 0.8B", noting that other families were not tested.
- **Not replicated, and the 0.8B rarely mislabels even when objects are listed**: the effect may be specific to the 4B. The paper restricts the recommendation to "observed on Qwen3.5-4B".
- **Not replicated, and the 0.8B detects too poorly**: the 0.8B cannot serve as a perception module, so the replication question cannot be answered; reported as it is.
- **Opposite direction**: reported as it is; the recommendation must be qualified.
- The practical verdict affects only the sentence on "how large a VLM the modular baseline needs".

**Limits of interpretation**:
- Two models of the same family, not a generalisation across families.
- One greedy sample per item, n = 13; one wording per prompt.
- The smoke test ran the 0.8B 4 times before this section was fixed, but only on images outside the test set.
- Planner and scoring limits as in §13: straight-line disc model.

## 17. Completing the four variants, and extracting structured relations automatically from the detection boxes (an automatic version of RQ3)
Fixed: 2026-12-05 13:59 (US Eastern). After all of §16's results, before any model run of this experiment. The user's instruction on 12-05 was "list everything, then run"; this experiment is P0-1 of the delivery checklist `D_DELIVERY_PLAN.md`. About 30 minutes of machine time (4B 52 items, 0.8B 78 items).

**Why (two gaps in the paper)**:
1. **Extraction accuracy for the automatic version of RQ3**.
   - The 11-07 plan requires two versions of the "structured initial relations": oracle and automatically extracted, with the accuracy of the automatic extraction reported. C is responsible, with D checking.
   - Our detection pipeline is itself an automatic extractor.
   - Question: using only the first frame, plus the target coordinates already present in the GF inputs, can "the VLM's boxes + A's corridor rule" reproduce A's oracle relations?
2. **Preserve for the modular baseline**.
   - §13–§16 ran only blocked and irrelevant_blocker.
   - The main table has two columns: Effect (switch to the alternate when blocked) and Preserve (keep the original ball in the other three variants).
   - A reference row needs the same columns as the main table, so factual and visual_change have to be added.
3. In passing, answer the question left by §16: does the 0.8B rely on "gray being in the vocabulary" or on "the vocabulary being closed"?

**What was known before this section was fixed**:
- Outputs already seen:
  - the 4B's c4 and o4 outputs on blocked and irrelevant_blocker (§15): the obstacle always boxed and always called "gray", median box error about 0.9 px;
  - the 0.8B's c4 and o3 outputs on these two variants (§16).
  - So the 4B's blocked and irrelevant half of M1 is roughly predictable. The new information is mainly in factual, visual_change and the 0.8B.
- A's relations have large margins. Computed on true positions:
  - a blocking obstacle reaches about 46 px into the corridor;
  - irrelevant obstacles are at least 57 px from the corridor;
  - balls are at least 46 px from other corridors.
  - So M1 tests "every object boxed, no extra boxes", not box precision.

**Prompts**: all are §14's prompt with one sentence inserted after "Detect every object on the table.".

| Code | Use | Inserted sentence |
|---|---|---|
| o4 | M1 main metric: the same prompt for all variants | For the color, use one of these words: red, cyan, orange, gray. If an object has a different color, name that color. (verbatim from §15 o4) |
| c4 | M2: factual, blocked, irrelevant_blocker | For the color, use exactly one of these words: red, cyan, orange, gray. (verbatim from §15 c4) |
| c4v | M2: visual_change | For the color, use exactly one of these words: pink, purple, orange, gray. |

- c4v is c4 with red and cyan replaced by the colours of visual_change.
  - These three words come from the visual_change colour names fixed in study 1 (colors in `items/s1_items.jsonl`): target pink, the recoloured candidate purple, the other orange. They were not picked after looking at the images.
  - Code assertion: c4v differs from c4 only by these two words.
- Which cells are newly run and which are reused:

| Model | o4 | c4 / c4v |
|---|---|---|
| 4B | New runs for factual and visual_change; blocked and irrelevant reuse §15's outputs | New runs for factual (c4) and visual_change (c4v); blocked and irrelevant reuse §15's outputs |
| 0.8B | New runs for all four variants | New runs for factual (c4) and visual_change (c4v); blocked and irrelevant reuse §16's outputs |

- Items: `code/detect_rel.py items` writes two files, interleaved by image:
  - `items/detect_rel_items_4b.jsonl` (52 items);
  - `items/detect_rel_items_08b.jsonl` (78 items).
- Settings as in §13–§16:
  - no thinking, greedy, at most 400 new tokens;
  - prefill ```` ```json\n[ ````;
  - boxes read as 0–1000.
- Output: `results/1205/<model>/raw_s1_detect_rel.jsonl`; analysis written to `results/1205/detect_rel/`.
- No separate smoke test: the pipeline is the same as in §15 and §16, and c4v changes only two words. The factual images of scene_01 and scene_06 were shown to the 0.8B in §16's smoke test (s13 and o3 prompts) and now enter the test set.

**M1: automatic relation extraction (main metric, RQ3)**
- **Extraction rule**: labels are not used.
  1. Drop boxes whose label contains words like table or shadow (as in §14).
  2. A box whose centre is < 15 px from an already kept box is a duplicate and is dropped. True objects are at least 81.5 px apart pairwise.
  3. The box nearest to the target coordinates in the GF input, and ≤ 20 px from them, is the target. If there is no such box, both rows of this variant count as wrong ("target not found").
  4. Every other box is an object. Which other objects block its straight corridor to the target is computed with the rule A used to export the oracle: the distance from a third object's centre to the segment, minus both radii, ≤ 0 means blocked. The radius is the mean of the box's half-width and half-height.
- **Scoring**: against A's 104 rows (52 variants × original ball, alternate ball).
  - Each row matches the true candidate to the nearest extracted object within ≤ 20 px. No match counts as wrong ("missed box").
  - When matched, the blocking objects are matched one by one to the nearest true object (≤ 20 px); those without a match are recorded as "extra".
  - A row is right only if both "clear or not" and "blocked by what" agree with the oracle.
- **Checks before this section was fixed**:
  - on true positions, this rule agrees with `oracle_relations_for_C.csv` 104/104;
  - the target coordinates coincide with the oracle's target centres (0 px).
- **Report**:
  - how many of the 13 blocked rows are right; how many of the 91 clear rows are wrong;
  - the total out of 104, against the trivial extractor that always says clear (0/13, 0/91, 91/104);
  - the development set (56 rows) and the held-out set (48 rows) separately;
  - error types.
- **Verdicts** (4B, o4):
  - blocked rows ≥ 12/13 and clear rows wrong ≤ 2/91: "VLM boxes + the corridor rule can replace the oracle relations (on A's scenes)".
  - Blocked rows ≤ 9/13, or clear rows wrong ≥ 9/91: "cannot replace".
  - Otherwise: "partial", described by error type.
- The same verdict is applied to the 0.8B's o4 and to both models' c4/c4v, as secondary results.

**M2: Effect and Preserve of the modular baseline**
- **Pipeline**: the boxes from c4 / c4v, rule r17, §13's scan planner.
  - r17: only the item's three colour words count, whole-word matching; grey-shade words mean the obstacle; otherwise as r15.
  - For items with red, cyan and orange, r17 is the same as r15. Checked box by box on the 182 outputs of §15 and §16.
- **Metrics**: which ball is chosen in each variant, and whether execution succeeds (T = 30°).
  - Preserve: the original ball chosen in factual, irrelevant_blocker and visual_change;
  - Effect: the alternate chosen in blocked.
- **Ceilings on true positions** (computed before this section was fixed):
  - factual, irrelevant, visual: original ball chosen 13/13 each, execution 13/13;
  - blocked: alternate chosen 13/13, execution 13/13 (11/13 at T = 20°).
- **Verdicts** (4B):
  - original ball chosen in the three variants ≥ 36/39 in total and blocked execution ≥ 12/13: "the modular baseline achieves Effect and Preserve together".
  - Original ball chosen ≤ 29/39: "Preserve does not hold".
  - Otherwise: "partial".
  - The 4B's blocked and irrelevant are known (§15: execution 13/13 in both); the new information is in factual and visual_change.
- The 0.8B is reported the same way, as a secondary result.

**M3: the 0.8B's o4 (the question left by §16)**
- Metric: "obstacle label correct" in blocked (r15 audit, defined as in §15). Paired by family, exact McNemar:
  - o4 vs c4 (§16, 13/13);
  - o4 vs o3 (§16, 0/13).
- **Verdicts**:
  - o4 ≥ 10/13: "the 0.8B relies on gray being in the vocabulary; it does not need a closed vocabulary";
  - o4 ≤ 4/13: "giving gray is not enough; closing the vocabulary also matters";
  - otherwise: "partial".

**Secondary metrics**:
1. c4v's labels on visual_change: whether all three balls are called by the item's colour words (pink, purple, orange). This tests §15's recipe (a vocabulary covering the colours of all objects) on a new palette.
2. What o4 calls the recoloured ball in visual_change; what each true object is called (as in §15).
3. Boxes: boxes per image, duplicate boxes, extra boxes (> 20 px from every true object), localisation errors.
4. Execution at T = 20° and 45°; ceiling with oracle identities.

**Branches**:
- **M1 verdict "can replace"**: the automatic version of RQ3 in the paper can use "VLM boxes + A's corridor rule", handed to C. Also state that A's scenes have large margins, so this conclusion cannot be extrapolated to scenes with small margins.
- **M1 verdict "cannot replace" or "partial"**: state the reasons by error type (missed boxes, extra boxes, wrong target). The automatic version then follows the 11-07 plan's fallback, as a feasibility analysis.
- **M2**: the results go into the reference table in D_CONCLUSIONS §5.3, with a Preserve column added.
- **M3**: written into FINDINGS §2.11 under the open questions.

**Limits of interpretation**:
- A's relation margins are ≥ 46 px, so M1 tests only whether detection is complete, not its precision; corridors are straight lines only.
- The target coordinates come from the GF input, so the extractor knows which object is the target. This is the same information GF gets.
- One greedy sample per item; one wording per prompt.
- c4v needs to know the visual_change palette, which is the designer's prior; o4 does not.
- The 4B's blocked and irrelevant parts had already been seen (see above).

## 18. Replication: §11 with a different random seed (delivery checklist P1-1)
Fixed: 2026-12-05 23:40 (US Eastern), before any run of this experiment. §11's result (alternate chosen in blocked 12/13) and §12's result (7/13 on the same first frames with the numeric-angle format) were both known when this section was fixed.

**Motivation**:
- The headline number of conclusion 2 is §11's "with reasoning, alternate chosen in blocked 12/13". It is one sampled answer per item (temperature 1.0), and 19/26 items were forced to stop at the budget.
- With the numeric-angle format, §12 got only 7/13 (same-family pairs 6 vs 1, p = 0.125), not a replication. But §12 changed the output format, so it cannot separate the effect of the format from §11's sampling having been lucky.
- This experiment changes only the random seed and keeps everything else identical to §11. The question: under the same conditions, does §11's 12/13 replicate? Reviewers will certainly ask this (`D_DELIVERY_PLAN.md` P1-1).

**Items and settings**: exactly as in §11, only the seed changes.
- Items: `items/think_items.jsonl`, 26 items (blocked and irrelevant alternating by family), file sha256 `ab06baf6…92990`, the same file as in §11's run.
- Qwen3.5-4B, thinking on, MPS, bf16; torch 2.7.1, transformers 5.8.1, the same as in §11's run_meta.
- The README's thinking sampling (temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5); reasoning budget 4096 tokens, with a forced stop at the budget by inserting the stop sentence, as Qwen does; answer budget 128 tokens.
- Seed: `--seed 1205` (§11 used the default 1204). Each item's seed = sha256(f"{seed}:{item_id}"), so every item gets an independent new seed.
- Command: `run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/think_items.jsonl --out vlm_qa/results/1205 --thinking --think-budget 4096 --answer-budget 128 --sampling qwen-think --force-answer --tag s1_think4096_s2 --seed 1205`.
- Outputs: `results/1205/qwen3.5-4b/raw_s1_think4096_s2.jsonl` and `run_meta_s1_think4096_s2.json`. §11's files are left untouched.
- Parsing and scoring as in §11: only the first JSON after `</think>` is read; no `</think>` or a parse failure counts as wrong. The analysis code `code/think_rep.py` was written before the run and self-tested on §11's outputs (feeding §11 in as the "new seed" must reproduce §11's numbers item by item).

**Decision rules** (the same thresholds as §11, applied to the new seed):
- Main metric: the number k of blocked items in which the new seed chooses the alternate (n = 13). Specificity = k/13 − the share of alternate choices in irrelevant.
- **Verdict "replicated"**: k ≥ 11 and specificity ≥ 0.3.
- **Verdict "not replicated"**: k ≤ 7.
- **Otherwise "partially replicated"**.
- Discriminating power of this rule (items independent, all with the same true probability p): the probability of "replicated" is 0.92 at p = 0.92, 0.50 at p = 0.8 and 0.06 at p = 0.6. The probability of "not replicated" is 0.03 at p = 0.8 and 0.43 at p = 0.6. So "partially replicated" would not mean §11 was wrong, but that the true rate may be around 0.7–0.8.

**Secondary metrics** (pre-registered, mainly descriptive):
1. Both seeds pooled: alternate chosen in blocked (12 + k)/26, with a Wilson 95% interval; the same for irrelevant; pooled specificity.
2. Per-family agreement: whether the two seeds make the same choice in the same family, reported as x/13 for blocked and irrelevant each; the number of blocked families in which both seeds choose the alternate.
3. Any systematic difference between the seeds: alternate chosen in blocked, paired by family, exact McNemar.
4. Paired by family with the greedy no-thinking run (same items, alternate chosen in blocked 4/13, legal action 3/13): exact McNemar, measured as in §11.
5. Legal direction and legal action (≤ 45°), measured as in §11, descriptive only. 8 directions cannot execute successfully in blocked (§2.6), so no execution analysis is done.
6. Validity: the number of items forced to stop, the lengths of reasoning that finished naturally within the budget, mean time per item. If more than half the items are forced to stop, annotate "the budget was not enough for the reasoning to finish" as in §11; the verdict is still given.
7. Exploratory: the number of items whose reasoning contains the strict keywords (block / obstruct / in the way), the same measure as in §11's addendum.

**How it goes into the paper**: both seeds' results are reported, without picking.
- Replicated: conclusion 2 says "two independent sampling seeds give 12/13 and k/13", with a Wilson interval for the pooled share.
- Partially replicated or not replicated: conclusion 2 is rewritten as "reasoning raises the probability of the right choice, but a single sample is unstable"; the headline number becomes the pooled share of both seeds, and the limitations say so. §12's 7/13 goes into the same discussion.

**Running and validity**:
- Preconditions: the laptop on mains power with the lid open. Closing the lid pauses the run; `caffeinate` cannot prevent lid-close sleep. No other MPS job during the run.
- §11 averaged 14.6 minutes per item, so about 6.5 hours in total. If the run has not finished by 09:00 on 12-06, only the families with both blocked and irrelevant completed are analysed, marked as incomplete.

**Limits of interpretation**:
- The two seeds still share the model, the prompt and the budget; only sampling variation is tested, not variation in wording or budget.
- One sample per item per seed, n = 13. The classification of the reasoning texts is still non-blind and descriptive only.

## 19. Robustness experiment: the detection pipeline with 5 sampling seeds (delivery checklist P1-3)
Fixed: 2026-12-07 01:45 (US Eastern). After all results of §13–§18, before any run of this experiment on the test items. The user's instruction on 12-07 was "start the P1 hardening". Machine time about 2 hours (4B 260 items, 0.8B 260 items).

**Motivation**:
- The modular-baseline numbers in conclusion 3 (VLM detection + colour words + code geometry) all come from one greedy sample per item:
  - 4B blocked execution 13/13 (§15);
  - in the other three variants, original ball chosen 39/39, execution 39/39 (§17 M2);
  - relations extracted automatically from the same boxes 104/104 (the c4 / c4v rows of §17 M1).
- Reviewers will ask: greedy decoding is only one way of decoding. With the sampling recommended on the model card and a few seeds, do the results still hold (`D_DELIVERY_PLAN.md` P1-3)?
- Greedy output is deterministic, and running it again gives no new information, so this time sampling is used.

**Items**: `code/detect_seeds.py items` generates `items/detect_seeds_items.jsonl`, 52 items, i.e. A's 13 families × 4 variants.
- factual, blocked and irrelevant_blocker use c4; visual_change uses c4v (all as in §17).
- A code assertion: the prompts, images and palettes are identical, character for character, to the 104 greedy items of §15–§17.

**Settings**:
- Models: Qwen3.5-4B (main) and Qwen3.5-0.8B (secondary); bf16, MPS.
- Thinking off, at most 400 new tokens, prefill ```` ```json\n[ ````, boxes read on 0–1000.
- Decoding: the sampling the Qwen3.5 README recommends for instruct (non-thinking) mode on general tasks, i.e. temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0.
  - Implemented as `run_vlm.py --sampling qwen-instruct`, newly added on 12-07.
  - The processing order is penalty → temperature → top-k → top-p, the same as in vLLM.
  - On 200 sets of random logits it agrees with a reference implementation written from the definitions; the original thinking sampling path is unchanged item by item (unit test `code/test_sampler.py`).
- Seeds: 1207, 1208, 1209, 1210, 1211. Each item's seed = sha256(f"{seed}:{item_id}").
- Command (once per model × seed): `run_vlm.py --model-dir vlm_qa/models/<model> --name <name> --items vlm_qa/items/detect_seeds_items.jsonl --out vlm_qa/results/1207 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --sampling qwen-instruct --seed <seed> --tag s1_detect_seed<seed>`.
- Outputs: `results/1207/<model>/raw_s1_detect_seed<seed>.jsonl`; the analysis writes to `results/1207/detect_seeds/`.
- Smoke test (done before this section was fixed):
  - on a depth2d image that is not in the test set (`cwm_d/depth2d/results/1203/human_baseline/images/q01.png`); two seeds for the 0.8B, one seed for the 4B.
  - All outputs parse, and the two seeds' outputs differ; about 7 seconds per item for the 0.8B, about 15 seconds for the 4B.
  - Outputs in `results/smoke_1207_seeds/`.
- The analysis code `code/detect_seeds.py analyze` was written before the run and self-tested: feeding the greedy outputs in as each seed's outputs gives §17's numbers item by item.
  - 4B: blocked execution 13/13, original ball chosen 39/39, execution 39/39, relations 104/104;
  - 0.8B: 12/13, 39/39, 38/39, 89/104.

**Greedy reference** (computed with `detect_seeds.py baseline` before this section was fixed; the same as §17):

| Model | blocked alternate chosen | blocked execution T=20° / 30° / 45° | other three: original ball chosen | other three: execution | relation extraction | blocked rows | errors on clear rows | obstacle label (blocked / irrelevant) | all three balls named right | median box error |
|---|---|---|---|---|---|---|---|---|---|---|
| 4B | 13/13 | 13 / 13 / 13 | 39/39 | 39/39 | 104/104 | 13/13 | 0/91 | 13/13 / 13/13 | 52/52 | 0.96 px |
| 0.8B | 13/13 | 11 / 12 / 12 | 39/39 | 38/39 | 89/104 | 12/13 | 14/91 | 13/13 / 13/13 | 41/52 | 1.98 px |

**Main metric**: the 4B's execution success on blocked (rule r17, scan planner, T = 30°), 5 seeds pooled, n = 65.
- **Verdicts**:
  - ≥ 59/65: "still robust under sampling: the greedy 13/13 is not a lucky single decoding".
  - ≤ 45/65: "the greedy 13/13 overestimates the performance under sampling".
  - Otherwise: "partial: execution drops somewhat under sampling".
- Discriminating power, treating the 65 runs as independent with the same true success rate p:
  - probability of "robust": 0.96 at p = 0.95, 0.74 at p = 0.92, 0.52 at p = 0.9, 0.13 at p = 0.85;
  - probability of "overestimates": 0.03 at p = 0.8, 0.17 at p = 0.75, 0.49 at p = 0.7.
- A family appears 5 times over the 5 seeds, and these are not independent samples. So per-family stability is reported as well: how many times each family succeeds over the 5 seeds.

**Secondary metrics** (pre-registered, mainly descriptive):
1. Per seed: blocked alternate chosen, execution (T = 20°, 30°, 45°); in the other three variants, original ball chosen (Preserve) and execution. §17's M2 decision rule is given seed by seed.
2. Relation extraction: from the c4 / c4v boxes, by §17 M1's rule (labels not used). Each seed reports the total /104, blocked rows /13, errors on clear rows /91; §17's M1 decision rule is given seed by seed. Greedy is 104/104.
3. Labels: obstacle label correct in blocked and irrelevant; all three balls called by the item's colour words.
4. Boxes: the number of outputs with no boxes parsed; the median localisation error.
5. Failure types:
   - label: succeeds with the model's own boxes when the identities are swapped for oracle ones;
   - box: fails even with oracle identities;
   - no_boxes: no boxes parsed.
   - Also reported: whether a failure chose the wrong ball, or chose the right ball but did not push accurately.
6. Each seed vs greedy: blocked execution paired by family, exact McNemar.
7. The share of outputs identical, character for character, to the greedy output, i.e. how much sampling actually changed.
8. The same metrics for the 0.8B; the main verdict's thresholds are also applied to the 0.8B, as a secondary result (greedy is 12/13).

**Branches**:
- **Robust**: the paper and D_CONCLUSIONS say "greedy 13/13; with the sampling recommended on the model card and 5 seeds, x/65". The limitation "one greedy sample per item" is changed to "sampling variation tested".
- **Partial or overestimates**: the headline number becomes the pooled share under sampling, with the reasons given by failure type.
  - If the failures are mainly of the label or box type, one more pre-registered diagnostic is run: the same 13 blocked items × 5 seeds with presence_penalty set to 0, everything else unchanged (about 25 minutes). This separates the effect of the sampling temperature from that of the presence penalty. presence_penalty lowers tokens that have already appeared, including the digits in coordinates and repeated colour words.
  - The diagnostic runs only in this branch.
- The 0.8B's result affects only the sentence on "how large a VLM the modular baseline needs".

**Limits of interpretation**:
- Only sampling variation is tested. The prompt wording, the images and the model family are unchanged; cross-family is P1-4.
- presence_penalty 1.5 is the model card's recommendation for instruct mode, so it is used as is. Its separate effect on detection outputs is not tested in this experiment (unless the diagnostic branch above is reached).
- Planner and scoring limits as in §13: the straight-line disc model. Real physics is P1-2.
- Only 13 families; the 5 runs of a family are not independent.

**Running**:
- Laptop on mains power, lid open. The 4B runs first (5 seeds in turn), then the 0.8B.
- No other MPS job during the run. P1-2's Blender rigid-body simulation uses only the CPU and will be developed in parallel, which may slow this experiment slightly.

## 20. Validation experiment: aiming windows under real rigid-body physics (delivery checklist P1-2)
Fixed: 2026-12-07 01:54 (US Eastern; corrected at 02:13 on 12-07: originally written as 01:55, but by the file time it was actually 01:54; the main run started at 01:54:50). After FINDINGS §2.6's geometric analysis, before the main run of this experiment. Before this section was fixed, a prototype was run on one candidate of the test set (scene_01 blocked's alternate); see "Known before this section was fixed" below. The user's instruction on 12-07 was "start the P1 hardening". Machine time about 10 minutes: 4 settings in parallel, about 88,000 pushes in total.

**Motivation**:
- Conclusion 3 (D_CONCLUSIONS §4, FINDINGS §2.6, the paper's Fig. C) makes four claims:
  - the alternate in blocked items has a success window only 1.6–5.8° wide (median 4.9°);
  - this is about half the factual original ball's window (9.2–15.3°);
  - with 8-direction actions, nothing succeeds in blocked;
  - the blocked original ball has no straight push that hits the red ball first.
- These all come from the straight-line disc model (`make_fp_handoff.straight_push`, margin 0): the pushed ball moves in a straight line, and the red ball leaves along the line joining the two centres; friction, rolling, restitution and 3D contact are ignored.
- Reviewers will ask: are the windows still this narrow under real physics (`D_DELIVERY_PLAN.md` P1-2)?
- A's 52 .blend files already have rigid-body parameters set (A's `build_blender_scene.py`):
  - balls and pucks: mass 1, friction 0.55, restitution 0.65;
  - table: friction 0.8;
  - obstacles: fixed cylinders, friction 0.5;
  - Bullet at 240 steps per second (24 fps × 10 substeps).
- A's script itself notes that these files are "a bridge for rendering, not validated physics". This experiment uses these parameters without tuning them.

**Known before this section was fixed** (prototype: scene_01 blocked's alternate, geometric window 13.5–18.8°):
- The same push run twice gives bit-identical results (Bullet is deterministic).
- With all friction set to 0, Bullet's red-ball direction differs from the geometric model's by only 0.3–0.4°: aiming at the window centre 16.15° gives 4.40° vs 4.66°; aiming at 12.5° gives 40.17° vs 39.81°.
- With A's friction at speed 8, pushing 1° outside the window (12.5°), the red ball's direction is 28.4°, against 39.8° in the geometric model.
  - Friction between the balls drags the red ball about 11° toward the direction in which the pushed ball travels, i.e. "collision-induced throw" (throw).
  - At speed 12 it is 33.5°; at speed 4, 29.9°.
- So the windows are expected to widen and shift under A's settings. By how much is what this experiment measures.
- About 0.02 seconds per push.

**Method**: `code/bullet_push.py`, run in the bpy environment (`cwm_d/.venv_bpy`, bpy 5.0.1).
- Open A's .blend with embedded scripts disabled.
- Keep A's Bullet step (1/240 s), but read the state at every step: fps changed to 240, substeps to 1.
- Put the dynamic objects on the table surface. A's script leaves them floating 3 px above it; only the height is changed here.
- The pushed object is first an animated (kinematic) object, moving 2 steps in direction θ at speed v, then released; Bullet keeps its velocity. θ follows the geometric model's convention: 0 = right, 90 = up.
- Recorded:
  - the object hit first: the horizontal distance between centres ≤ the sum of the two radii + 1 px, or (for a dynamic object) a horizontal movement of more than 0.5 px;
  - the direction of the red ball's displacement when it is 20 px from its start (dir_020, main metric), and at 50 px (dir_050, secondary);
  - the pushed object's direction deviation and speed before contact.
- Success (tolerance T): the object hit first is the red ball, and dir_020 is within T of the target direction. The definition is the same as in the geometric model, except that the direction comes from the physics simulation.

**Four settings**:

| Setting | Friction | Speed (units/s; 1 unit = 100 px) | Purpose |
|---|---|---|---|
| A8 | A's parameters | 8 | Main verdict |
| F0 | All set to 0 | 8 | Pipeline check: should reproduce the geometric model |
| A4 | A's parameters | 4 | Speed sensitivity. A puck may not reach the red ball; counted as a failure as it is |
| A12 | A's parameters | 12 | Speed sensitivity |

- Why speed 8 for the main setting: a puck sliding on the table decelerates at about 4.3 units/s² (friction 0.55 × 0.8), so at speed 8 it slides about 7.4 units, farther than any candidate's distance to the red ball in the frame. A ball slides first and then rolls, at about 5.7 units/s once rolling.

**Pushes**: generated by `code/bullet_windows.py jobs`, about 22,000 per setting.
- **Scan**: the blocked alternate and original ball, and the factual original ball and alternate; 13 families × 4 = 52 candidates.
  - For each candidate, take the geometric model's range of angles that "hit the red ball first", widen it by 3° on each side, in steps of 0.05°.
  - For candidates without such a range (the blocked original ball), use the range with the obstacle removed.
  - Checked: the geometric windows recomputed on these scan ranges are identical, one by one, to the 52 × 3 numbers from `action_precision.py`; no geometric window touches the edge of its scan range.
- **8 directions**: 8 pushes for each of the 52 candidates above.
- **The planners' pushes** (only in A8 and F0):
  - oracle scan planner, 52 pushes;
  - the 4B's and the 0.8B's modular baseline (greedy, §15–§17), 52 pushes each;
  - §12's numeric angles: thinking 26, direct answer 26, greedy without thinking 10.
- **Self-test of the analysis code**: feeding the geometric model's results to `analyze` disguised as Bullet output, every item agrees with the geometric model, and the verdicts are correct.

**Main metric**: under A8, the width of the blocked alternate's largest contiguous success interval (T = 30°), median over the 13 families. The geometric model gives 4.9° (1.6–5.8°).
- **Verdicts** (claim A: blocked items need aiming precision of a few degrees):
  - median ≤ 8°: "holds: under rigid-body physics, aiming precision of a few degrees is still needed".
  - median > 12°: "does not hold: under rigid-body physics the windows are clearly wider".
  - Otherwise: "partial: the windows widen, but are still around ten degrees".

**Other pre-registered verdicts** (given for every setting; A8 decides):
- Claim B (the alternate's window is narrower than the original ball's): families in factual where the alternate's window is smaller than the original's ≥ 11/13, "holds"; ≤ 7/13, "does not hold"; otherwise "partial". The geometric model gives 13/13.
- Claim C (the 8-direction grid cannot succeed in blocked): families where any direction succeeds for the blocked alternate 0/13, "holds"; ≥ 3/13, "does not hold"; otherwise "partial". The geometric model gives 0/13.
- Claim D (design check: the blocked original ball has no push that hits the red ball first): 0/13, "holds"; otherwise "does not hold".
- Pipeline check (F0): the blocked alternate and the factual original ball and alternate, 39 windows in total.
  - Median difference in window width between Bullet and the geometric model ≤ 0.5°, and aiming at the geometric window's centre succeeds under Bullet ≥ 38/39: "passed".
  - If it does not pass, A8's results are discounted as "the simulation pipeline differs systematically from the geometric model".

**Secondary metrics** (mainly descriptive):
1. For each setting and candidate: window width (T = 20°, 30°, 45°), total successful width, IoU with the geometric window, centre shift; whether aiming at the geometric window's centre succeeds under Bullet.
2. Collision-induced throw: the distribution of the difference in red-ball direction for the same push, when both hit the red ball first.
3. Window widths with dir_050 instead of dir_020.
4. Execution of the planners' pushes under Bullet (T = 30°), paired by push with the geometric scoring, exact McNemar. In particular: the 4B modular baseline's blocked 13/13 and other three variants 39/39; §12 thinking's blocked 2/13.
5. Claims A–D under A4 and A12.

**Branches**:
- **Claim A holds and the pipeline check passes**: conclusion 3's claims stand. The caption of the paper's Fig. C and X.4 get one sentence: "re-checked under A's Bullet settings: median window x°".
- **Partial or does not hold**: conclusion 3's numbers switch to the Bullet windows, stating that the straight-line disc model underestimates the windows because of collision-induced throw; the "±1–3°" claim is rewritten from the Bullet results.
- **The planners' execution changes under Bullet**: the pre-registered verdicts of §12–§17 were fixed with the geometric model and are not changed; the paper reports both scorings, with Bullet's as a robustness check.

**Limits of interpretation**:
- A's physical parameters (friction, restitution, mass) were set by A for rendering, not measured; nor need the "physics" followed by GF's generated videos be these parameters. So this experiment answers whether the geometric conclusions still hold under one concrete, reasonable rigid-body setting. It does not answer how wide the windows are in the real world.
- The pushes are pure translations, with no spin, at only three speeds. With a step of 1/240 s, the contact time is resolved to about 3 px at speed 8.
- The table has no rim. Objects may roll off the table, but this affects neither "what is hit first" nor the red ball's direction over its first 20 px.
- In the prototype stage, 4 angles of scene_01 blocked's alternate were looked at (see above).

**Running**:
- One process per setting, 4 in parallel, CPU only. §19's MPS job runs at the same time; Bullet is light, so the impact is expected to be small.
- Output: `results/1207/bullet/out_<setting>.jsonl`.
- Analysis: `code/bullet_windows.py analyze`, written to `results/1207/bullet/RESULTS_BULLET.md`.

## 21. Cross-family validation: the detection prompts compared on Gemma-4-E2B (delivery checklist P1-4)
Fixed: 2026-12-07 02:12 (US Eastern). After all results of §16; before any detection output from Gemma (neither the smoke test nor the main run had been run). Before this section was fixed, only two things were done that do not look at model outputs: checking the image resizing with Gemma's processor on the CPU, and the two items under "Self-tests" below. The user's instruction on 12-07 was "start the P1 hardening".

**Motivation**:
- Conclusion 2 (the prompt determines the labels) has so far been tested only on the Qwen family:
  - 4B: when the prompt lists the objects (s13), the blocked obstacle label is right 4/13; without the list, given only three colour words (o3), 13/13 (9 vs 0, p = 0.004).
  - 0.8B (§16): the main metric did not replicate, o3 and s13 both 0/13; the 0.8B labels the obstacle right (13/13) only with gray in the vocabulary as well (c4), and c4's blocked execution is 12/13.
- Reviewers will ask: is this specific to Qwen (`D_DELIVERY_PLAN.md` P1-4)? The only other family available locally is Gemma-4-E2B-it (downloaded on 12-04 with the user's approval).

**Items and settings**:
- Exactly the same 104 items as in §16: 26 test first frames (13 families × blocked / irrelevant_blocker) × 4 prompts (s13, s14, o3, c4).
  - The prompts, images and order are identical, character for character, to `items/detect_xmodel_items.jsonl`; `detect_gemma.py items` asserts this.
  - The delivery checklist originally said "run c4 and s13"; all four are run here, so that the results can be compared row by row with §16's two models. The extra 52 items take about 15 minutes.
- Decoding as in §13–§16: greedy, prefill "```json\n[", at most 400 new tokens, thinking off.
  - Gemma's `generation_config` defaults to `do_sample: true`, but `run_vlm.py` explicitly passes `do_sample=False` when decoding greedily.
- Images: Gemma's processor resizes 832×480 to 1056×576 (66×36 patches of 16 px, 264 visual tokens).

**Box coordinate convention** (Gemma's model card says only that it can do object detection, without giving a format):
- 8 candidates: coordinate system {0–1000, original-image pixels 832×480, model-input pixels 1056×576, 0–1} × order {[x1, y1, x2, y2], [y1, x1, y2, x2]}.
- Smoke test: 2 factual first frames that are not in the test set (scene_01, scene_06, as in §16) × {s13, o3, c4}, 6 items in total.
- Rule (`detect_gemma.pick_convention`):
  - for each convention, compute the distance from each smoke-test box's centre to the nearest true object's centre, and take the median over all smoke-test boxes;
  - the convention with the smallest median is chosen, provided there are ≥ 8 boxes, the median is ≤ 15 px, and the second-best convention's median is ≥ 2 times it.
- Once a convention is chosen, every box is converted to Qwen's 0–1000 [x1, y1, x2, y2] and then goes through §15's pipeline (parsing, rules r15 / r14, planner, scoring), without changing a line of code.
- If no convention satisfies the rule: no main run. P1-4 is recorded as "Gemma-4-E2B's boxes cannot be read in this setting, so the cross-family check cannot be done", and this goes into the paper's limitations.
- In the main run, the distribution of the best convention per item is also reported, to check that the convention is consistent.

**Self-tests** (done before this section was fixed):
- Rule: rewriting the 0.8B's smoke-test boxes in each of the 8 conventions, the rule picks the original convention back every time, with the runner-up's median always ≥ 90 px.
- Pipeline: `analyze --selftest` runs the 0.8B's §16 outputs as if they were Gemma's (convention 0–1000 xyxy); the per-item rows, audit, naming and summary are all identical to §16's 0.8B.

**Main metric** (as in §16): Gemma, blocked obstacle label correct (r15 audit), o3 vs s13, paired by family, exact McNemar.
- More families right with o3 and p < 0.05: "replicated on Gemma"; more families right with s13 and p < 0.05: "opposite direction"; otherwise "not replicated".
- Pre-registered notes (as in §16):
  - fewer than 9 families with a box on the obstacle under one of the two prompts: the verdict carries limited information;
  - not significant and both ≥ 10/13: the effect may be specific to Qwen3.5-4B;
  - not significant and both ≤ 3/13: Gemma cannot label the obstacle right under either prompt.
- Power: p < 0.05 is possible only with at least 6 discordant pairs out of 13, all in the same direction (p = 0.031 at 6 vs 0).

**Secondary metrics**:
1. §15's four-way verdicts: o3 vs s13, o3 vs s14.
2. Practical: c4's blocked execution (r15, scan planner, T = 30°). ≥ 10/13 "can execute", ≤ 4/13 "cannot execute", otherwise "partial". The 4B gets 13/13, the 0.8B 12/13.
3. A table comparing the three models; Gemma's boxes and labels, what each object is called, and execution at each tolerance.

**Branches**:
- c4 can execute: the conclusion "given a colour vocabulary, with the geometry done by code" generalises to a second family. The paper's X.4 says "three models, two families".
- c4 partial or cannot execute: state by failure type (missed boxes, labels, localisation) that this recipe depends on the model's detection ability.
- Main metric replicated: conclusion 2's mechanism generalises to another family. Not replicated: "listing objects induces mislabels" in conclusion 2 is restricted to a result on Qwen3.5-4B (9 vs 0 unchanged).

**Limits of interpretation**:
- E2B is one of the smallest Gemma 4 models, and one model cannot stand for a family.
- The prompts were written for Qwen's bbox_2d format, which is not Gemma's native format. If Gemma does badly, it may be a format problem rather than a perception problem; the smoke-test convention rule can handle only the coordinate system and the order.
- The factual first frames used in the smoke test have no obstacle, so only the balls' boxes can be checked.

**Running**:
- Starts only after §19's queue writes "queue done" (§19 pre-registered that no other MPS job runs during it).
- `code/run_detect_gemma.sh`: first the smoke test, then smoke-check; the 104 main items run only after the rule has chosen a convention.
- Outputs:
  - smoke test: `results/smoke_1207_gemma/gemma-4-e2b/` (`SMOKE_CHECK.md`, `convention.txt`);
  - main run: `results/1207/gemma-4-e2b/raw_s1_detect_gemma.jsonl`;
  - analysis: `code/detect_gemma.py analyze`, written to `results/1207/detect_gemma/RESULTS_DETECT_GEMMA.md`.

## 22. Robustness experiment: the detection prompts in two other wordings (delivery checklist P2-4)
Fixed: 2026-12-07 02:46 (US Eastern). After all results of §13–§17; before any run of this experiment. In the early hours of 12-07 the user said "arrange the experiments yourself"; following the delivery checklist, I chose P2-4 and P2-2 (§23), which need neither teammates nor downloads, and queued them after §19–§21.

**Motivation**:
- In §13–§16 each prompt arm has only one wording. Two of the paper's claims rest on these wordings:
  - Mechanism (holds only on the 4B): when the prompt lists the objects, the blocked obstacle is labelled right only 4/13 (s13); without the list, given only three colour words, 13/13 (o3; 9 vs 0, p = 0.004).
  - Recipe: without listing objects, with a closed vocabulary covering the colours of all objects (c4), blocked execution is 13/13 on the 4B and 12/13 on the 0.8B.
- Reviewers will ask: does it still hold with a different phrasing? The limitations say "one wording per arm".

**Items and settings**:
- Two new wordings, w1 and w2, each with three arms:
  - list: lists the three balls ("a red ball, a cyan ball and an orange ball"), corresponding to s13;
  - o3: no list, colours red / cyan / orange, other colours may use other words, corresponding to §15's o3;
  - c4: no list, colours only red / cyan / orange / gray, corresponding to §15's c4.
- The full texts are in TEMPLATES in `code/detect_wording.py`. w1 starts with "The image shows a flat table seen from directly above." and uses "Find every object"; w2 starts with "Top-down photo of a tabletop." and uses "Locate all items". The JSON-format sentence is identical to the original, character for character.
- The same 26 test first frames (13 families × blocked / irrelevant_blocker); the same decoding (greedy, prefill, at most 400 tokens); the same pipeline (§15's collect: parsing, rules r15 / r14, planner, scoring).
- The 4B runs 6 arms, 156 items; the 0.8B runs only c4 in the two new wordings, 52 items.
- Self-test (done before this section was fixed): feeding the original wording's outputs in as the new wordings' outputs, every number is identical to the original wording's.

**Main metric**: 4B, blocked obstacle label correct (r15 audit). Within each new wording, o3 vs list, paired by family, exact McNemar.
- Per wording: more families right with o3 and p < 0.05, "replicated"; more families right with list and p < 0.05, "opposite direction"; otherwise "not replicated", with notes by §16's rule.
- Together: replicated under both new wordings, "robust to wording"; under only one, "partial"; under neither, "not robust: §15's mechanism conclusion depends on the original wording".

**Secondary metrics**:
1. Practical: c4's blocked execution (r15, scan planner, T = 30°), for the 4B and the 0.8B under each new wording. ≥ 10/13 "can execute", ≤ 4/13 "cannot execute", otherwise "partial".
2. For each arm: obstacle boxed, all three balls called by the original words, all boxes with the same label, r14 execution, ceiling with oracle identities; the same metrics on irrelevant.
3. The numbers for the three wordings together (39 items each).

**Branches**:
- Robust to wording: the paper says "holds under all three wordings", and "one wording per arm" is removed from the limitations.
- Partial or not robust: the mechanism claim is restricted to the original wording, stating which arm failed (listing objects no longer induces mislabels, or mislabels occur even without the list).
- c4 cannot execute under the new wordings: the recipe is stated to depend on the wording.

**Limits of interpretation**: the two new wordings were written by me, not sampled at random from some distribution of wordings; they can only show whether the results are robust to these two phrasings.

**Running**: starts only after §21's queue writes its last line, "queue done". `code/run_night_p2.sh` runs the 4B's 156 items first, then the 0.8B's 52 items, about 70 minutes. Analysis: `code/detect_wording.py analyze`, written to `results/1207/detect_wording/`.

## 23. Validation experiment: §12's thinking budget raised from 4096 to 8192 (delivery checklist P2-2)
Fixed: 2026-12-07 02:46 (US Eastern). After all results of §12; before any run of this experiment.

**Motivation**:
- §12: with the 4B thinking and outputting a numeric angle, blocked execution is 2/13, verdict "reasoning does not make up for execution"; alternate chosen 7/13 (§11 with 8 directions: 12/13).
- But all 13 blocked items were forced to stop at 4096 tokens, before the reasoning had finished. Reviewers will ask: is the budget too small, or does the reasoning itself not compute accurately?

**Design: continue the same reasoning** (`code/continue_think.py`):
- For the 13 blocked items, take the reasoning in §12's output before the stop sentence was inserted (the first 4096 tokens), append it unchanged after the same prompt, and let the same model (Qwen3.5-4B, bf16, MPS) continue, writing at most another 4096 tokens, 8192 in total.
- Sampling as in §12 (the README's recommendation for thinking mode; the presence penalty also counts the appended prefix as generated, consistent with §12). Seed sha256("1204:<item>:cont").
- If not finished at 8192: insert the same stop sentence, then give 128 tokens to answer (§12's procedure).
- So the first 4096 tokens of the two runs are identical, and they differ only in budget. Items in §12 that were not forced to stop would be kept as they are; all 13 blocked items were forced to stop, so all 13 are continued.
- Smoke test (0.8B on the CPU, testing only the pipeline, outputs not used): after re-tokenisation the prefix is exactly 4096 tokens and decodes back to the original text character for character; the prompt length is 628, the same as in §12; the procedure of inserting the stop sentence at the budget and then answering works.
- Self-test: feeding §12's own outputs in as the 8192 outputs, `code/angle_budget.py --selftest` gives §12's numbers (execution 2/13, alternate chosen 7/13, median angle error 5.8°).

**Main metric**: blocked execution success (T = 30°). Decision rule as in §12:
- ≥ 9/13: "with the budget doubled, reasoning can make up for execution";
- ≤ 3/13: "with the budget doubled, reasoning still does not make up for execution";
- otherwise "partial".
- Paired by item with §12, exact McNemar.
- Notes: if more than half the items are again forced to stop at 8192, annotate "8192 tokens are still not enough for the reasoning to finish"; if more than 3 items fail to parse, annotate "format problem".

**Secondary metrics**:
1. Alternate chosen, paired with §12's 7/13.
2. The number of items that hit the red ball first; execution at T = 20° and 45°.
3. Angle error (the difference from "the chosen ball pointed straight at the red ball's centre"), paired with §12, exact Wilcoxon.
4. Reasoning length; how many items finish naturally within 8192.

**Branches**:
- Still does not make up: conclusion 3b gets the added sentence "the same with the budget doubled to 8192", and "what a larger budget would do was not tested" is removed from the limitations.
- Partial or makes up: conclusion 3b is rewritten as "reasoning can partly or fully make up for execution, but needs a budget above 8192 tokens", with the time per item reported; still compared with the modular baseline (13/13, tens of seconds per item).
- Alternate chosen recovers to ≥ 11/13: §12's "drop in choice" is attributed to the budget rather than the output format.

**Limits of interpretation**:
- One sample per item, only the 13 blocked items.
- The 8192 result builds on §12's same reasoning and is not independent of §12; that is exactly what is compared.
- Only one larger budget is tested.

**Running**: after §22, in `code/run_night_p2.sh`. About 25 minutes per item, about 5.5 hours in total. Output `results/1207/qwen3.5-4b/raw_s1_angle_think8192.jsonl`; analysis `code/angle_budget.py`, written to `results/1207/angle_budget/`.
