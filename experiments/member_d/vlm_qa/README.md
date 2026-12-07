# vlm_qa: VLM question-answering supplementary experiments (D, 2026-12-04)

Supplementary experiments besides the videos. A vision-language model (VLM) is used as a planner that outputs only high-level actions; open models run locally on a Mac (MPS), with no GPU needed.

- **Study 1**: on A's 52 counterfactual scenes, when the original path is blocked, does the VLM switch to an initiator whose path is clear? This corresponds to the project's main question.
- **Study 2**: using the depth2d human-baseline questions, test whether VLMs, like CWM, take adjacency in 2D for contact in 3D.

The pre-registration (hypotheses, decision rules, statistical methods) is in [DESIGN.md](DESIGN.md), finalised before any model was run. The conclusions are in [FINDINGS.md](FINDINGS.md).

## Contents
| Path | Contents |
|---|---|
| `code/make_items.py` | Builds the items from A's scene package and the depth2d renders (`items/s1_items.jsonl`, `items/s2_items.jsonl`, with ground truth) |
| `code/make_vp_items.py` | VP branch (DESIGN §10): draws the straight line from candidate to target on the image; writes `items/vp_items.jsonl` and `items/vp_images/` |
| `code/download_models.py` | Downloads the three models at pinned revisions and checks the file sizes |
| `code/run_vlm.py` | Inference: multiple-choice items read next-token probabilities, I-act items use greedy decoding; resumable after interruption |
| `code/make_think_items.py` | Thinking check (DESIGN §11): takes the blocked and irrelevant I-act items from study 1, alternating by family; writes `items/think_items.jsonl` (26 items) |
| `code/act_choice_probs.py` | Post hoc control for §11 (not pre-registered): without thinking, reads the next-token probabilities of the two colours in I-act, to test "can sampling alone explain the choices with thinking on"; output `results/1204/qwen3.5-4b/act_choice_probs_nothink.jsonl` |
| `code/make_fp_handoff.py` | Writes the actions chosen by the 4B with thinking in §11 as input CSVs for Goal Force's direct-force mode (two sets: aimed, with the direction computed geometrically, and compass, taking the words literally), and checks their execution with straight-line geometry; output `handoff_1204_fp/` |
| `code/action_precision.py` | Post hoc geometric analysis (no model outputs involved): A's 52 variants × 2 candidates, scanning all straight pushes; computes the width of the successful direction window and whether N evenly spaced directions can succeed; output `results/1204/action_precision/` (FINDINGS §2.6) |
| `code/make_angle_items.py` | Numeric-angle I-act (DESIGN §12): the 26 first frames of §11, with the last paragraph of the prompt changed to a numeric angle; 13 blocked first, then 13 irrelevant; writes `items/angle_items.jsonl` |
| `code/analyze_angle.py` | Pre-registered analysis of §12: execution success (straight-line disc model), angle error, paired comparisons with the two no-thinking controls, exploratory checks; outputs `results/1204/angle/RESULTS_ANGLE.md` and `angle_rows.csv` |
| `code/angle_posthoc.py` | Post hoc analysis of §12 (outside the pre-registration, written after reading the pre-registered results): pairing with §11's choices, breakdown of the blocked failures, whether coordinates of objects named in the reasoning are in pixels or in 0–1000, reasoning excerpts; outputs `results/1204/angle/POSTHOC.md`, `posthoc_rows.csv`, `posthoc_coords.csv`, `posthoc_excerpts.md` (FINDINGS §2.7) |
| `code/detect_posthoc.py` | Post hoc diagnosis of §13 (written after reading the results): the nearest true object for each box and whether its label is right; the number of planning successes when only the identities are corrected (using the oracle); outputs `results/1204/detect/POSTHOC_DETECT.md`, `posthoc_detect_rows.csv` |
| `code/fig_choice_vs_exec.py` | Summary figure: "right choice" and "execution success" on the 13 blocked families for each 4B planning setting (§2.3, §11, §12, §13, and §14 once its results exist; with `--vocab-rows`, also §15 c4); outputs `results/1204/blocked_choice_vs_exec.png` (up to §13), `results/1205/blocked_choice_vs_exec.png` (with §14) and `results/1205/blocked_choice_vs_exec_s15.png` (with §15) |
| `code/detect_xmodel.py` | DESIGN §16: the same four detection prompts (§13 listing objects, §14 neutral, §15 o3, §15 c4, copied verbatim) re-run on Qwen3.5-0.8B. Subcommands `smoke-items` / `smoke-check` (2 factual first frames not in the test set, checking format and coordinate convention); `items` writes `items/detect_xmodel_items.jsonl` (104 items); `baseline` computes the 4B reference numbers; `analyze` writes `results/1205/detect_xmodel/` (including the 4B on the same four prompts, distinguished by the `model` column) |
| `code/fig_prompt_labels_xmodel.py` | §16's two-model comparison figure (four prompts × four panels, 4B filled, 0.8B hollow); output `results/1205/detect_xmodel/prompt_labels_xmodel.png` |
| `code/fig_prompt_labels.py` | Comparison of the five detection prompts of §13, §14 and §15 on the 13 blocked families (small multiples): whether the obstacle is called one of the balls' colours, whether all three balls get the task's original words, execution when only the original words count, execution with the synonym table; output `results/1205/detect_vocab/prompt_labels.png` |
| `code/detect_rel.py` | DESIGN §17: extends the detection pipeline to all four variants and extracts structured relations automatically from the detection boxes (an automatic version of RQ3). Subcommand `items` writes `items/detect_rel_items_4b.jsonl` (52 items) and `items/detect_rel_items_08b.jsonl` (78 items); `baseline` computes the numbers fixed before the run (the label-free corridor rule on true positions agrees with A's table 104/104, a trivial extractor, the planner ceiling, r17 agreeing with r15 box by box); `analyze` writes `results/1205/detect_rel/` |
| `code/run_detect_rel.sh` | §17's run queue: 4B first, then 0.8B; start and end times and exit codes are logged in `results/1205/queue_detect_rel.log` |
| `code/think_rep.py` | DESIGN §18 (delivery checklist P1-1): replication of §11 with a different random seed. Scores the new seed the same way as §11, applies §18's decision rules, and reports both seeds pooled, per-family agreement, and McNemar tests between seeds and against greedy; `--selftest` treats §11's own outputs as the new seed and must reproduce §11's numbers item by item. Output `results/1205/think_rep/` |
| `code/run_think_rep.sh` | §18's run script (4B, thinking, `--seed 1205`, everything else as in §11); start and end times and the exit code are logged in `results/1205/queue_think_rep.log`; finished at 06:01 on 12-06 with exit code 0; results in FINDINGS §2.13 |
| `code/detect_rel_selftest.py` | Negative control for the §17 extractor (a code self-test, not an experiment): on the same outputs, shift every box by about 50 px (everything should become no_target), or delete the obstacle's box (blocked rows should all become missed_block, clear rows unchanged) |
| `code/fig_precision.py` | Figure for conclusion 3: the paired success windows of the 13 families (factual original ball vs blocked alternate) and the ceilings of discrete directions; output `results/1205/precision_windows.png` (data from `results/1204/action_precision/precision_rows.csv`) |
| `code/detect_plan.py` | DESIGN §13: the 4B only detects (no thinking), and code computes the geometry. Subcommand `items` writes `items/detect_items.jsonl`; `oracle` computes the ceiling of two planners with oracle geometry; `analyze` parses the detection boxes, plans, and scores with oracle geometry; output `results/1204/detect/` |
| `code/detect_neutral.py` | DESIGN §14: §13's detection prompt with the object list removed (neutral prompt), everything else unchanged. Subcommand `items` writes `items/detect_neutral_items.jsonl`; `baseline` re-scores §13's outputs with §14's label rules (synonym table, grey shades count as the obstacle, the table top and shadows ignored); `analyze` writes `results/1205/detect_neutral/` (main metrics, mechanism checks, label audit, per item) |
| `code/detect_neutral_posthoc.py` | Post hoc diagnosis of §14 (written after reading the results): what each true object is called (§13 vs §14), whether the 4B's colour words are faithful to the rendered colours, and the sensitivity to the synonym table's tiers; outputs `results/1205/detect_neutral/POSTHOC_NEUTRAL.md`, `posthoc_neutral_balls.csv` |
| `code/detect_vocab.py` | DESIGN §15: no object list; a sentence on colour words is inserted into §14's neutral prompt, three arms (c4 closed red/cyan/orange/gray; o4 open, the same four words; o3 open, without gray). Subcommand `items` writes `items/detect_vocab_items.jsonl` (78 items); `baseline` re-scores §13's and §14's outputs with r15 (original words only) and r14; `analyze` writes `results/1205/detect_vocab/` (main metrics, mechanism checks, label audit, what each object is called, per item) |
| `code/queue_runs.py` | Runs several models one after another (only one model in memory at a time on MPS), in the background under `caffeinate -is` |
| `code/analyze_vlm.py` | Pre-registered analysis: tables, tests, `RESULTS.md` and figures |
| `items/` | Study 1: 572 items; study 2: 690 items; the arrow images for depth2d round 2 are in `items/depth2d_r2_images/` |
| `handoff_1204_fp/` | Two-stage baseline handoff for teammates with a GPU: GF input CSVs for 26 first frames × 2 action sets, a list of 208 jobs, a per-item summary and instructions (see the README there) |
| `models/` | Model weights (not in version control); sources in `models/MODELS.md` |
| `results/1204/<model>/` | Raw outputs per model: `raw_s1.jsonl`, `raw_s2.jsonl`, `raw_vp.jsonl`, `run.log`, `run_meta.json`; the 4B also has the aborted thinking exploration `raw_s1_think.jsonl` (3 items, metadata `run_meta_s1_think.json`) and the §11 check `raw_s1_think4096.jsonl` (metadata `run_meta_s1_think4096.json`, log `run_s1_think4096.log`); §12's `raw_s1_angle_nothink.jsonl`, `raw_s1_angle_direct.jsonl`, `raw_s1_angle_think4096.jsonl`; §13's `raw_s1_detect.jsonl` (each with its own `run_meta_*.json` and log) |
| `results/1205/` | §14: `qwen3.5-4b/raw_s1_detect_neutral.jsonl` (metadata `run_meta_s1_detect_neutral.json`, log `run_s1_detect_neutral.log`); `detect_neutral/` (results); `blocked_choice_vs_exec.png` (summary figure with §14); `queue_detect_neutral.log` records the start and end times. §15: `qwen3.5-4b/raw_s1_detect_vocab.jsonl` (metadata `run_meta_s1_detect_vocab.json`, log `run_s1_detect_vocab.log`); `detect_vocab/` (results and `prompt_labels.png`); `blocked_choice_vs_exec_s15.png` (summary figure with §15 c4); `queue_detect_vocab.log`. §16: `qwen3.5-0.8b/raw_s1_detect_xmodel.jsonl` (metadata `run_meta_s1_detect_xmodel.json`, log `run_s1_detect_xmodel.log`); `detect_xmodel/` (results and `prompt_labels_xmodel.png`); `queue_detect_xmodel.log`. Note: the "exit code" lines in `queue_think4096.log`, `queue_angle4096.log`, `queue_detect.log` (in `results/1204/`) and `queue_detect_neutral.log` are always 0, because `$(date)` in the launch script overwrote `$?`. Whether these four runs are complete is decided by the raw files: each has 26 lines, and each run log ends with "done, 26 new items". Fixed from §15 on. The logs written by `queue_runs.py` (`queue_qwen.log` and so on) record the real return codes. §18: `qwen3.5-4b/raw_s1_think4096_s2.jsonl` (metadata `run_meta_s1_think4096_s2.json`, log `run_s1_think4096_s2.log`); `think_rep/` (results); `queue_think_rep.log`. §17: `raw_s1_detect_rel.jsonl` under `qwen3.5-4b/` and `qwen3.5-0.8b/` (metadata `run_meta_s1_detect_rel.json`, log `run_s1_detect_rel.log`); `detect_rel/` (results); `queue_detect_rel.log`. The figure for conclusion 3: `precision_windows.png`. |
| `results/smoke_1205_xmodel/` | Format smoke test before §16 was fixed: Qwen3.5-0.8B on 2 factual first frames (not in the test set) with the §13 and o3 prompts, 4 items in total |
| `results/smoke_1204/`, `results/smoke_1204_prefill/`, `results/smoke_1204_think/` | Smoke tests; the second is a trial of a Gemma prefill format, rejected, see FINDINGS §5; the third checks §11's forced stop (budget 48 tokens) |
| `results/1204/` | `RESULTS.md`, per-scene/per-layout CSVs, figures (§11's figure is `s1_think_vs_nothink.png`; the summary figure for §2.3/§11/§12/§13 is `blocked_choice_vs_exec.png`, drawn by `code/fig_choice_vs_exec.py`); `angle/` (§12), `detect/` (§13); `queue_think4096.log`, `queue_angle4096.log`, `queue_detect.log` record the start and end times of each run |

## Reproduction (from the force-physics-research folder)
1. Build the items:
   ```bash
   python -I vlm_qa/code/make_items.py --a-package A_scene_handoff_named --hb cwm_d/depth2d/results/1203/human_baseline --r2-renders cwm_d/depth2d/results/1203/r2/renders --out vlm_qa/items
   ```
2. Download the models (about 21.4 GB):
   ```bash
   python -I vlm_qa/code/download_models.py --out vlm_qa/models
   ```
3. Run each model once (replace `<dir>` and `<name>` with `Qwen3.5-0.8B`/`qwen3.5-0.8b`, `Qwen3.5-4B`/`qwen3.5-4b`, `gemma-4-E2B-it`/`gemma-4-e2b`):
   ```bash
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/<dir> --name <name> --items vlm_qa/items/s1_items.jsonl vlm_qa/items/s2_items.jsonl --out vlm_qa/results/1204
   ```
4. VP branch (build the items first, then run each model with `--items vlm_qa/items/vp_items.jsonl`):
   ```bash
   python -I vlm_qa/code/make_vp_items.py --a-package A_scene_handoff_named --items vlm_qa/items
   ```
5. Thinking check (DESIGN §11; 4B, 26 items; it actually took 6.4 hours on a MacBook Air):
   ```bash
   python -I vlm_qa/code/make_think_items.py --items vlm_qa/items
   ```
   ```bash
   caffeinate -is python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/think_items.jsonl --out vlm_qa/results/1204 --thinking --think-budget 4096 --answer-budget 128 --sampling qwen-think --force-answer --tag s1_think4096
   ```
6. §11's post hoc control (about 2 minutes):
   ```bash
   python -I vlm_qa/code/act_choice_probs.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/think_items.jsonl --results vlm_qa/results/1204
   ```
7. Two-stage handoff (CSVs for Goal Force's direct-force mode; the output folder must be new):
   ```bash
   python -I vlm_qa/code/make_fp_handoff.py --a-package A_scene_handoff_named --items vlm_qa/items --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/handoff_1204_fp
   ```
8. Geometric analysis of execution precision (about 1 second; the output folder must be new, or add `--force` to overwrite; the result is deterministic):
   ```bash
   python -I vlm_qa/code/action_precision.py --a-package A_scene_handoff_named --items vlm_qa/items --out vlm_qa/results/1204/action_precision
   ```
9. Numeric-angle I-act (DESIGN §12; first the two no-thinking controls, a few minutes each; the 26 items with thinking take about 6.5 hours):
   ```bash
   python -I vlm_qa/code/make_angle_items.py --items vlm_qa/items
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/angle_items.jsonl --out vlm_qa/results/1204 --max-new-tokens 128 --tag s1_angle_nothink
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/angle_items.jsonl --out vlm_qa/results/1204 --max-new-tokens 128 --prefill '{"object": "' --parse-prefill --tag s1_angle_direct
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/angle_items.jsonl --out vlm_qa/results/1204 --thinking --think-budget 4096 --sampling qwen-think --force-answer --tag s1_angle_think4096
   python -I vlm_qa/code/analyze_angle.py --a-package A_scene_handoff_named --items vlm_qa/items --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/results/1204/angle
   ```
   The smoke test's output (budget 48 tokens) is in `results/smoke_1204_angle/`. §12's post hoc analysis (about 1 second):
   ```bash
   python -I vlm_qa/code/angle_posthoc.py --a-package A_scene_handoff_named --items vlm_qa/items --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/results/1204/angle
   ```
10. The 4B only detects + code computes the geometry (DESIGN §13; 26 items, no thinking):
   ```bash
   python -I vlm_qa/code/detect_plan.py items
   python -I vlm_qa/code/detect_plan.py oracle
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/detect_items.jsonl --out vlm_qa/results/1204 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect
   python -I vlm_qa/code/detect_plan.py analyze
   python -I vlm_qa/code/detect_posthoc.py
   python -I vlm_qa/code/fig_choice_vs_exec.py --out vlm_qa/results/1204/blocked_choice_vs_exec.png
   ```
   `detect_posthoc.py` is a post hoc diagnosis written after reading the results (label audit, the ceiling "when all labels are right", using oracle identities); it is outside the pre-registration.
11. Neutral detection prompt (DESIGN §14; differs from §13 only by the object list in the prompt; 26 items, about 10 minutes):
   ```bash
   python -I vlm_qa/code/detect_neutral.py items
   python -I vlm_qa/code/detect_neutral.py baseline
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/detect_neutral_items.jsonl --out vlm_qa/results/1205 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_neutral
   python -I vlm_qa/code/detect_neutral.py analyze
   python -I vlm_qa/code/fig_choice_vs_exec.py --out vlm_qa/results/1205/blocked_choice_vs_exec.png
   ```
   `baseline` uses only §13's existing outputs, re-scored with §14's label rules; the numbers were written into DESIGN §14 (before the run).
12. Colour-word prompts (DESIGN §15; no object list, three prompts × 26 first frames = 78 items, about 30 minutes):
   ```bash
   python -I vlm_qa/code/detect_vocab.py items
   python -I vlm_qa/code/detect_vocab.py baseline
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/detect_vocab_items.jsonl --out vlm_qa/results/1205 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_vocab
   python -I vlm_qa/code/detect_vocab.py analyze
   python -I vlm_qa/code/fig_prompt_labels.py
   python -I vlm_qa/code/fig_choice_vs_exec.py --vocab-rows vlm_qa/results/1205/detect_vocab/detect_vocab_rows.csv --vocab-audit vlm_qa/results/1205/detect_vocab/detect_vocab_audit.csv --out vlm_qa/results/1205/blocked_choice_vs_exec_s15.png
   ```
   `baseline` uses only the existing outputs of §13 and §14, re-scored with r15 (original words only) and r14; the numbers were written into DESIGN §15 (before the run).
13. A second model (DESIGN §16; Qwen3.5-0.8B on the same four detection prompts, 104 items, about 15 minutes):
   ```bash
   python -I vlm_qa/code/detect_xmodel.py smoke-items
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-0.8B --name qwen3.5-0.8b --items vlm_qa/items/detect_xmodel_smoke_items.jsonl --out vlm_qa/results/smoke_1205_xmodel --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_xmodel_smoke
   python -I vlm_qa/code/detect_xmodel.py smoke-check
   python -I vlm_qa/code/detect_xmodel.py items
   python -I vlm_qa/code/detect_xmodel.py baseline
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-0.8B --name qwen3.5-0.8b --items vlm_qa/items/detect_xmodel_items.jsonl --out vlm_qa/results/1205 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_xmodel
   python -I vlm_qa/code/detect_xmodel.py analyze
   python -I vlm_qa/code/fig_prompt_labels_xmodel.py
   ```
   The smoke test uses only images outside the test set and was done before DESIGN §16 was fixed; `baseline` uses only the 4B's existing outputs.
14. All four variants + automatic relation extraction (DESIGN §17; 4B 52 items, 0.8B 78 items, about 30 minutes):
   ```bash
   python -I vlm_qa/code/detect_rel.py baseline
   python -I vlm_qa/code/detect_rel.py items
   bash vlm_qa/code/run_detect_rel.sh
   python -I vlm_qa/code/detect_rel.py analyze
   python -I vlm_qa/code/detect_rel_selftest.py --model 4b --arm o4
   python -I vlm_qa/code/fig_precision.py
   ```
   `baseline` uses none of §17's outputs; the analysis reuses the existing blocked and irrelevant outputs of §15 (4B) and §16 (0.8B).
15. Replication of §11 with a new seed (DESIGN §18; 26 items, about 6.5 hours, on mains power with the lid open):
   ```bash
   python -I vlm_qa/code/think_rep.py --selftest
   nohup caffeinate -is bash vlm_qa/code/run_think_rep.sh &
   python -I vlm_qa/code/think_rep.py
   ```
16. Analysis:
   ```bash
   python -I vlm_qa/code/analyze_vlm.py --results vlm_qa/results/1204 --items vlm_qa/items --cwm cwm_d/depth2d/results/1203/cwm cwm_d/depth2d/results/1203/r2/cwm
   ```

## Safety conventions
Downloaded weights are treated as data only. They are loaded with `local_files_only=True` and `trust_remote_code=False`; no `.py` file in the model repositories is downloaded or executed; Python is always run with `-I`.
