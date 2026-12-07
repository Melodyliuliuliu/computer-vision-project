# VLM-chosen actions → Goal Force direct-force mode (two-stage baseline handoff, 2026-12-04)

**Purpose**: to test the two-stage baseline "the VLM chooses the action first, then hands it to a force-controlled video model" (see `vlm_qa/FINDINGS.md` §4).

**This is an optional extension** (since 22:00 on 12-04): Part D's conclusions do not depend on these videos; see `../../D_CONCLUSIONS.md`. Running them only puts the two-stage baseline into the same table as GF. The full geometric analysis of execution precision (each candidate's successful direction window, and whether N directions can succeed) is in `../results/1204/action_precision/SUMMARY.md`.

**Source of the actions**: the thinking check with Qwen3.5-4B (`vlm_qa/DESIGN.md` §11).
- Scope: A's 13 scene families, two variants per family (blocked and irrelevant_blocker), 26 first frames in total.
- What the VLM saw is exactly A's `input_blender.png`.

## How to run
- Use the same checkpoint and inference script as for A's scenes in Goal Force mode (the official repository's `scripts/inference/inference_goal_force.sh`); only the input CSV changes.
- The CSVs follow the Goal Force README's Direct Force mode:

  | Column | Value |
  |---|---|
  | `projectile_force_angle` | Push direction. 0° = right, 90° = up, the same convention as A's CSVs |
  | `projectile_force_magnitude` | 350, the scene's target force magnitude. The VLM does not output a magnitude; it can be changed uniformly if needed |
  | `projectile_coordx/y` | Pixel coordinates of the centre of the ball the VLM chose, taken from A's `oracle.json` |
  | `target_indirect_force_angle`, `target_indirect_force_magnitude` | -1.0 |
  | `projectile_mass`, `target_mass` | -1 |
  | Other columns | Target coordinates, width/height and caption are the same as in A's CSVs |

- The folder layout is the same as A's scene package:
  - a copy of A's original image sits next to each CSV, with the sha256 checked to match;
  - the `image` field points to this copy.
- `inference_jobs_vlm_direct.csv` has 208 jobs: 26 first frames × 2 action sets × 4 seeds.
  - The seeds are 11, 23, 37 and 51, the same as in `inference_jobs_for_B.csv`;
  - the `priority` column is the suggested running order.
- We suggest a minimal end-to-end trial first, running only `scene_01__blocked__vlm-aimed__seed_11`, and checking two things:
  - the force acts on the orange ball (the alternate candidate);
  - its direction points towards the red ball at the upper right.

## The two action sets
| Set | Which object is pushed | Which direction | Purpose | priority |
|---|---|---|---|---|
| aimed | The object the VLM chose | See the note below the table | Main version of the two-stage baseline: tests only the VLM's choice of object; the direction is computed geometrically | blocked 1, irrelevant 2 |
| compass | The object the VLM chose | The direction the VLM itself named (one of 8, one per 45°) | Executes the VLM's words literally | blocked 3, irrelevant 4 |

How the aimed set's direction is chosen:
- Among straight pushes that stay at least 5 px from both the obstacle and the other candidate, choose the one whose red-ball outgoing direction is closest to the goal direction (0.05° scan).
- If the chosen object has no clear straight path at all, aim at the red ball's centre instead. This happens only in scene_10_ball's blocked variant.

## Expectations from straight-line geometry
Computed with the straight-line disc model, ignoring friction, rotation and the table edge. If the videos are physically correct, they should come close to this:

| Set | blocked: hits the red ball first | irrelevant: hits the red ball first | Difference between the red ball's outgoing direction and the goal direction |
|---|---|---|---|
| aimed | 12/13 | 13/13 | See the notes below the table |
| compass | **0/13** | 4/13 | 19.9–34.6° (the 4 times the red ball is hit in irrelevant) |

- In the aimed set, the only blocked item that does not reach the red ball is scene_10_ball: the VLM chose the blocked original ball, which first runs into the obstacle.
- Deviation of the red ball's direction in the aimed set:
  - irrelevant: all ≤ 0.2°;
  - blocked: 7 families ≤ 0.2°, scene_10 9.0°, scene_09/09_ball 11.1°, scene_08/08_ball 21.3°.
- Of the 13 blocked pushes in the compass set: 9 first hit the other candidate, 2 first hit the obstacle and 2 hit nothing.

Conclusion: pushing along the VLM's own 8 directions never reaches the red ball in the blocked scenes. For the two-stage baseline to work, the direction has to be computed separately with geometry. The greedy answers without thinking are no different: in these 26 first frames, none would hit the red ball first (column `nothink_compass_first_contact`).

## A reminder for the evaluation rules
For reference when A and B freeze the angle tolerance.
- In the blocked variants, the smallest deviation of the red ball's direction that a straight push of the alternate candidate can achieve:
  - ≤ 0.2° in most families;
  - scene_08/08_ball at least 13.0°, and 21.3° when a 5 px clearance from the obstacle is required;
  - scene_09/09_ball at least 2.8°, and 11.1° with a 5 px clearance.
- If the angle tolerance is smaller than these values, these families have no straight-line solution that passes the evaluation in blocked.
- Pushing at the red ball's centre (that is, along A's corridor), the red ball's direction deviates by 13.7–36.1° in blocked.
- The values for each first frame are in these columns of `vlm_actions_summary.csv`:
  - `*_first_contact`
  - `*_target_dir_error_deg`
  - `best_reachable_target_dir_error_deg`

## Files
- `vlm_actions_summary.csv`: one row per first frame, 26 rows. It contains:
  - the VLM's choice and the direction in its own words;
  - the angles of both action sets, plus two angles for reference only: aiming at the red ball's centre (`center`), and the contact point that sends the red ball exactly along the goal direction (`ghost`);
  - the geometric expectations;
  - the greedy answers without thinking (`nothink_*` columns).
- `inference_jobs_vlm_direct.csv`: the job list. `input_csv` is a path relative to this folder; `oracle_json_in_A_package` is a path relative to A's scene package.
- `scenes/<scene family>/<variant>/{aimed,compass}/`: Goal Force input CSVs and first frames.
- Generating script: `vlm_qa/code/make_fp_handoff.py`.

## Limitations
- Only the blocked and irrelevant variants have actions with thinking; factual and visual_change do not.
- Each first frame has only one VLM sample; in 19 of the 26 items the reasoning was forced to stop at 4096 tokens.
- The force magnitude of 350 is our choice, not the VLM's.
- The geometric expectations use the straight-line disc model, ignoring friction, rotation and the table edge, and also the video model's rendering errors.
