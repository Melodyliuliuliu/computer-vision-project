# Goal Force: how much do inputs that describe the same physical situation differ? (post-hoc check, 2026-12-06)

- Background: FINDINGS item 7 used “the same first frame with a different control signal gives curves that differ by up to 0.79” to argue that there is no noise floor. But that is a maximum difference, while the edit pairs report mean differences, so the two cannot be compared directly. Here it is recomputed with exactly the same statistic as the edit pairs.
- “The same physical situation”: factual-scene generations with the same first-frame md5 and the same force, differing only in whether, and on which object, the control CSV writes the (unchanged) factual mass. Physically their outcomes must be identical.
- Statistics as in `code/cross_model.py`: curve difference = mean of |motion_frac difference| over 21 frames and all shared objects; “whole outcome changed” = at least one shared unpushed object inside the crop has a different gf_will_move.
- Post-hoc analysis, not pre-registered.

## 1. Curve differences and whole outcomes

| Pairing | Pairs | Curve difference: median | Curve difference: range | Whole outcome changed |
|---|---|---|---|---|
| same physical situation (only the mass encoding differs) | 19 | 0.099 | 0.001–0.218 | 6/19 |
| edit: delete | 4 | 0.056 | 0.001–0.069 | 0/4 |
| edit: move | 3 | 0.075 | 0.011–0.152 | 0/3 |
| edit: scale | 4 | 0.079 | 0.052–0.209 | 0/4 |
| edit: mass | 10 | 0.098 | 0.008–0.291 | 6/10 |

By scene family (same physical situation):

| Scene family | Pairs | Curve difference: median | Curve difference: range | Whole outcome changed |
|---|---|---|---|---|
| l_turn | 3 | 0.048 | 0.020–0.057 | 0/3 |
| straight | 10 | 0.132 | 0.017–0.218 | 4/10 |
| ball_drop | 3 | 0.014 | 0.001–0.014 | 2/3 |
| platform | 3 | 0.202 | 0.002–0.203 | 0/3 |

## 2. First frames of the mass edits (factual vs counterfactual PNG)

| Edit | Same md5 | Mean |diff| (0–255) | p99 | Fraction of pixels with diff > 30 |
|---|---|---|---|---|
| ball_drop_stack_collapse__mass__edit_004_obj1_ | False | 2.23 | 11 | 0.10% |
| ball_drop_stack_collapse__mass__edit_010_obj1_ | False | 2.23 | 11 | 0.10% |
| l_turn_domino_obstacle_course__mass__edit_007_obj1_ | False | 1.39 | 20 | 0.41% |
| l_turn_domino_obstacle_course__mass__edit_044_obj5_ | False | 1.39 | 20 | 0.41% |
| simple_platform_collapse__mass__edit_004_obj1_ | False | 1.84 | 11 | 0.14% |
| simple_platform_collapse__mass__edit_018_obj2_ | False | 1.84 | 11 | 0.14% |
| straight_domino_line__mass__edit_009_obj1_ | False | 1.65 | 11 | 0.05% |
| straight_domino_line__mass__edit_022_obj3_ | False | 1.65 | 11 | 0.05% |
| straight_domino_line__mass__edit_031_obj4_ | False | 1.65 | 11 | 0.05% |
| straight_domino_line__mass__edit_040_obj4_ | False | 1.65 | 11 | 0.05% |

Per-pair details: `pairs.csv`.
