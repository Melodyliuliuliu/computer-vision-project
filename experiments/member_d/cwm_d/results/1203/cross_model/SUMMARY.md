# CWM vs Goal Force: same first frame, same pushed object, same push direction (35 CausalCascade inputs)

- CWM: `results/1203/all35` (single step, predicts the frame 150 ms later). Goal Force: C's `object_frames.csv` (part-c-probing@ce6f4c0, 35 generated videos, force 30, seed 5, official Level-1 prompt). Physical reference: the CausalCascade event graph.
- The decision rule is exactly the same for both models (C and B's rule): an object counts as “moved” when pixels whose grey-level difference, after subtracting the whole-image median, is > 0.08 cover ≥ 10% of its box.
- Roles: trigger = the pushed object (stage 1); next = the group that follows immediately in the chain (stage 2); later = later stages; bystander = static objects not in the event graph.
- CWM also gets a ruler that responds only to motion (“optical flow”): RAFT optical flow averaged over the object's exclusive region (its box minus the parts overlapping other boxes) is ≥ 1 px and moving pixels make up ≥ 20%, regardless of direction (thresholds as in analyze_all35, minus its “direction agrees with the push” condition). The pixel rule also counts CWM's blurring and fading as “moved”; optical flow does not.
- Only objects with ≥ 50% of the box inside CWM's 224 crop are counted. “Clean” subset = the box touches neither the pushed object's box nor CWM's push cell.

Objects: 271 in total, 239 inside the crop (pushed 35, unpushed 204: next 137 / later 45 / bystander 22; clean among the unpushed: 149).

## 0. The rule on CWM controls (false-positive floor)

| CWM condition | Pushed object: pixel rule | Unpushed objects: pixel rule | Clean subset of them: pixel rule | Unpushed objects: optical flow |
|---|---|---|---|---|
| anchors_only | 0/35 (0%) | 0/204 (0%) | 0/149 (0%) | 0/204 (0%) |
| background_k2 | 0/35 (0%) | 27/204 (13%) | 9/149 (6%) | 0/204 (0%) |
| poke_k1 | 29/35 (83%) | 73/204 (36%) | 32/149 (21%) | 27/204 (13%) |
| poke_k2 | 29/35 (83%) | 88/204 (43%) | 34/149 (23%) | 24/204 (12%) |
| poke_k3 | 29/35 (83%) | 90/204 (44%) | 46/149 (31%) | 20/204 (10%) |
| poke_k2_reversed | 29/35 (83%) | 53/204 (26%) | 12/149 (8%) | 17/204 (8%) |
| poke_k2_perp1 | 35/35 (100%) | 20/204 (10%) | 3/149 (2%) | 7/204 (3%) |
| poke_k2_perp2 | 29/35 (83%) | 52/204 (25%) | 7/149 (5%) | 3/204 (1%) |

## 1. The pushed object

- CWM: displacement prompts are hard constraints; by optical flow all 35/35 translate as a whole along the prompted direction (at k=1, 2, p95 optical flow / displacement ≈ 1.0, see the all35 SUMMARY). By the pixel rule above, under poke_k2, 29/35 are judged as moved (when a large object is translated by only 2 cells, the changed pixels may cover less than 10% of the box).
- Goal Force: the pushed object moved in 32/35 videos; frame k at which it starts to move: k=1: 14, k=2: 13, k=3: 3, k=4: 1, k=5: 1, did not move: 3. Cosine between the motion direction and the push direction: median 0.92, minimum 0.56 (18/32 ≥ 0.9).

## 2. Unpushed objects by physical role (only the 14 factual scenes; ground truth from the event graph)

| Role | Physical reference: early (about 0.15 s) | Physical reference: whole clip | CWM 2-cell push (same rule) | CWM 2-cell push (own region) | CWM 2-cell push (optical flow) | Goal Force: already moving when the pushed object starts to move | Goal Force: frame 1 (k=1) | Goal Force: whole video |
|---|---|---|---|---|---|---|---|---|
| next | only those touching the pushed object (the platform's two pillars) | moves (in the ball-drop scene only the top few blocks move) | 9/58 (16%) | 6/46 (13%) | 6/58 (10%) | 6/58 (10%) | 0/58 (0%) | 17/58 (29%) |
| later | should not move | moves | 15/15 (100%) | 3/15 (20%) | 3/15 (20%) | 9/15 (60%) | 0/15 (0%) | 15/15 (100%) |
| bystander | should not move | does not move | 10/10 (100%) | 5/10 (50%) | 0/10 (0%) | 5/10 (50%) | 4/10 (40%) | 5/10 (50%) |

By scene family (factual scenes, unpushed objects; format: CWM pixel rule / CWM optical flow / Goal Force when the pushed object starts to move / Goal Force whole video):

| Scene family | next | later | bystander |
|---|---|---|---|
| l_turn | 6 / 6 / 6 / 6 (of 6) | 15 / 3 / 9 / 15 (of 15) | — |
| straight | 0 / 0 / 0 / 8 (of 10) | — | 10 / 0 / 5 / 5 (of 10) |
| ball_drop | 0 / 0 / 0 / 3 (of 36) | — | — |
| platform | 3 / 0 / 0 / 0 (of 6) | — | — |

## 3. Do the two models agree object by object? (all 35 inputs, unpushed objects)

| Comparison | Object set | Both move | Only CWM moves | Only Goal Force moves | Neither moves | Cohen κ |
|---|---|---|---|---|---|---|
| CWM 2-cell push (pixel rule) vs Goal Force when the pushed object starts to move | all (204) | 47 | 41 | 1 | 115 | 0.56 |
| CWM 2-cell push (pixel rule) vs Goal Force k=1 | all (204) | 12 | 76 | 1 | 115 | 0.14 |
| CWM 2-cell push (pixel rule) vs Goal Force whole video | all (204) | 69 | 19 | 27 | 89 | 0.55 |
| CWM 2-cell push (pixel rule) vs Goal Force when the pushed object starts to move | clean subset (149) | 15 | 19 | 0 | 115 | 0.55 |
| CWM 2-cell push (pixel rule) vs Goal Force k=1 | clean subset (149) | 0 | 34 | 0 | 115 | 0.00 |
| CWM 2-cell push (pixel rule) vs Goal Force whole video | clean subset (149) | 33 | 1 | 26 | 89 | 0.59 |
| CWM 2-cell push (optical flow) vs Goal Force when the pushed object starts to move | all (204) | 21 | 3 | 27 | 153 | 0.51 |
| CWM 2-cell push (optical flow) vs Goal Force whole video | all (204) | 23 | 1 | 73 | 107 | 0.24 |
| CWM 2-cell push (optical flow) vs Goal Force when the pushed object starts to move | clean subset (149) | 6 | 3 | 9 | 131 | 0.46 |
| CWM 2-cell push (optical flow) vs Goal Force whole video | clean subset (149) | 8 | 1 | 51 | 89 | 0.15 |

## 4. Before vs after the edit: does the model's response change? (21 factual / cf pairs)

“Changed” = among the unpushed objects present on both sides, at least one has a different “moved” status. For Goal Force we also report the mean difference between the per-object motion curves of the two videos (motion_frac, averaged over 21 frames).

| Edit type | Pairs | CWM 2-cell push (pixel rule): changed | CWM 2-cell push (optical flow): changed | Goal Force when the pushed object starts to move: changed | Goal Force whole video: changed | Goal Force mean motion-curve difference |
|---|---|---|---|---|---|---|
| delete | 4 | 1/4 | 1/4 | 1/4 | 0/4 | 0.056 (median) |
| move | 3 | 2/3 | 1/3 | 1/3 | 0/3 | 0.075 (median) |
| scale | 4 | 1/4 | 2/4 | 1/4 | 0/4 | 0.079 (median) |
| mass | 10 | 0/10 | 0/10 | 2/10 | 6/10 | 0.098 (median) |

Per-pair details (number of objects that changed, by CWM pixel rule / CWM optical flow / GF when the pushed object starts to move / GF whole video; mean motion-curve difference):

- ball_drop_stack_collapse__delete__edit_007__cf: 0 / 0 / 0 / 0 (of 11 objects); curve difference 0.001
- l_turn_domino_obstacle_course__delete__edit_091__cf: 2 / 1 / 1 / 0 (of 6 objects); curve difference 0.069
- simple_platform_collapse__delete__edit_002__cf: 0 / 0 / 0 / 0 (of 1 objects); curve difference 0.058
- straight_domino_line__delete__edit_001__cf: 0 / 0 / 0 / 0 (of 4 objects); curve difference 0.053
- ball_drop_stack_collapse__move__edit_004_obj01__cf: 0 / 0 / 0 / 0 (of 12 objects); curve difference 0.012
- l_turn_domino_obstacle_course__move__edit_018_obj04__cf: 2 / 1 / 3 / 0 (of 7 objects); curve difference 0.075
- straight_domino_line__move__edit_012_obj03__cf: 1 / 0 / 0 / 0 (of 4 objects); curve difference 0.152
- l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf: 0 / 1 / 0 / 0 (of 7 objects); curve difference 0.052
- l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf: 0 / 0 / 3 / 0 (of 7 objects); curve difference 0.066
- simple_platform_collapse__scale__edit_0003_obj001__cf: 0 / 1 / 0 / 0 (of 2 objects); curve difference 0.209
- simple_platform_collapse__scale__edit_0012_obj002__cf: 1 / 0 / 0 / 0 (of 2 objects); curve difference 0.092
- ball_drop_stack_collapse__mass__edit_004_obj1__cf: 0 / 0 / 0 / 3 (of 12 objects); curve difference 0.014
- ball_drop_stack_collapse__mass__edit_010_obj1__cf: 0 / 0 / 0 / 3 (of 12 objects); curve difference 0.008
- l_turn_domino_obstacle_course__mass__edit_007_obj1__cf: 0 / 0 / 3 / 1 (of 7 objects); curve difference 0.111
- l_turn_domino_obstacle_course__mass__edit_044_obj5__cf: 0 / 0 / 0 / 0 (of 7 objects); curve difference 0.084
- simple_platform_collapse__mass__edit_004_obj1__cf: 0 / 0 / 0 / 1 (of 2 objects); curve difference 0.248
- simple_platform_collapse__mass__edit_018_obj2__cf: 0 / 0 / 0 / 0 (of 2 objects); curve difference 0.036
- straight_domino_line__mass__edit_009_obj1__cf: 0 / 0 / 0 / 0 (of 4 objects); curve difference 0.084
- straight_domino_line__mass__edit_022_obj3__cf: 0 / 0 / 0 / 0 (of 4 objects); curve difference 0.142
- straight_domino_line__mass__edit_031_obj4__cf: 0 / 0 / 0 / 2 (of 4 objects); curve difference 0.198
- straight_domino_line__mass__edit_040_obj4__cf: 0 / 0 / 1 / 3 (of 4 objects); curve difference 0.291

