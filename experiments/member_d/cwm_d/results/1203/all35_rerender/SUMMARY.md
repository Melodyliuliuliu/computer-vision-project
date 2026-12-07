# CWM displacement prompts: all 15 CausalCascade scenes (all35_rerender)

- Model cwm_dynamics @ c3a4d6a, `vitb_8x8patch_3frames` (epoch 399), device mps, torch 2.7.1
- Run: 2026-12-03 19:31:11 → 2026-12-03 19:38:18, total time 7.2 minutes
- Displacement of k cells = 8k px (at 224 resolution); “moved” = mean optical flow ≥ 1 px, moving pixels ≥ 20%, cosine with the displacement direction ≥ 0.7
- Region: the object box minus the parts overlapping other objects' boxes (exclusive region, ≥20 px), otherwise the whole box; the prompted patch is excluded from the statistics

## 1. Controls (noise floor)

| Condition | Background mean flow: median / max | Max object mean flow | Objects judged “moved” |
|---|---|---|---|
| anchors_only | 0.020 / 0.029 | 0.04 | 0 / 103 |
| background_k2 | 0.537 / 1.528 | 1.80 | 5 / 103 |

## 2. Motion completion of the pushed object

| Condition | Moved | Smear (did not move but pixels changed) | Median mean flow (px) | p95 flow / displacement (median) | Median direction cosine |
|---|---|---|---|---|---|
| poke_k1 | 15/15 | 0 | 6.59 | 1.00 | 1.00 |
| poke_k2 | 15/15 | 0 | 13.60 | 1.01 | 1.00 |
| poke_k3 | 15/15 | 0 | 19.86 | 1.02 | 0.99 |
| poke_k2_reversed | 15/15 | 0 | 13.91 | 1.00 | 1.00 |
| poke_k2_perp1 | 7/15 | 5 | 6.76 | 0.43 | 0.99 |
| poke_k2_perp2 | 11/15 | 1 | 8.36 | 0.52 | 1.00 |


## 3. Unprompted objects: in which push direction do they move?

Unprompted objects inside the crop: 88. Never move: 55; move only under the forward push (push-like): 3; move in at least 3 directions (grouped): 7; other combinations (partial): 23.

| Scene | Object | Role | Distance to the force point (px) | Type | Forward / reverse / perp. 1 / perp. 2: mean flow | Exclusive region px |
|---|---|---|---|---|---|---|
| l_turn_domino_obstacle_course__delete__edit_091__cf__rr | Final_Target_Sphere | target | 40 | grouped | **12.3** / **12.8** / 1.0 / **7.4** | 459 |
| l_turn_domino_obstacle_course__factual__rr | Final_Target_Sphere | target | 40 | grouped | **12.6** / **12.9** / 2.0 / **7.8** | 459 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf__rr | Final_Target_Sphere | target | 40 | grouped | **12.4** / **12.8** / 0.9 / **7.5** | 459 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf__rr | Final_Target_Sphere | target | 40 | grouped | **12.5** / **12.8** / 1.1 / **7.2** | 459 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf__rr | Final_Target_Sphere | target | 40 | grouped | **12.6** / **12.9** / 1.6 / **7.6** | 459 |
| simple_platform_collapse__delete__edit_002__cf__rr | Tower_Base | red | 54 | grouped | **11.7** / **11.4** / **12.8** / **6.1** | 852 |
| simple_platform_collapse__factual__rr | Tower_Base | red | 54 | grouped | **10.6** / **5.6** / **13.1** / 2.6 | 852 |
| l_turn_domino_obstacle_course__delete__edit_091__cf__rr | Domino_2 | first_leg | 26 | partial | **13.7** / **15.3** / 0.5 / 5.7 | 935 |
| l_turn_domino_obstacle_course__delete__edit_091__cf__rr | Domino_6 | second_leg | 56 | partial | **2.1** / **6.9** / 0.2 / 0.5 | 942 |
| l_turn_domino_obstacle_course__delete__edit_091__cf__rr | Domino_7 | second_leg | 48 | partial | **2.2** / **12.5** / 0.2 / 0.7 | 534 |
| l_turn_domino_obstacle_course__factual__rr | Domino_2 | first_leg | 26 | partial | **14.6** / **15.4** / 4.3 / 6.5 | 885 |
| l_turn_domino_obstacle_course__factual__rr | Domino_3 | first_leg | 50 | partial | **1.4** / **2.1** / 0.3 / 0.1 | 477 |
| l_turn_domino_obstacle_course__factual__rr | Domino_6 | second_leg | 56 | partial | 0.5 / **3.6** / 0.2 / 0.1 | 384 |
| l_turn_domino_obstacle_course__factual__rr | Domino_7 | second_leg | 48 | partial | **2.2** / **12.3** / 0.3 / 1.3 | 534 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf__rr | Domino_2 | first_leg | 26 | partial | **14.1** / **15.3** / 2.1 / 0.3 | 885 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf__rr | Domino_6 | second_leg | 56 | partial | 0.3 / **3.0** / 0.1 / 0.2 | 384 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf__rr | Domino_7 | second_leg | 48 | partial | **2.0** / **12.0** / 0.1 / 0.3 | 534 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf__rr | Domino_2 | first_leg | 26 | partial | **14.7** / **15.4** / 1.1 / 1.3 | 885 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf__rr | Domino_6 | second_leg | 56 | partial | **4.0** / **8.9** / 0.2 / 0.3 | 550 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf__rr | Domino_7 | second_leg | 48 | partial | **2.2** / **12.3** / 0.2 / 0.9 | 534 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf__rr | Domino_2 | first_leg | 26 | partial | **14.4** / **15.4** / 3.8 / 6.7 | 885 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf__rr | Domino_3 | first_leg | 50 | partial | 0.7 / **2.3** / 0.3 / 0.2 | 505 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf__rr | Domino_6 | second_leg | 56 | partial | 0.7 / **3.6** / 0.2 / 0.3 | 384 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf__rr | Domino_7 | second_leg | 48 | partial | **2.4** / **12.4** / 0.2 / 2.1 | 534 |
| simple_platform_collapse__scale__edit_0003_obj001__cf__rr | Tower_Base | red | 54 | partial | **7.3** / **10.9** / 0.2 / 0.4 | 900 |
| straight_domino_line__delete__edit_001__cf__rr | Vase_Back1 | bystander | 22 | partial | **10.3** / **10.6** / 0.1 / 0.1 | 526 |
| straight_domino_line__delete__edit_001__cf__rr | Vase_Back2 | bystander | 44 | partial | 5.9 / **8.9** / 0.1 / 0.0 | 705 |
| straight_domino_line__factual__rr | Vase_Back1 | bystander | 22 | partial | **10.2** / **8.5** / 0.1 / 0.1 | 526 |
| straight_domino_line__move__edit_012_obj03__cf__rr | Vase_Back1 | bystander | 22 | partial | **10.5** / **10.7** / 0.1 / 0.1 | 526 |
| straight_domino_line__move__edit_012_obj03__cf__rr | Vase_Back2 | bystander | 44 | partial | 6.5 / **10.3** / 0.1 / 0.1 | 705 |
| l_turn_domino_obstacle_course__factual__rr | Domino_4_Corner | corner | 72 | push-like | **1.2** / 0.1 / 0.3 / 0.1 | 604 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf__rr | Domino_3 | first_leg | 49 | push-like | **2.4** / 0.3 / 0.2 / 0.2 | 477 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf__rr | Domino_4_Corner | corner | 72 | push-like | **1.4** / 0.2 / 0.3 / 0.2 | 376 |

## 4. Before and after the edits (factual vs cf)

- Number of groups whose input images are byte-identical: 0

| cf scene | Paired factual | Same input? | Unprompted objects that move under the forward push (factual → cf) |
|---|---|---|---|

## 5. Run time

- Per scene (8 conditions + plotting): median 29.0 s, max 38.6 s; total 7.1 minutes

