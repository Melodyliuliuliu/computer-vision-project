# CWM displacement prompts: all 35 CausalCascade scenes (all35)

- Model cwm_dynamics @ c3a4d6a, `vitb_8x8patch_3frames` (epoch 399), device mps, torch 2.7.1
- Run: 2026-12-03 15:56:35 → 2026-12-03 16:09:18, total time 12.9 minutes
- Displacement of k cells = 8k px (at 224 resolution); “moved” = mean optical flow ≥ 1 px, moving pixels ≥ 20%, cosine with the displacement direction ≥ 0.7
- Region: the object box minus the parts overlapping other objects' boxes (exclusive region, ≥20 px), otherwise the whole box; the prompted patch is excluded from the statistics

## 1. Controls (noise floor)

| Condition | Background mean flow: median / max | Max object mean flow | Objects judged “moved” |
|---|---|---|---|
| anchors_only | 0.020 / 0.031 | 0.05 | 0 / 239 |
| background_k2 | 0.030 / 0.155 | 0.25 | 0 / 239 |

## 2. Motion completion of the pushed object

| Condition | Moved | Smear (did not move but pixels changed) | Median mean flow (px) | p95 flow / displacement (median) | Median direction cosine |
|---|---|---|---|---|---|
| poke_k1 | 35/35 | 0 | 4.50 | 0.99 | 1.00 |
| poke_k2 | 35/35 | 0 | 7.12 | 1.03 | 1.00 |
| poke_k3 | 29/35 | 6 | 10.99 | 0.95 | 0.98 |
| poke_k2_reversed | 35/35 | 0 | 7.51 | 1.02 | 0.96 |
| poke_k2_perp1 | 15/35 | 20 | 6.99 | 0.72 | 0.70 |
| poke_k2_perp2 | 24/35 | 11 | 6.82 | 0.70 | 0.81 |

- Scenes where the pushed object did not move under poke_k3: ball_drop_stack_collapse__delete__edit_007__cf (smear, flow 0.70, pixel diff 0.069); ball_drop_stack_collapse__factual (smear, flow 0.05, pixel diff 0.066); ball_drop_stack_collapse__mass__edit_004_obj1__cf (smear, flow 0.88, pixel diff 0.069); ball_drop_stack_collapse__mass__edit_004_obj1__factual (smear, flow 0.05, pixel diff 0.066); ball_drop_stack_collapse__mass__edit_010_obj1__cf (smear, flow 0.88, pixel diff 0.069); ball_drop_stack_collapse__mass__edit_010_obj1__factual (smear, flow 0.05, pixel diff 0.066)

## 3. Unprompted objects: in which push direction do they move?

Unprompted objects inside the crop: 204. Never move: 162; move only under the forward push (push-like): 20; move in at least 3 directions (grouped): 2; other combinations (partial): 20.

| Scene | Object | Role | Distance to the force point (px) | Type | Forward / reverse / perp. 1 / perp. 2: mean flow | Exclusive region px |
|---|---|---|---|---|---|---|
| simple_platform_collapse__delete__edit_002__cf | Tower_Base | red | 54 | grouped | 0.1 / **1.1** / **14.4** / **9.4** | 852 |
| simple_platform_collapse__scale__edit_0003_obj001__cf | Tower_Base | red | 54 | grouped | **9.2** / **10.7** / **2.2** / 0.3 | 900 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf | Domino_2 | first_leg | 24 | partial | **10.6** / **1.0** / 0.1 / 0.3 | 305 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf | Domino_3 | first_leg | 46 | partial | **9.6** / **1.5** / 0.1 / 0.3 | 467 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf | Domino_7 | second_leg | 49 | partial | **2.8** / **1.3** / 0.0 / 0.1 | 469 |
| simple_platform_collapse__factual | Tower_Base | red | 54 | partial | 0.1 / 0.1 / **11.2** / 0.1 | 852 |
| simple_platform_collapse__mass__edit_004_obj1__cf | Tower_Base | red | 54 | partial | 0.1 / 0.2 / **14.4** / **9.2** | 852 |
| simple_platform_collapse__mass__edit_004_obj1__factual | Tower_Base | red | 54 | partial | 0.1 / 0.1 / **11.2** / 0.1 | 852 |
| simple_platform_collapse__mass__edit_018_obj2__cf | Tower_Base | red | 54 | partial | 0.1 / 0.2 / **14.4** / **9.2** | 852 |
| simple_platform_collapse__mass__edit_018_obj2__factual | Tower_Base | red | 54 | partial | 0.1 / 0.1 / **11.2** / 0.1 | 852 |
| straight_domino_line__delete__edit_001__cf | Vase_Back1 | bystander | 23 | partial | 0.1 / **4.3** / 0.1 / 0.8 | 171 |
| straight_domino_line__factual | Vase_Back1 | bystander | 23 | partial | 0.1 / **3.8** / 0.0 / 0.3 | 171 |
| straight_domino_line__mass__edit_009_obj1__cf | Vase_Back1 | bystander | 23 | partial | 0.2 / **4.4** / 0.1 / 0.7 | 171 |
| straight_domino_line__mass__edit_009_obj1__factual | Vase_Back1 | bystander | 23 | partial | 0.1 / **3.8** / 0.0 / 0.3 | 171 |
| straight_domino_line__mass__edit_022_obj3__cf | Vase_Back1 | bystander | 23 | partial | 0.2 / **4.4** / 0.1 / 0.7 | 171 |
| straight_domino_line__mass__edit_022_obj3__factual | Vase_Back1 | bystander | 23 | partial | 0.1 / **3.8** / 0.0 / 0.3 | 171 |
| straight_domino_line__mass__edit_031_obj4__cf | Vase_Back1 | bystander | 23 | partial | 0.2 / **4.4** / 0.1 / 0.7 | 171 |
| straight_domino_line__mass__edit_031_obj4__factual | Vase_Back1 | bystander | 23 | partial | 0.1 / **3.8** / 0.0 / 0.3 | 171 |
| straight_domino_line__mass__edit_040_obj4__cf | Vase_Back1 | bystander | 23 | partial | 0.2 / **4.4** / 0.1 / 0.7 | 171 |
| straight_domino_line__mass__edit_040_obj4__factual | Vase_Back1 | bystander | 23 | partial | 0.1 / **3.8** / 0.0 / 0.3 | 171 |
| straight_domino_line__move__edit_012_obj03__cf | Vase_Back1 | bystander | 23 | partial | 0.2 / **4.4** / 0.1 / 0.8 | 171 |
| straight_domino_line__move__edit_012_obj03__cf | Vase_Back2 | bystander | 29 | partial | 0.2 / **1.1** / 0.2 / 0.3 | 324 |
| l_turn_domino_obstacle_course__delete__edit_091__cf | Domino_2 | first_leg | 24 | push-like | **7.9** / 0.0 / 0.1 / 0.1 | 357 |
| l_turn_domino_obstacle_course__factual | Domino_2 | first_leg | 24 | push-like | **1.1** / 0.1 / 0.3 / 0.1 | 305 |
| l_turn_domino_obstacle_course__factual | Domino_3 | first_leg | 48 | push-like | **8.6** / 0.1 / 0.6 / 0.1 | 479 |
| l_turn_domino_obstacle_course__factual | Domino_7 | second_leg | 49 | push-like | **1.1** / 0.1 / 0.1 / 0.1 | 469 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__cf | Domino_2 | first_leg | 24 | push-like | **1.4** / 0.1 / 0.2 / 0.1 | 305 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__cf | Domino_3 | first_leg | 48 | push-like | **9.1** / 0.1 / 0.4 / 0.1 | 479 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__cf | Domino_7 | second_leg | 49 | push-like | **2.0** / 0.2 / 0.1 / 0.1 | 469 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_2 | first_leg | 24 | push-like | **1.1** / 0.1 / 0.3 / 0.1 | 305 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_3 | first_leg | 48 | push-like | **8.6** / 0.1 / 0.6 / 0.1 | 479 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_7 | second_leg | 49 | push-like | **1.1** / 0.1 / 0.1 / 0.1 | 469 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__cf | Domino_2 | first_leg | 24 | push-like | **1.4** / 0.1 / 0.2 / 0.1 | 305 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__cf | Domino_3 | first_leg | 48 | push-like | **9.1** / 0.1 / 0.4 / 0.1 | 479 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__cf | Domino_7 | second_leg | 49 | push-like | **2.0** / 0.2 / 0.1 / 0.1 | 469 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_2 | first_leg | 24 | push-like | **1.1** / 0.1 / 0.3 / 0.1 | 305 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_3 | first_leg | 48 | push-like | **8.6** / 0.1 / 0.6 / 0.1 | 479 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_7 | second_leg | 49 | push-like | **1.1** / 0.1 / 0.1 / 0.1 | 469 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf | Domino_2 | first_leg | 24 | push-like | **1.0** / 0.4 / 0.1 / 0.1 | 305 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf | Domino_3 | first_leg | 48 | push-like | **8.1** / 0.3 / 0.1 / 0.1 | 521 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf | Domino_2 | first_leg | 24 | push-like | **7.3** / 0.2 / 0.7 / 0.1 | 305 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf | Domino_3 | first_leg | 48 | push-like | **8.9** / 0.1 / 0.8 / 0.1 | 514 |

## 4. Before and after the edits (factual vs cf)

- Number of groups whose input images are byte-identical: 8. The groups: ball_drop_stack_collapse__factual = ball_drop_stack_collapse__mass__edit_004_obj1__factual = ball_drop_stack_collapse__mass__edit_010_obj1__factual; ball_drop_stack_collapse__mass__edit_004_obj1__cf = ball_drop_stack_collapse__mass__edit_010_obj1__cf; l_turn_domino_obstacle_course__factual = l_turn_domino_obstacle_course__mass__edit_007_obj1__factual = l_turn_domino_obstacle_course__mass__edit_044_obj5__factual; l_turn_domino_obstacle_course__mass__edit_007_obj1__cf = l_turn_domino_obstacle_course__mass__edit_044_obj5__cf; simple_platform_collapse__factual = simple_platform_collapse__mass__edit_004_obj1__factual = simple_platform_collapse__mass__edit_018_obj2__factual; simple_platform_collapse__mass__edit_004_obj1__cf = simple_platform_collapse__mass__edit_018_obj2__cf; straight_domino_line__factual = straight_domino_line__mass__edit_009_obj1__factual = straight_domino_line__mass__edit_022_obj3__factual = straight_domino_line__mass__edit_031_obj4__factual = straight_domino_line__mass__edit_040_obj4__factual; straight_domino_line__mass__edit_009_obj1__cf = straight_domino_line__mass__edit_022_obj3__cf = straight_domino_line__mass__edit_031_obj4__cf = straight_domino_line__mass__edit_040_obj4__cf
  - ball_drop_stack_collapse__factual vs ball_drop_stack_collapse__mass__edit_004_obj1__factual: poke_k2 prediction max pixel difference = 0
  - ball_drop_stack_collapse__factual vs ball_drop_stack_collapse__mass__edit_010_obj1__factual: poke_k2 prediction max pixel difference = 0
  - ball_drop_stack_collapse__mass__edit_004_obj1__cf vs ball_drop_stack_collapse__mass__edit_010_obj1__cf: poke_k2 prediction max pixel difference = 0
  - l_turn_domino_obstacle_course__factual vs l_turn_domino_obstacle_course__mass__edit_007_obj1__factual: poke_k2 prediction max pixel difference = 0
  - l_turn_domino_obstacle_course__factual vs l_turn_domino_obstacle_course__mass__edit_044_obj5__factual: poke_k2 prediction max pixel difference = 0
  - l_turn_domino_obstacle_course__mass__edit_007_obj1__cf vs l_turn_domino_obstacle_course__mass__edit_044_obj5__cf: poke_k2 prediction max pixel difference = 0
  - simple_platform_collapse__factual vs simple_platform_collapse__mass__edit_004_obj1__factual: poke_k2 prediction max pixel difference = 0
  - simple_platform_collapse__factual vs simple_platform_collapse__mass__edit_018_obj2__factual: poke_k2 prediction max pixel difference = 0
  - simple_platform_collapse__mass__edit_004_obj1__cf vs simple_platform_collapse__mass__edit_018_obj2__cf: poke_k2 prediction max pixel difference = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_009_obj1__factual: poke_k2 prediction max pixel difference = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_022_obj3__factual: poke_k2 prediction max pixel difference = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_031_obj4__factual: poke_k2 prediction max pixel difference = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_040_obj4__factual: poke_k2 prediction max pixel difference = 0
  - straight_domino_line__mass__edit_009_obj1__cf vs straight_domino_line__mass__edit_022_obj3__cf: poke_k2 prediction max pixel difference = 0
  - straight_domino_line__mass__edit_009_obj1__cf vs straight_domino_line__mass__edit_031_obj4__cf: poke_k2 prediction max pixel difference = 0
  - straight_domino_line__mass__edit_009_obj1__cf vs straight_domino_line__mass__edit_040_obj4__cf: poke_k2 prediction max pixel difference = 0

| cf scene | Paired factual | Same input? | Unprompted objects that move under the forward push (factual → cf) |
|---|---|---|---|
| ball_drop_stack_collapse__delete__edit_007__cf | ball_drop_stack_collapse__factual | no | none → none |
| ball_drop_stack_collapse__mass__edit_004_obj1__cf | ball_drop_stack_collapse__mass__edit_004_obj1__factual | no | none → none |
| ball_drop_stack_collapse__mass__edit_010_obj1__cf | ball_drop_stack_collapse__mass__edit_010_obj1__factual | no | none → none |
| ball_drop_stack_collapse__move__edit_004_obj01__cf | ball_drop_stack_collapse__factual | no | none → none |
| l_turn_domino_obstacle_course__delete__edit_091__cf | l_turn_domino_obstacle_course__factual | no | Domino_2, Domino_3, Domino_7 → Domino_2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__cf | l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | no | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3, Domino_7 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__cf | l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | no | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3, Domino_7 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf | l_turn_domino_obstacle_course__factual | no | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf | l_turn_domino_obstacle_course__factual | no | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf | l_turn_domino_obstacle_course__factual | no | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3, Domino_7 |
| simple_platform_collapse__delete__edit_002__cf | simple_platform_collapse__factual | no | none → none |
| simple_platform_collapse__mass__edit_004_obj1__cf | simple_platform_collapse__mass__edit_004_obj1__factual | no | none → none |
| simple_platform_collapse__mass__edit_018_obj2__cf | simple_platform_collapse__mass__edit_018_obj2__factual | no | none → none |
| simple_platform_collapse__scale__edit_0003_obj001__cf | simple_platform_collapse__factual | no | none → Tower_Base |
| simple_platform_collapse__scale__edit_0012_obj002__cf | simple_platform_collapse__factual | no | none → none |
| straight_domino_line__delete__edit_001__cf | straight_domino_line__factual | no | none → none |
| straight_domino_line__mass__edit_009_obj1__cf | straight_domino_line__mass__edit_009_obj1__factual | no | none → none |
| straight_domino_line__mass__edit_022_obj3__cf | straight_domino_line__mass__edit_022_obj3__factual | no | none → none |
| straight_domino_line__mass__edit_031_obj4__cf | straight_domino_line__mass__edit_031_obj4__factual | no | none → none |
| straight_domino_line__mass__edit_040_obj4__cf | straight_domino_line__mass__edit_040_obj4__factual | no | none → none |
| straight_domino_line__move__edit_012_obj03__cf | straight_domino_line__factual | no | none → none |

## 5. Run time

- Per scene (8 conditions + plotting): median 21.1 s, max 37.0 s; total 12.7 minutes

