## 1. Duplicate inputs: the 35 generations have 19 distinct first frames; the 14 factual scenes have 4 distinct ones
- e8581b81: 5 generations ['straight_domino_line__factual', 'straight_domino_line__mass__edit_009_obj1__factual', 'straight_domino_line__mass__edit_022_obj3__factual', 'straight_domino_line__mass__edit_031_obj4__factual', 'straight_domino_line__mass__edit_040_obj4__factual']; max difference of the Goal Force motion curve from the first one = 0.735, 0.716, 0.794, 0.163
- d03b6103: 4 generations ['straight_domino_line__mass__edit_009_obj1__cf', 'straight_domino_line__mass__edit_022_obj3__cf', 'straight_domino_line__mass__edit_031_obj4__cf', 'straight_domino_line__mass__edit_040_obj4__cf']; max difference of the Goal Force motion curve from the first one = 0.581, 0.382, 0.763
- 9d0e93e9: 3 generations ['ball_drop_stack_collapse__factual', 'ball_drop_stack_collapse__mass__edit_004_obj1__factual', 'ball_drop_stack_collapse__mass__edit_010_obj1__factual']; max difference of the Goal Force motion curve from the first one = 0.274, 0.011
- 60e2c93c: 3 generations ['l_turn_domino_obstacle_course__factual', 'l_turn_domino_obstacle_course__mass__edit_007_obj1__factual', 'l_turn_domino_obstacle_course__mass__edit_044_obj5__factual']; max difference of the Goal Force motion curve from the first one = 0.172, 0.250
- 3560f5f3: 3 generations ['simple_platform_collapse__factual', 'simple_platform_collapse__mass__edit_004_obj1__factual', 'simple_platform_collapse__mass__edit_018_obj2__factual']; max difference of the Goal Force motion curve from the first one = 0.764, 0.020
- a97cee0c: 2 generations ['ball_drop_stack_collapse__mass__edit_004_obj1__cf', 'ball_drop_stack_collapse__mass__edit_010_obj1__cf']; max difference of the Goal Force motion curve from the first one = 0.152
- 2e5c7baa: 2 generations ['l_turn_domino_obstacle_course__mass__edit_007_obj1__cf', 'l_turn_domino_obstacle_course__mass__edit_044_obj5__cf']; max difference of the Goal Force motion curve from the first one = 0.360
- 11bc46fd: 2 generations ['simple_platform_collapse__mass__edit_004_obj1__cf', 'simple_platform_collapse__mass__edit_018_obj2__cf']; max difference of the Goal Force motion curve from the first one = 0.295

## 2. Where the agreement comes from: 2×2 per scene family (Goal Force = already moving when the pushed object starts to move; all 35 inputs)

| CWM ruler | Scene family | Objects | Both move | Only CWM | Only GF | Neither moves | Cohen κ |
|---|---|---|---|---|---|---|---|
| pixel rule | l_turn | 62 | 37 | 21 | 1 | 3 | 0.12 |
| pixel rule | straight | 44 | 10 | 13 | 0 | 21 | 0.42 |
| pixel rule | ball_drop | 83 | 0 | 0 | 0 | 83 | nan |
| pixel rule | platform | 15 | 0 | 7 | 0 | 8 | 0.00 |
| optical flow | l_turn | 62 | 21 | 2 | 17 | 22 | 0.42 |
| optical flow | straight | 44 | 0 | 0 | 10 | 34 | 0.00 |
| optical flow | ball_drop | 83 | 0 | 0 | 0 | 83 | nan |
| optical flow | platform | 15 | 0 | 1 | 0 | 14 | 0.00 |

## 3. Unpushed objects that CWM moves according to optical flow (14 factual scenes, poke_k2)

| Generation | Object | Event-graph role | Box touches the pushed object's box | Distance to push point px(224) | Also moves under reverse push | Goal Force start frame / pushed object start frame |
|---|---|---|---|---|---|---|
| l_turn_domino_obstacle_course__factual | Domino_2 | next (first_leg) | True | 23.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__factual | Domino_3 | next (first_leg) | False | 47.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__factual | Domino_7 | later (second_leg) | True | 48.6 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_2 | next (first_leg) | True | 23.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_3 | next (first_leg) | False | 47.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_7 | later (second_leg) | True | 48.6 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_2 | next (first_leg) | True | 23.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_3 | next (first_leg) | False | 47.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_7 | later (second_leg) | True | 48.6 | False | 2 / 2 |

## 4. later / bystander objects that Goal Force already moves when the pushed object starts to move (14 factual scenes)

| Generation | Object | Role | Box touches the pushed object's box | Goal Force start frame / pushed object start frame |
|---|---|---|---|---|
| l_turn_domino_obstacle_course__factual | Domino_6 | later | False | 2 / 2 |
| l_turn_domino_obstacle_course__factual | Domino_7 | later | True | 2 / 2 |
| l_turn_domino_obstacle_course__factual | Final_Target_Sphere | later | True | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_6 | later | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_7 | later | True | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Final_Target_Sphere | later | True | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_6 | later | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_7 | later | True | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Final_Target_Sphere | later | True | 2 / 2 |
| straight_domino_line__factual | Vase_Back2 | bystander | True | 1 / 1 |
| straight_domino_line__mass__edit_009_obj1__factual | Vase_Back2 | bystander | True | 1 / 1 |
| straight_domino_line__mass__edit_022_obj3__factual | Vase_Back2 | bystander | True | 5 / 5 |
| straight_domino_line__mass__edit_031_obj4__factual | Vase_Back2 | bystander | True | 1 / 1 |
| straight_domino_line__mass__edit_040_obj4__factual | Vase_Back2 | bystander | True | 1 / 1 |
