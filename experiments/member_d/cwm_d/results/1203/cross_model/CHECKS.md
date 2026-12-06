## 1. 重复输入：35 个生成里有 19 张互不相同的首帧；14 个事实场景里有 4 张互不相同
- e8581b81：5 个生成 ['straight_domino_line__factual', 'straight_domino_line__mass__edit_009_obj1__factual', 'straight_domino_line__mass__edit_022_obj3__factual', 'straight_domino_line__mass__edit_031_obj4__factual', 'straight_domino_line__mass__edit_040_obj4__factual']；Goal Force 运动曲线与第一个的最大差 = 0.735, 0.716, 0.794, 0.163
- d03b6103：4 个生成 ['straight_domino_line__mass__edit_009_obj1__cf', 'straight_domino_line__mass__edit_022_obj3__cf', 'straight_domino_line__mass__edit_031_obj4__cf', 'straight_domino_line__mass__edit_040_obj4__cf']；Goal Force 运动曲线与第一个的最大差 = 0.581, 0.382, 0.763
- 9d0e93e9：3 个生成 ['ball_drop_stack_collapse__factual', 'ball_drop_stack_collapse__mass__edit_004_obj1__factual', 'ball_drop_stack_collapse__mass__edit_010_obj1__factual']；Goal Force 运动曲线与第一个的最大差 = 0.274, 0.011
- 60e2c93c：3 个生成 ['l_turn_domino_obstacle_course__factual', 'l_turn_domino_obstacle_course__mass__edit_007_obj1__factual', 'l_turn_domino_obstacle_course__mass__edit_044_obj5__factual']；Goal Force 运动曲线与第一个的最大差 = 0.172, 0.250
- 3560f5f3：3 个生成 ['simple_platform_collapse__factual', 'simple_platform_collapse__mass__edit_004_obj1__factual', 'simple_platform_collapse__mass__edit_018_obj2__factual']；Goal Force 运动曲线与第一个的最大差 = 0.764, 0.020
- a97cee0c：2 个生成 ['ball_drop_stack_collapse__mass__edit_004_obj1__cf', 'ball_drop_stack_collapse__mass__edit_010_obj1__cf']；Goal Force 运动曲线与第一个的最大差 = 0.152
- 2e5c7baa：2 个生成 ['l_turn_domino_obstacle_course__mass__edit_007_obj1__cf', 'l_turn_domino_obstacle_course__mass__edit_044_obj5__cf']；Goal Force 运动曲线与第一个的最大差 = 0.360
- 11bc46fd：2 个生成 ['simple_platform_collapse__mass__edit_004_obj1__cf', 'simple_platform_collapse__mass__edit_018_obj2__cf']；Goal Force 运动曲线与第一个的最大差 = 0.295

## 2. 一致性来自哪里：按场景族的 2×2（Goal Force = 被推物体开始动时已动；全部 35 个输入）

| CWM 尺子 | 场景族 | 物体数 | 都动 | 只有 CWM | 只有 GF | 都不动 | Cohen κ |
|---|---|---|---|---|---|---|---|
| 像素规则 | l_turn | 62 | 37 | 21 | 1 | 3 | 0.12 |
| 像素规则 | straight | 44 | 10 | 13 | 0 | 21 | 0.42 |
| 像素规则 | ball_drop | 83 | 0 | 0 | 0 | 83 | nan |
| 像素规则 | platform | 15 | 0 | 7 | 0 | 8 | 0.00 |
| 光流 | l_turn | 62 | 21 | 2 | 17 | 22 | 0.42 |
| 光流 | straight | 44 | 0 | 0 | 10 | 34 | 0.00 |
| 光流 | ball_drop | 83 | 0 | 0 | 0 | 83 | nan |
| 光流 | platform | 15 | 0 | 1 | 0 | 14 | 0.00 |

## 3. CWM 按光流推动的未被推物体（14 个事实场景，poke_k2）

| 生成 | 物体 | 事件图角色 | 框碰被推物体的框 | 距推点 px(224) | 反向推也动 | Goal Force 开始帧 / 被推物体开始帧 |
|---|---|---|---|---|---|---|
| l_turn_domino_obstacle_course__factual | Domino_2 | next（first_leg） | True | 23.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__factual | Domino_3 | next（first_leg） | False | 47.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__factual | Domino_7 | later（second_leg） | True | 48.6 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_2 | next（first_leg） | True | 23.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_3 | next（first_leg） | False | 47.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | Domino_7 | later（second_leg） | True | 48.6 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_2 | next（first_leg） | True | 23.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_3 | next（first_leg） | False | 47.9 | False | 2 / 2 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | Domino_7 | later（second_leg） | True | 48.6 | False | 2 / 2 |

## 4. Goal Force 在被推物体开始动时就已经动的 later / bystander 物体（14 个事实场景）

| 生成 | 物体 | 角色 | 框碰被推物体的框 | Goal Force 开始帧 / 被推物体开始帧 |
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
