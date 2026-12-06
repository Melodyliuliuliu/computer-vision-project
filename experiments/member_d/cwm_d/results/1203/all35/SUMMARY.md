# CWM 位移提示：全部 35 个 CausalCascade 场景（all35）

- 模型 cwm_dynamics @ c3a4d6a，`vitb_8x8patch_3frames`（epoch 399），设备 mps，torch 2.7.1
- 运行：2026-12-03 15:56:35 → 2026-12-03 16:09:18，总耗时 12.9 分钟
- 位移 k 格 = 8k px（224 分辨率）；“动了”= 平均光流 ≥ 1 px、运动像素 ≥ 20%、与位移方向余弦 ≥ 0.7
- 区域：物体框去掉与其他物体框重叠的部分（独占区域，≥20 px），否则用整框；被提示的 patch 不计入统计

## 1. 对照（噪声底线）

| 条件 | 背景平均光流：中位数 / 最大 | 物体平均光流最大值 | 被判为“动了”的物体数 |
|---|---|---|---|
| anchors_only | 0.020 / 0.031 | 0.05 | 0 / 239 |
| background_k2 | 0.030 / 0.155 | 0.25 | 0 / 239 |

## 2. 被推物体的运动补全

| 条件 | 动了 | 拖影（没动但像素变了） | 平均光流中位数 (px) | p95 光流 / 位移（中位数） | 方向余弦中位数 |
|---|---|---|---|---|---|
| poke_k1 | 35/35 | 0 | 4.50 | 0.99 | 1.00 |
| poke_k2 | 35/35 | 0 | 7.12 | 1.03 | 1.00 |
| poke_k3 | 29/35 | 6 | 10.99 | 0.95 | 0.98 |
| poke_k2_reversed | 35/35 | 0 | 7.51 | 1.02 | 0.96 |
| poke_k2_perp1 | 15/35 | 20 | 6.99 | 0.72 | 0.70 |
| poke_k2_perp2 | 24/35 | 11 | 6.82 | 0.70 | 0.81 |

- poke_k3 没动的场景：ball_drop_stack_collapse__delete__edit_007__cf（拖影，光流 0.70，像素差 0.069）；ball_drop_stack_collapse__factual（拖影，光流 0.05，像素差 0.066）；ball_drop_stack_collapse__mass__edit_004_obj1__cf（拖影，光流 0.88，像素差 0.069）；ball_drop_stack_collapse__mass__edit_004_obj1__factual（拖影，光流 0.05，像素差 0.066）；ball_drop_stack_collapse__mass__edit_010_obj1__cf（拖影，光流 0.88，像素差 0.069）；ball_drop_stack_collapse__mass__edit_010_obj1__factual（拖影，光流 0.05，像素差 0.066）

## 3. 未被提示物体：往哪个方向推时它会动

裁剪范围内的未被提示物体共 204 个：从不动 162，只在正向推时动（push-like）20，至少 3 个方向都动（grouped）2，其他组合（partial）20。

| 场景 | 物体 | 角色 | 距施力点 (px) | 类型 | 正 / 反 / 垂1 / 垂2：平均光流 | 独占区域 px |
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

## 4. 编辑前后（factual 对 cf）

- 输入图逐字节相同的组：8 组：ball_drop_stack_collapse__factual = ball_drop_stack_collapse__mass__edit_004_obj1__factual = ball_drop_stack_collapse__mass__edit_010_obj1__factual；ball_drop_stack_collapse__mass__edit_004_obj1__cf = ball_drop_stack_collapse__mass__edit_010_obj1__cf；l_turn_domino_obstacle_course__factual = l_turn_domino_obstacle_course__mass__edit_007_obj1__factual = l_turn_domino_obstacle_course__mass__edit_044_obj5__factual；l_turn_domino_obstacle_course__mass__edit_007_obj1__cf = l_turn_domino_obstacle_course__mass__edit_044_obj5__cf；simple_platform_collapse__factual = simple_platform_collapse__mass__edit_004_obj1__factual = simple_platform_collapse__mass__edit_018_obj2__factual；simple_platform_collapse__mass__edit_004_obj1__cf = simple_platform_collapse__mass__edit_018_obj2__cf；straight_domino_line__factual = straight_domino_line__mass__edit_009_obj1__factual = straight_domino_line__mass__edit_022_obj3__factual = straight_domino_line__mass__edit_031_obj4__factual = straight_domino_line__mass__edit_040_obj4__factual；straight_domino_line__mass__edit_009_obj1__cf = straight_domino_line__mass__edit_022_obj3__cf = straight_domino_line__mass__edit_031_obj4__cf = straight_domino_line__mass__edit_040_obj4__cf
  - ball_drop_stack_collapse__factual vs ball_drop_stack_collapse__mass__edit_004_obj1__factual：poke_k2 预测最大像素差 = 0
  - ball_drop_stack_collapse__factual vs ball_drop_stack_collapse__mass__edit_010_obj1__factual：poke_k2 预测最大像素差 = 0
  - ball_drop_stack_collapse__mass__edit_004_obj1__cf vs ball_drop_stack_collapse__mass__edit_010_obj1__cf：poke_k2 预测最大像素差 = 0
  - l_turn_domino_obstacle_course__factual vs l_turn_domino_obstacle_course__mass__edit_007_obj1__factual：poke_k2 预测最大像素差 = 0
  - l_turn_domino_obstacle_course__factual vs l_turn_domino_obstacle_course__mass__edit_044_obj5__factual：poke_k2 预测最大像素差 = 0
  - l_turn_domino_obstacle_course__mass__edit_007_obj1__cf vs l_turn_domino_obstacle_course__mass__edit_044_obj5__cf：poke_k2 预测最大像素差 = 0
  - simple_platform_collapse__factual vs simple_platform_collapse__mass__edit_004_obj1__factual：poke_k2 预测最大像素差 = 0
  - simple_platform_collapse__factual vs simple_platform_collapse__mass__edit_018_obj2__factual：poke_k2 预测最大像素差 = 0
  - simple_platform_collapse__mass__edit_004_obj1__cf vs simple_platform_collapse__mass__edit_018_obj2__cf：poke_k2 预测最大像素差 = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_009_obj1__factual：poke_k2 预测最大像素差 = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_022_obj3__factual：poke_k2 预测最大像素差 = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_031_obj4__factual：poke_k2 预测最大像素差 = 0
  - straight_domino_line__factual vs straight_domino_line__mass__edit_040_obj4__factual：poke_k2 预测最大像素差 = 0
  - straight_domino_line__mass__edit_009_obj1__cf vs straight_domino_line__mass__edit_022_obj3__cf：poke_k2 预测最大像素差 = 0
  - straight_domino_line__mass__edit_009_obj1__cf vs straight_domino_line__mass__edit_031_obj4__cf：poke_k2 预测最大像素差 = 0
  - straight_domino_line__mass__edit_009_obj1__cf vs straight_domino_line__mass__edit_040_obj4__cf：poke_k2 预测最大像素差 = 0

| cf 场景 | 对照的 factual | 输入相同？ | 正向推时会动的未被提示物体（factual → cf） |
|---|---|---|---|
| ball_drop_stack_collapse__delete__edit_007__cf | ball_drop_stack_collapse__factual | 否 | 无 → 无 |
| ball_drop_stack_collapse__mass__edit_004_obj1__cf | ball_drop_stack_collapse__mass__edit_004_obj1__factual | 否 | 无 → 无 |
| ball_drop_stack_collapse__mass__edit_010_obj1__cf | ball_drop_stack_collapse__mass__edit_010_obj1__factual | 否 | 无 → 无 |
| ball_drop_stack_collapse__move__edit_004_obj01__cf | ball_drop_stack_collapse__factual | 否 | 无 → 无 |
| l_turn_domino_obstacle_course__delete__edit_091__cf | l_turn_domino_obstacle_course__factual | 否 | Domino_2, Domino_3, Domino_7 → Domino_2 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__cf | l_turn_domino_obstacle_course__mass__edit_007_obj1__factual | 否 | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3, Domino_7 |
| l_turn_domino_obstacle_course__mass__edit_044_obj5__cf | l_turn_domino_obstacle_course__mass__edit_044_obj5__factual | 否 | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3, Domino_7 |
| l_turn_domino_obstacle_course__move__edit_018_obj04__cf | l_turn_domino_obstacle_course__factual | 否 | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3 |
| l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf | l_turn_domino_obstacle_course__factual | 否 | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3 |
| l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf | l_turn_domino_obstacle_course__factual | 否 | Domino_2, Domino_3, Domino_7 → Domino_2, Domino_3, Domino_7 |
| simple_platform_collapse__delete__edit_002__cf | simple_platform_collapse__factual | 否 | 无 → 无 |
| simple_platform_collapse__mass__edit_004_obj1__cf | simple_platform_collapse__mass__edit_004_obj1__factual | 否 | 无 → 无 |
| simple_platform_collapse__mass__edit_018_obj2__cf | simple_platform_collapse__mass__edit_018_obj2__factual | 否 | 无 → 无 |
| simple_platform_collapse__scale__edit_0003_obj001__cf | simple_platform_collapse__factual | 否 | 无 → Tower_Base |
| simple_platform_collapse__scale__edit_0012_obj002__cf | simple_platform_collapse__factual | 否 | 无 → 无 |
| straight_domino_line__delete__edit_001__cf | straight_domino_line__factual | 否 | 无 → 无 |
| straight_domino_line__mass__edit_009_obj1__cf | straight_domino_line__mass__edit_009_obj1__factual | 否 | 无 → 无 |
| straight_domino_line__mass__edit_022_obj3__cf | straight_domino_line__mass__edit_022_obj3__factual | 否 | 无 → 无 |
| straight_domino_line__mass__edit_031_obj4__cf | straight_domino_line__mass__edit_031_obj4__factual | 否 | 无 → 无 |
| straight_domino_line__mass__edit_040_obj4__cf | straight_domino_line__mass__edit_040_obj4__factual | 否 | 无 → 无 |
| straight_domino_line__move__edit_012_obj03__cf | straight_domino_line__factual | 否 | 无 → 无 |

## 5. 耗时

- 每个场景（8 种条件 + 画图）中位数 21.1 s，最大 37.0 s；合计 12.7 分钟

