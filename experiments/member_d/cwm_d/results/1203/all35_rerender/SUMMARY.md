# CWM 位移提示：全部 15 个 CausalCascade 场景（all35_rerender）

- 模型 cwm_dynamics @ c3a4d6a，`vitb_8x8patch_3frames`（epoch 399），设备 mps，torch 2.7.1
- 运行：2026-12-03 19:31:11 → 2026-12-03 19:38:18，总耗时 7.2 分钟
- 位移 k 格 = 8k px（224 分辨率）；“动了”= 平均光流 ≥ 1 px、运动像素 ≥ 20%、与位移方向余弦 ≥ 0.7
- 区域：物体框去掉与其他物体框重叠的部分（独占区域，≥20 px），否则用整框；被提示的 patch 不计入统计

## 1. 对照（噪声底线）

| 条件 | 背景平均光流：中位数 / 最大 | 物体平均光流最大值 | 被判为“动了”的物体数 |
|---|---|---|---|
| anchors_only | 0.020 / 0.029 | 0.04 | 0 / 103 |
| background_k2 | 0.537 / 1.528 | 1.80 | 5 / 103 |

## 2. 被推物体的运动补全

| 条件 | 动了 | 拖影（没动但像素变了） | 平均光流中位数 (px) | p95 光流 / 位移（中位数） | 方向余弦中位数 |
|---|---|---|---|---|---|
| poke_k1 | 15/15 | 0 | 6.59 | 1.00 | 1.00 |
| poke_k2 | 15/15 | 0 | 13.60 | 1.01 | 1.00 |
| poke_k3 | 15/15 | 0 | 19.86 | 1.02 | 0.99 |
| poke_k2_reversed | 15/15 | 0 | 13.91 | 1.00 | 1.00 |
| poke_k2_perp1 | 7/15 | 5 | 6.76 | 0.43 | 0.99 |
| poke_k2_perp2 | 11/15 | 1 | 8.36 | 0.52 | 1.00 |


## 3. 未被提示物体：往哪个方向推时它会动

裁剪范围内的未被提示物体共 88 个：从不动 55，只在正向推时动（push-like）3，至少 3 个方向都动（grouped）7，其他组合（partial）23。

| 场景 | 物体 | 角色 | 距施力点 (px) | 类型 | 正 / 反 / 垂1 / 垂2：平均光流 | 独占区域 px |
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

## 4. 编辑前后（factual 对 cf）

- 输入图逐字节相同的组：0 组

| cf 场景 | 对照的 factual | 输入相同？ | 正向推时会动的未被提示物体（factual → cf） |
|---|---|---|---|

## 5. 耗时

- 每个场景（8 种条件 + 画图）中位数 29.0 s，最大 38.6 s；合计 7.1 分钟

