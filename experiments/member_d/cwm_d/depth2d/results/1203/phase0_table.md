# 第 0 阶段：自然场景里，CWM 带动了哪些未被推物体

4 个事实场景（原图 f200 和 B 的重渲染各一份），框在 224 裁剪内的未被推物体。3D 距离用重渲染的几何（原图起始多米诺是倾斜的，l_turn 第二排比重渲染远 10 cm，距离只是近似）。

## 汇总

| 首帧 | 2D 关系 | 3D 距离 | 物体数 | 正推时动了 | 反推时动了 |
|---|---|---|---|---|---|
| 原图 | 2D 分开（> 2 px） | 3D ≥ 1.5 m | 19 | 1 | 0 |
| 原图 | 2D 相接或重叠（≤ 2 px） | 3D < 1.5 m | 1 | 1 | 0 |
| 原图 | 2D 相接或重叠（≤ 2 px） | 3D ≥ 1.5 m | 5 | 1 | 1 |
| 重渲染 | 2D 分开（> 2 px） | 3D ≥ 1.5 m | 20 | 2 | 2 |
| 重渲染 | 2D 相接或重叠（≤ 2 px） | 3D < 1.5 m | 1 | 1 | 1 |
| 重渲染 | 2D 相接或重叠（≤ 2 px） | 3D ≥ 1.5 m | 4 | 4 | 4 |

## 逐物体

| 首帧 | 场景 | 物体 | 角色 | 2D 框间隙 px(224) | 3D 距离 m | 正推 2 格 | 反推 2 格 |
|---|---|---|---|---|---|---|---|
| 原图 | l | Domino_2 | first_leg | -14 | 1.0 | 动 | · |
| 原图 | l | Domino_3 | first_leg | 9 | 2.0 | 动 | · |
| 原图 | l | Domino_4_Corner | corner | 29 | 3.0 | · | · |
| 原图 | l | Domino_5 | second_leg | 23 | 3.6 | · | · |
| 原图 | l | Domino_6 | second_leg | 2 | 3.9 | · | · |
| 原图 | l | Domino_7 | second_leg | -15 | 4.4 | 动 | · |
| 原图 | l | Final_Target_Sphere | target | -10 | 5.3 | · | · |
| 原图 | straight | Domino_Wood1 | wood | 9 | 1.5 | · | · |
| 原图 | straight | Domino_Wood2 | wood | 64 | 3.0 | · | · |
| 原图 | straight | Vase_Back1 | bystander | -18 | 4.0 | · | 动 |
| 原图 | straight | Vase_Back2 | bystander | -14 | 4.7 | · | · |
| 原图 | ball | Block_0_0 | stack | 96 | 5.2 | · | · |
| 原图 | ball | Block_0_1 | stack | 95 | 5.0 | · | · |
| 原图 | ball | Block_1_0 | stack | 88 | 4.7 | · | · |
| 原图 | ball | Block_1_1 | stack | 93 | 4.7 | · | · |
| 原图 | ball | Block_2_0 | stack | 78 | 4.4 | · | · |
| 原图 | ball | Block_2_1 | stack | 77 | 4.3 | · | · |
| 原图 | ball | Block_3_0 | stack | 69 | 3.9 | · | · |
| 原图 | ball | Block_3_1 | stack | 74 | 3.9 | · | · |
| 原图 | ball | Block_4_0 | stack | 60 | 3.6 | · | · |
| 原图 | ball | Block_4_1 | stack | 58 | 3.5 | · | · |
| 原图 | ball | Block_5_0 | stack | 50 | 3.2 | · | · |
| 原图 | ball | Block_5_1 | stack | 55 | 3.2 | · | · |
| 原图 | simple | Tower_Base | red | -3 | 3.2 | · | · |
| 原图 | simple | Target_Pillar | green | 19 | 4.0 | · | · |
| 重渲染 | l | Domino_2 | first_leg | 1 | 1.0 | 动 | 动 |
| 重渲染 | l | Domino_3 | first_leg | 24 | 2.0 | 动 | 动 |
| 重渲染 | l | Domino_4_Corner | corner | 43 | 3.0 | 动 | · |
| 重渲染 | l | Domino_5 | second_leg | 40 | 3.6 | · | · |
| 重渲染 | l | Domino_6 | second_leg | 19 | 3.9 | · | 动 |
| 重渲染 | l | Domino_7 | second_leg | -1 | 4.4 | 动 | 动 |
| 重渲染 | l | Final_Target_Sphere | target | -8 | 5.3 | 动 | 动 |
| 重渲染 | straight | Domino_Wood1 | wood | 45 | 1.5 | · | · |
| 重渲染 | straight | Domino_Wood2 | wood | 99 | 3.0 | · | · |
| 重渲染 | straight | Vase_Back1 | bystander | -5 | 4.0 | 动 | 动 |
| 重渲染 | straight | Vase_Back2 | bystander | 24 | 4.7 | · | · |
| 重渲染 | ball | Block_0_0 | stack | 99 | 5.2 | · | · |
| 重渲染 | ball | Block_0_1 | stack | 97 | 5.0 | · | · |
| 重渲染 | ball | Block_1_0 | stack | 90 | 4.7 | · | · |
| 重渲染 | ball | Block_1_1 | stack | 96 | 4.7 | · | · |
| 重渲染 | ball | Block_2_0 | stack | 81 | 4.4 | · | · |
| 重渲染 | ball | Block_2_1 | stack | 79 | 4.3 | · | · |
| 重渲染 | ball | Block_3_0 | stack | 72 | 3.9 | · | · |
| 重渲染 | ball | Block_3_1 | stack | 77 | 3.9 | · | · |
| 重渲染 | ball | Block_4_0 | stack | 63 | 3.6 | · | · |
| 重渲染 | ball | Block_4_1 | stack | 61 | 3.5 | · | · |
| 重渲染 | ball | Block_5_0 | stack | 53 | 3.2 | · | · |
| 重渲染 | ball | Block_5_1 | stack | 58 | 3.2 | · | · |
| 重渲染 | simple | Tower_Base | red | -3 | 3.2 | 动 | 动 |
| 重渲染 | simple | Target_Pillar | green | 18 | 4.0 | · | · |

## 更正（2026-12-06）
"3D 距离"是物体原点之间的距离，不是表面距离。simple 场景的 Tower_Base 原点离被推的 Heavy_Top_Block 3.2 m，但它托着这块木块，两者接触，应归入"3D < 1.5 m"。归正后，"重渲染｜2D 相接或重叠｜3D ≥ 1.5 m"是 3 个物体，正推、反推都 3/3；"原图"同一格是 4 个物体，正推、反推各 1/4。同一格里其余画面相接的物体（Domino_7、Final_Target_Sphere、Vase_Back1、Vase_Back2）离被推物体的原点距离都在 4 m 以上，远大于这些物体自身的尺寸，不可能接触。
