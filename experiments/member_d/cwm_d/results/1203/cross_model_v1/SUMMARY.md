# CWM vs Goal Force：同一首帧、同一被推物体、同一施力方向（35 个 CausalCascade 输入）

- CWM：`results/1203/all35`（单步，预测 150 ms 后的一帧）。Goal Force：C `object_frames.csv`（part-c-probing@ce6f4c0，35 个生成视频，力 30、种子 5、官方 Level-1 提示词）。物理参考：CausalCascade 事件图。
- 判定规则对两个模型完全相同（C/B 的规则）：灰度差去掉全图中位数后 > 0.08 的像素占物体框 ≥ 10% 记为“动了”。
- 角色：trigger = 被推物体（第 1 阶段）；next = 连锁中紧接着的一组（第 2 阶段）；later = 更后面的阶段；bystander = 不在事件图里的静止物体。
- 只统计框 ≥ 50% 在 CWM 224 裁剪范围内的物体。“干净”子集 = 框不碰被推物体的框、也不碰 CWM 的推动格。

物体总数 271，在裁剪范围内 239（被推 35，未被推 204：next 137 / later 45 / bystander 22；其中干净 149）。

## 0. 规则在 CWM 上的对照（误报底线）

| CWM 条件 | 被推物体判为动了 | 未被推物体判为动了 | 其中干净子集 |
|---|---|---|---|
| anchors_only | 0/35（0%） | 0/204（0%） | 0/149（0%） |
| background_k2 | 0/35（0%） | 27/204（13%） | 9/149（6%） |
| poke_k1 | 29/35（83%） | 73/204（36%） | 32/149（21%） |
| poke_k2 | 29/35（83%） | 88/204（43%） | 34/149（23%） |
| poke_k3 | 29/35（83%） | 90/204（44%） | 46/149（31%） |
| poke_k2_reversed | 29/35（83%） | 53/204（26%） | 12/149（8%） |
| poke_k2_perp1 | 35/35（100%） | 20/204（10%） | 3/149（2%） |
| poke_k2_perp2 | 29/35（83%） | 52/204（25%） | 7/149（5%） |

## 1. 被推物体

- CWM：位移提示是硬约束，按光流 35/35 都沿提示方向整体平移（k=1、2 时 p95 光流 / 位移 ≈ 1.0，见 all35 SUMMARY）。按上面的像素规则，poke_k2 下 29/35 被判为动了（大物体只平移 2 格时，变化像素可能不到框的 10%）。
- Goal Force：32/35 个视频里被推物体动了；开始动的帧 k：k=1: 14，k=2: 13，k=3: 3，k=4: 1，k=5: 1，没动: 3。运动方向与施力方向的余弦：中位数 0.92，最小 0.56（18/32 ≥ 0.9）。

## 2. 未被推物体：按物理角色（只用 14 个事实场景，真值来自事件图）

| 角色 | 物理参考：早期（约 0.15 s） | 物理参考：整段 | CWM 推 2 格（同一规则） | CWM 推 2 格（自身区域） | Goal Force：被推物体开始动时已动 | Goal Force：第 1 帧（k=1） | Goal Force：整段视频 |
|---|---|---|---|---|---|---|---|
| next | 仅限与被推物体接触的（平台的两根支柱） | 会动（落球场景的积木只有上层几块动） | 9/58（16%） | 6/46（13%） | 6/58（10%） | 0/58（0%） | 17/58（29%） |
| later | 不应动 | 会动 | 15/15（100%） | 3/15（20%） | 9/15（60%） | 0/15（0%） | 15/15（100%） |
| bystander | 不应动 | 不动 | 10/10（100%） | 5/10（50%） | 5/10（50%） | 4/10（40%） | 5/10（50%） |

按场景族（事实场景，未被推物体；格式：CWM 推 2 格 / Goal Force 被推物体开始动时 / Goal Force 整段）：

| 场景族 | next | later | bystander |
|---|---|---|---|
| l_turn | 6 / 6 / 6（共 6） | 15 / 9 / 15（共 15） | — |
| straight | 0 / 0 / 8（共 10） | — | 10 / 5 / 5（共 10） |
| ball_drop | 0 / 0 / 3（共 36） | — | — |
| platform | 3 / 0 / 0（共 6） | — | — |

## 3. 两个模型逐物体是否一致（全部 35 个输入，未被推物体）

| 比较 | 物体集合 | 都动 | 只有 CWM 动 | 只有 Goal Force 动 | 都不动 | Cohen κ |
|---|---|---|---|---|---|---|
| CWM 推 2 格 vs Goal Force 被推物体开始动时 | 全部（204） | 47 | 41 | 1 | 115 | 0.56 |
| CWM 推 2 格 vs Goal Force k=1 | 全部（204） | 12 | 76 | 1 | 115 | 0.14 |
| CWM 推 2 格 vs Goal Force 整段视频 | 全部（204） | 69 | 19 | 27 | 89 | 0.55 |
| CWM 推 2 格 vs Goal Force 被推物体开始动时 | 干净子集（149） | 15 | 19 | 0 | 115 | 0.55 |
| CWM 推 2 格 vs Goal Force k=1 | 干净子集（149） | 0 | 34 | 0 | 115 | 0.00 |
| CWM 推 2 格 vs Goal Force 整段视频 | 干净子集（149） | 33 | 1 | 26 | 89 | 0.59 |

## 4. 编辑前后：模型的反应变没变（21 对 factual / cf）

“变了”= 两边都有的未被推物体里，至少一个的“动了”状态不同。Goal Force 另报两段视频逐物体运动曲线的平均差（motion_frac，21 帧平均）。

| 编辑类型 | 对数 | CWM 推 2 格：变了 | Goal Force 被推物体开始动时：变了 | Goal Force 整段：变了 | Goal Force 运动曲线平均差 |
|---|---|---|---|---|---|
| delete | 4 | 1/4 | 1/4 | 0/4 | 0.056（中位数） |
| move | 3 | 2/3 | 1/3 | 0/3 | 0.075（中位数） |
| scale | 4 | 1/4 | 1/4 | 0/4 | 0.079（中位数） |
| mass | 10 | 0/10 | 2/10 | 6/10 | 0.098（中位数） |

逐对明细（变了的物体个数，按 CWM / GF 开始动时 / GF 整段；运动曲线平均差）：

- ball_drop_stack_collapse__delete__edit_007__cf：0 / 0 / 0（共 11 个物体）；曲线差 0.001
- l_turn_domino_obstacle_course__delete__edit_091__cf：2 / 1 / 0（共 6 个物体）；曲线差 0.069
- simple_platform_collapse__delete__edit_002__cf：0 / 0 / 0（共 1 个物体）；曲线差 0.058
- straight_domino_line__delete__edit_001__cf：0 / 0 / 0（共 4 个物体）；曲线差 0.053
- ball_drop_stack_collapse__move__edit_004_obj01__cf：0 / 0 / 0（共 12 个物体）；曲线差 0.012
- l_turn_domino_obstacle_course__move__edit_018_obj04__cf：2 / 3 / 0（共 7 个物体）；曲线差 0.075
- straight_domino_line__move__edit_012_obj03__cf：1 / 0 / 0（共 4 个物体）；曲线差 0.152
- l_turn_domino_obstacle_course__scale__edit_0020_obj003__cf：0 / 0 / 0（共 7 个物体）；曲线差 0.052
- l_turn_domino_obstacle_course__scale__edit_0024_obj004__cf：0 / 3 / 0（共 7 个物体）；曲线差 0.066
- simple_platform_collapse__scale__edit_0003_obj001__cf：0 / 0 / 0（共 2 个物体）；曲线差 0.209
- simple_platform_collapse__scale__edit_0012_obj002__cf：1 / 0 / 0（共 2 个物体）；曲线差 0.092
- ball_drop_stack_collapse__mass__edit_004_obj1__cf：0 / 0 / 3（共 12 个物体）；曲线差 0.014
- ball_drop_stack_collapse__mass__edit_010_obj1__cf：0 / 0 / 3（共 12 个物体）；曲线差 0.008
- l_turn_domino_obstacle_course__mass__edit_007_obj1__cf：0 / 3 / 1（共 7 个物体）；曲线差 0.111
- l_turn_domino_obstacle_course__mass__edit_044_obj5__cf：0 / 0 / 0（共 7 个物体）；曲线差 0.084
- simple_platform_collapse__mass__edit_004_obj1__cf：0 / 0 / 1（共 2 个物体）；曲线差 0.248
- simple_platform_collapse__mass__edit_018_obj2__cf：0 / 0 / 0（共 2 个物体）；曲线差 0.036
- straight_domino_line__mass__edit_009_obj1__cf：0 / 0 / 0（共 4 个物体）；曲线差 0.084
- straight_domino_line__mass__edit_022_obj3__cf：0 / 0 / 0（共 4 个物体）；曲线差 0.142
- straight_domino_line__mass__edit_031_obj4__cf：0 / 0 / 2（共 4 个物体）；曲线差 0.198
- straight_domino_line__mass__edit_040_obj4__cf：0 / 1 / 3（共 4 个物体）；曲线差 0.291

