# Goal Force：描述同一物理情形的输入之间差多少（事后检查，2026-12-06）

- 背景：FINDINGS 第 7 条用“同一张首帧换一种控制信号，曲线最大差达 0.79”说明没有噪声底线。但那里报的是最大差，编辑对报的是平均差，两者不能直接比较。这里用与编辑对完全相同的统计量重算。
- “同一物理情形”：首帧 md5 相同、力相同的事实场景生成，只差控制 CSV 里是否、在哪个物体上写了（不变的）事实质量。物理上它们的结果必须相同。
- 统计量同 `code/cross_model.py`：曲线差 = 所有共同物体上 21 帧 |motion_frac 差| 的平均；“整段结果变了” = 共同的、在裁剪范围内的未被推物体里，至少一个的 gf_will_move 不同。
- 事后分析，不是预注册。

## 1. 曲线差和整段结果

| 配对 | 对数 | 曲线差：中位数 | 曲线差：范围 | 整段结果变了 |
|---|---|---|---|---|
| 同一物理情形（只差质量编码） | 19 | 0.099 | 0.001–0.218 | 6/19 |
| 编辑：delete | 4 | 0.056 | 0.001–0.069 | 0/4 |
| 编辑：move | 3 | 0.075 | 0.011–0.152 | 0/3 |
| 编辑：scale | 4 | 0.079 | 0.052–0.209 | 0/4 |
| 编辑：mass | 10 | 0.098 | 0.008–0.291 | 6/10 |

按场景族（同一物理情形）：

| 场景族 | 对数 | 曲线差：中位数 | 曲线差：范围 | 整段结果变了 |
|---|---|---|---|---|
| l_turn | 3 | 0.048 | 0.020–0.057 | 0/3 |
| straight | 10 | 0.132 | 0.017–0.218 | 4/10 |
| ball_drop | 3 | 0.014 | 0.001–0.014 | 2/3 |
| platform | 3 | 0.202 | 0.002–0.203 | 0/3 |

## 2. 质量编辑的首帧（事实 vs 反事实 PNG）

| 编辑 | md5 相同 | 平均 |差|（0–255） | p99 | 差 > 30 的像素占比 |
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

逐对明细：`pairs.csv`。
