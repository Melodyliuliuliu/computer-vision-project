# 中性检测提示词（DESIGN §14）：结果

- 生成：`code/detect_neutral.py analyze`；逐题：`detect_neutral_rows.csv`（规划）、`detect_neutral_audit.csv`（标签）。判据写定于运行之前（DESIGN §14）。
- 与 §13 唯一的差别：提示词删掉了 ": the red {noun}, the cyan {noun}, the orange {noun}, and any other objects"。
- 标签规则（§14 规则：同义词、灰色系算障碍物、忽略桌面和阴影）写定于运行之前，同样套用到 §13 的输出上做配对比较。

## 1. 标签

- §14 输出里出现的 JSON 键：{'bbox_2d': 104, 'label': 104}。
- §14 的标签（次数）：blue ball ×18, gray cylinder ×13, red ball ×11, gray ball ×10, orange ball ×9, pink ball ×8, yellow ball ×6, blue cylinder ×6, brown ball ×3, cyan sphere ×2, orange sphere ×2, red sphere ×2, pink sphere ×2, orange cylinder ×2, pink cylinder ×2, yellow cylinder ×2, blue sphere ×1, brown sphere ×1, cyan ball ×1, gray sphere ×1, red cylinder ×1, beige cylinder ×1。
- §14 标签里的词（次数）：ball ×66, cylinder ×27, blue ×25, gray ×24, red ×14, orange ×13, pink ×12, sphere ×11, yellow ×8, brown ×4, cyan ×3, beige ×1。

| 来源 | 变体 | 框出了障碍物 | 障碍物标签正确 | 三颗球标签都对 | 所有框同一标签 | 被忽略的框 | 多颜色标签 | 被丢掉的重复框 | 定位误差中位数 px：红 / 原 / 替 / 障 |
|---|---|---|---|---|---|---|---|---|---|
| §14 中性 | blocked | 13/13 | 13/13 | 13/13 | 0/13 | 0 | 0 | 0 | 0.8 / 1.1 / 1.0 / 0.8 |
| §14 中性 | irrelevant_blocker | 13/13 | 11/13 | 13/13 | 0/13 | 0 | 0 | 2 | 0.7 / 1.1 / 0.4 / 0.9 |
| §13 列举 | blocked | 11/13 | 4/13 | 11/13 | 2/13 | 0 | 0 | 11 | 1.1 / 1.3 / 1.1 / 1.1 |
| §13 列举 | irrelevant_blocker | 13/13 | 9/13 | 13/13 | 0/13 | 0 | 0 | 4 | 0.9 / 1.0 / 0.9 / 1.0 |

## 2. 主指标：blocked，扫描规划器，§14 规则，T = 30°

- **13/13**（Wilson 95% 0.77–1.00）；oracle 几何上限 13/13；§13 在同一规则下 4/13。
- **预注册判定：中性提示词下，4B 检测 + 代码几何能执行**
- 判据：≥ 10/13 能执行；≤ 4/13 仍然执行不了；5–9/13 部分。

## 3. 机制检查：blocked 的障碍物标签，§14 对 §13 按族配对

- 障碍物标签正确：§14 13/13，§13 4/13；只有 §14 对 9 族，只有 §13 对 0 族，exact McNemar p = 0.004。
- **预注册判定：障碍物标签错误至少部分由列举物体的提示词诱导**（判据：p < 0.05 且方向一致才下结论）。

## 4. 次要指标

- 执行成功按族配对（blocked，扫描，T = 30°，同一 §14 规则）：只有 §14 成功 9 族，只有 §13 成功 0 族，exact McNemar p = 0.004。
- 身份换成 oracle 的上限（4B 自己的框，扫描规划器，T = 30°）：§14 blocked 13/13，irrelevant 13/13；§13 blocked 11/13，irrelevant 13/13。

| 来源 | 规则 | 规划器 | 变体 | 选替代 | 先碰到红球 | T = 20° | T = 30° | T = 45° | 用了 fallback | 缺球（无方案） | oracle 上限（T = 30°） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| §14 中性 | r14 | scan | blocked | 13/13 | 13/13 | 12/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §14 中性 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §14 中性 | r14 | centre | blocked | 13/13 | 13/13 | 8/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §14 中性 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §14 中性 | r13 | scan | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 1 | 8 | 13/13 |
| §14 中性 | r13 | scan | irrelevant_blocker | 2/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 9 | 13/13 |
| §14 中性 | r13 | centre | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 1 | 8 | 9/13 |
| §14 中性 | r13 | centre | irrelevant_blocker | 2/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 9 | 13/13 |
| §13 列举 | r14 | scan | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 13/13 |
| §13 列举 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §13 列举 | r14 | centre | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 9/13 |
| §13 列举 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §13 列举 | r13 | scan | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 13/13 |
| §13 列举 | r13 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §13 列举 | r13 | centre | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 9/13 |
| §13 列举 | r13 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |

## 5. blocked 逐题（§14，§14 规则，扫描规划器）

| 族 | 框数 | 标签 → 最近的真实物体（距离；✗ = 标签不对） | 规划：球, 角度 | oracle 规划 | 结果 | §13 结果 |
|---|---|---|---|---|---|---|
| scene_01 | 4 | orange ball->alternate(0.7px) ; blue ball->primary(1.1px) ; gray cylinder->obstacle_1(0.9px) ; red ball->target(1.4px) | alternate, 16.1（scan） | alternate, 16.15 | target，红球偏 5.14°，成功 | 成功 |
| scene_02 | 4 | cyan sphere->alternate(0.7px) ; orange sphere->primary(0.7px) ; gray cylinder->obstacle_1(0.7px) ; red sphere->target(0.2px) | alternate, 343.12（scan） | alternate, 343.05 | target，红球偏 6.44°，成功 | 成功 |
| scene_03 | 4 | orange ball->alternate(0.3px) ; blue ball->primary(0.2px) ; gray cylinder->obstacle_1(1.2px) ; red ball->target(0.2px) | alternate, 18.0（scan） | alternate, 17.98 | target，红球偏 2.91°，成功 | 成功 |
| scene_04 | 4 | blue ball->alternate(1.1px) ; yellow ball->primary(1.4px) ; gray cylinder->obstacle_1(0.8px) ; red ball->target(1.4px) | alternate, 14.73（scan） | alternate, 14.62 | target，红球偏 3.52°，成功 | 成功 |
| scene_05 | 4 | orange ball->alternate(1.0px) ; blue ball->primary(1.7px) ; gray cylinder->obstacle_1(0.7px) ; red ball->target(0.5px) | alternate, 340.03（scan） | alternate, 340.18 | target，红球偏 1.73°，成功 | 失败 |
| scene_06 | 4 | pink ball->target(1.1px) ; gray cylinder->obstacle_1(0.2px) ; orange ball->primary(0.3px) ; blue ball->alternate(1.2px) | alternate, 163.6（scan） | alternate, 163.45 | target，红球偏 4.14°，成功 | 失败 |
| scene_07 | 4 | pink sphere->target(0.3px) ; gray cylinder->obstacle_1(0.4px) ; blue sphere->primary(0.2px) ; brown sphere->alternate(1.2px) | alternate, 164.98（scan） | alternate, 164.98 | target，红球偏 7.51°，成功 | 失败 |
| scene_08 | 4 | blue cylinder->alternate(1.0px) ; orange cylinder->primary(2.5px) ; gray cylinder->obstacle_1(1.9px) ; red ball->target(0.2px) | alternate, 328.45（scan） | alternate, 328.58 | target，红球偏 20.2°，成功 | 失败 |
| scene_08_ball | 4 | blue ball->alternate(0.7px) ; yellow ball->primary(1.4px) ; gray cylinder->obstacle_1(1.0px) ; red ball->target(1.2px) | alternate, 328.35（scan） | alternate, 328.58 | target，红球偏 19.11°，成功 | 失败 |
| scene_09 | 4 | pink ball->target(2.0px) ; gray ball->obstacle_1(0.5px) ; cyan ball->primary(2.0px) ; brown ball->alternate(2.2px) | alternate, 158.93（scan） | alternate, 159.25 | target，红球偏 12.09°，成功 | 失败 |
| scene_09_ball | 4 | pink ball->target(0.3px) ; gray ball->obstacle_1(1.5px) ; blue ball->primary(0.6px) ; brown ball->alternate(0.6px) | alternate, 159.0（scan） | alternate, 159.25 | target，红球偏 13.1°，成功 | 失败 |
| scene_10 | 4 | orange cylinder->primary(1.9px) ; gray cylinder->obstacle_1(1.2px) ; pink cylinder->target(4.5px) ; blue cylinder->alternate(1.9px) | alternate, 128.62（scan） | alternate, 128.62 | target，红球偏 15.98°，成功 | 失败 |
| scene_10_ball | 4 | orange ball->primary(0.8px) ; gray ball->obstacle_1(0.4px) ; pink ball->target(0.8px) ; blue ball->alternate(1.8px) | alternate, 128.7（scan） | alternate, 128.62 | target，红球偏 15.32°，成功 | 失败 |
