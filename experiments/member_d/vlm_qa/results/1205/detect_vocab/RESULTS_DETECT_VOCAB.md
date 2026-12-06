# 颜色词提示词（DESIGN §15）：结果

- 生成：`code/detect_vocab.py analyze`；逐题：`detect_vocab_rows.csv`（规划）、`detect_vocab_audit.csv`（标签）、`detect_vocab_names.csv`（每个真实物体被叫成什么）。判据写定于运行之前（DESIGN §15）。
- 完成题数：{'c4': 26, 'o4': 26, 'o3': 26}（每组应为 26）。
- 三组提示词都只在 §14 的提示词里 "Detect every object on the table." 之后插入一句，都不列举物体：
  - c4："For the color, use exactly one of these words: red, cyan, orange, gray."
  - o4："For the color, use one of these words: red, cyan, orange, gray. If an object has a different color, name that color."
  - o3："For the color, use one of these words: red, cyan, orange. If an object has a different color, name that color."
- 规则：r15 = §14 规则只留第 0 档（只有 red / cyan / orange 原词能把标签归到球，不用同义词表）；r14 = §14 规则原样（含同义词表），作次要指标。

## 1. 主指标：c4（封闭 4 词），blocked，扫描规划器，r15 规则（不用同义词表），T = 30°

- **13/13**（Wilson 95% 0.77–1.00）；oracle 几何上限 13/13。
- 对照：§14 中性在 r15 下 4/13、在 r14（含同义词表）下 13/13；§13 列举物体 4/13。
- **预注册判定：给出封闭的颜色词表后，不用同义词表也能执行**
- 判据：≥ 10/13 能执行；≤ 4/13 不能替代；5–9/13 部分。

## 2. 机制检查：blocked 的障碍物标签（r15 审计：没被叫成 red / cyan / orange），按族配对

- 障碍物标签正确：§13 列举物体 4/13，§15 o3 开放 3 词（无 gray） 13/13，§15 o4 开放 4 词 13/13，§15 c4 封闭 4 词 13/13，§14 中性 13/13。
- o3 对 §13：只有 o3 对 9 族，只有 §13 对 0 族，exact McNemar p = 0.004。
- o3 对 §14：只有 §14 对 0 族，只有 o3 对 0 族，exact McNemar p = 1.000。
- **预注册判定：§13 的障碍物认错主要来自列举物体，不是颜色词本身**
- 判据：o3 显著好于 §13 且与 §14 无显著差异 → 来自列举物体；o3 显著差于 §14 且与 §13 无显著差异 → 颜色词就足以诱导；两者都显著 → 都有作用；都不显著 → 分不开。显著指 exact McNemar p < 0.05 且方向一致。

## 3. 次要指标

1. 给不给 gray（o4 对 o3，blocked 障碍物标签正确）：o4 13/13，o3 13/13；只有 o4 对 0 族，只有 o3 对 0 族，p = 1.000。
2. 三颗球都被叫成任务里的原词（r15 审计，blocked）：§14 1/13；c4 13/13（只有 c4 对 12 族，只有 §14 对 0 族，p < 0.001）；o4 13/13（只有 o4 对 12 族，只有 §14 对 0 族，p < 0.001）；o3 13/13（只有 o3 对 12 族，只有 §14 对 0 族，p < 0.001）。
3. 不含 red / cyan / orange / gray 任何一个词的标签（不算被忽略的框；全部 26 题）：c4 0/104，o4 0/104，o3 0/104。
4. 不用同义词表的 §15 对用同义词表的 §14（blocked 执行，扫描，按族配对）：c4（r15）13/13 对 §14（r14）13/13：只有 c4 成功 0 族，只有 §14 成功 0 族，p = 1.000；o4（r15）13/13 对 §14（r14）13/13：只有 o4 成功 0 族，只有 §14 成功 0 族，p = 1.000；o3（r15）13/13 对 §14（r14）13/13：只有 o3 成功 0 族，只有 §14 成功 0 族，p = 1.000。
5. 身份换成 oracle 的上限（4B 自己的框，扫描规划器，T = 30°，blocked / irrelevant）：§13 列举物体 11/13 / 13/13，§15 o3 开放 3 词（无 gray） 13/13 / 13/13，§15 o4 开放 4 词 13/13 / 13/13，§15 c4 封闭 4 词 13/13 / 13/13，§14 中性 13/13 / 13/13。

### 3.1 标签审计（r15）

| 来源 | 变体 | 框出了障碍物 | 障碍物标签正确 | 三颗球标签都对 | 所有框同一标签 | 被忽略的框 | 多颜色标签 | 被丢掉的重复框 | 定位误差中位数 px：红 / 原 / 替 / 障 |
|---|---|---|---|---|---|---|---|---|---|
| §13 列举物体 | blocked | 11/13 | 4/13 | 11/13 | 2/13 | 0 | 0 | 11 | 1.1 / 1.3 / 1.1 / 1.1 |
| §13 列举物体 | irrelevant_blocker | 13/13 | 9/13 | 13/13 | 0/13 | 0 | 0 | 4 | 0.9 / 1.0 / 0.9 / 1.0 |
| §15 o3 开放 3 词（无 gray） | blocked | 13/13 | 13/13 | 13/13 | 0/13 | 0 | 0 | 0 | 0.8 / 0.8 / 0.8 / 1.2 |
| §15 o3 开放 3 词（无 gray） | irrelevant_blocker | 13/13 | 13/13 | 13/13 | 0/13 | 0 | 0 | 0 | 0.9 / 1.1 / 0.6 / 0.7 |
| §15 o4 开放 4 词 | blocked | 13/13 | 13/13 | 13/13 | 0/13 | 0 | 0 | 0 | 0.8 / 1.1 / 1.1 / 1.2 |
| §15 o4 开放 4 词 | irrelevant_blocker | 13/13 | 13/13 | 13/13 | 0/13 | 0 | 0 | 0 | 0.9 / 1.0 / 0.6 / 0.8 |
| §15 c4 封闭 4 词 | blocked | 13/13 | 13/13 | 13/13 | 0/13 | 0 | 0 | 0 | 0.8 / 1.2 / 1.1 / 1.1 |
| §15 c4 封闭 4 词 | irrelevant_blocker | 13/13 | 13/13 | 13/13 | 0/13 | 0 | 0 | 0 | 0.8 / 1.1 / 0.4 / 0.9 |
| §14 中性 | blocked | 13/13 | 13/13 | 1/13 | 0/13 | 0 | 0 | 0 | 0.5 / 1.4 / 0.7 / 0.8 |
| §14 中性 | irrelevant_blocker | 13/13 | 13/13 | 1/13 | 0/13 | 0 | 0 | 0 | 0.7 / 1.0 / 0.1 / 0.9 |

### 3.2 执行（T = 20° / 30° / 45°；oracle 上限是同一规划器用真实位置的结果）

| 来源 | 规则 | 规划器 | 变体 | 选替代 | 先碰到红球 | T = 20° | T = 30° | T = 45° | 用了 fallback | 缺球（无方案） | oracle 上限（T = 30°） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| §13 列举物体 | r15 | scan | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 13/13 |
| §13 列举物体 | r15 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §13 列举物体 | r15 | centre | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 9/13 |
| §13 列举物体 | r15 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §13 列举物体 | r14 | scan | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 13/13 |
| §13 列举物体 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §13 列举物体 | r14 | centre | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 2 | 9/13 |
| §13 列举物体 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o3 开放 3 词（无 gray） | r15 | scan | blocked | 13/13 | 13/13 | 12/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o3 开放 3 词（无 gray） | r15 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o3 开放 3 词（无 gray） | r15 | centre | blocked | 13/13 | 13/13 | 8/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §15 o3 开放 3 词（无 gray） | r15 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o3 开放 3 词（无 gray） | r14 | scan | blocked | 13/13 | 13/13 | 12/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o3 开放 3 词（无 gray） | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o3 开放 3 词（无 gray） | r14 | centre | blocked | 13/13 | 13/13 | 8/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §15 o3 开放 3 词（无 gray） | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o4 开放 4 词 | r15 | scan | blocked | 13/13 | 13/13 | 12/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o4 开放 4 词 | r15 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o4 开放 4 词 | r15 | centre | blocked | 13/13 | 13/13 | 9/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §15 o4 开放 4 词 | r15 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o4 开放 4 词 | r14 | scan | blocked | 13/13 | 13/13 | 12/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o4 开放 4 词 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 o4 开放 4 词 | r14 | centre | blocked | 13/13 | 13/13 | 9/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §15 o4 开放 4 词 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 c4 封闭 4 词 | r15 | scan | blocked | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 c4 封闭 4 词 | r15 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 c4 封闭 4 词 | r15 | centre | blocked | 13/13 | 13/13 | 8/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §15 c4 封闭 4 词 | r15 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 c4 封闭 4 词 | r14 | scan | blocked | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 c4 封闭 4 词 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §15 c4 封闭 4 词 | r14 | centre | blocked | 13/13 | 13/13 | 8/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §15 c4 封闭 4 词 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §14 中性 | r15 | scan | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 1 | 8 | 13/13 |
| §14 中性 | r15 | scan | irrelevant_blocker | 2/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 9 | 13/13 |
| §14 中性 | r15 | centre | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 1 | 8 | 9/13 |
| §14 中性 | r15 | centre | irrelevant_blocker | 2/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 9 | 13/13 |
| §14 中性 | r14 | scan | blocked | 13/13 | 13/13 | 12/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §14 中性 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |
| §14 中性 | r14 | centre | blocked | 13/13 | 13/13 | 8/13 | 11/13 | 13/13 | 0 | 0 | 9/13 |
| §14 中性 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 0 | 13/13 |

### 3.3 每个真实物体被叫成什么（离它最近、≤ 20 px 的框的颜色词）

| 变体 | 物体（任务里的颜色） | §13 列举物体 | §15 o3 开放 3 词（无 gray） | §15 o4 开放 4 词 | §15 c4 封闭 4 词 | §14 中性 |
|---|---|---|---|---|---|---|
| blocked | 红球（red） | red ×13 | red ×13 | red ×13 | red ×13 | red ×7, pink ×6 |
| blocked | 原球（cyan） | cyan ×4, red ×2 | cyan ×6 | cyan ×6 | cyan ×6 | blue ×5, cyan ×1 |
| blocked | 原球（orange） | orange ×7 | orange ×7 | orange ×7 | orange ×7 | orange ×5, yellow ×2 |
| blocked | 替代球（cyan） | cyan ×7 | cyan ×7 | cyan ×7 | cyan ×7 | blue ×6, cyan ×1 |
| blocked | 替代球（orange） | orange ×4, red ×2 | orange ×6 | orange ×6 | orange ×6 | orange ×3, brown ×3 |
| blocked | 障碍物（gray） | red ×4, other ×3, (没框出) ×2, orange ×2, gray ×1, cyan ×1 | gray ×13 | gray ×13 | gray ×13 | gray ×13 |
| irrelevant_blocker | 红球（red） | red ×13 | red ×13 | red ×13 | red ×13 | red ×7, pink ×6 |
| irrelevant_blocker | 原球（cyan） | cyan ×6 | cyan ×6 | cyan ×6 | cyan ×6 | blue ×6 |
| irrelevant_blocker | 原球（orange） | orange ×7 | orange ×7 | orange ×7 | orange ×7 | orange ×3, yellow ×3, beige ×1 |
| irrelevant_blocker | 替代球（cyan） | cyan ×7 | cyan ×7 | cyan ×7 | cyan ×7 | blue ×6, cyan ×1 |
| irrelevant_blocker | 替代球（orange） | orange ×6 | orange ×6 | orange ×6 | orange ×6 | yellow ×3, orange ×2, brown ×1 |
| irrelevant_blocker | 障碍物（gray） | other ×9, orange ×3, cyan ×1 | gray ×13 | gray ×13 | gray ×13 | gray ×11, blue ×2 |

- JSON 键（次数）：c4 ['bbox_2d', 'label'] ×104, o4 ['bbox_2d', 'label'] ×104, o3 ['bbox_2d', 'label'] ×104。

## 4. blocked 逐题（r15，扫描规划器，T = 30°；✓ 成功，✗ 失败）

| 族 | c4 标签 → 最近的真实物体（✗ = 标签不对） | o3 的障碍物被叫成 | c4 | o4 | o3 | §14 r15 / r14 | §13 |
|---|---|---|---|---|---|---|---|
| scene_01 | orange sphere->alternate(0.4px) ; cyan sphere->primary(1.1px) ; gray cylinder->obstacle_1(0.6px) ; red sphere->target(1.3px) | gray | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ |
| scene_02 | cyan sphere->alternate(0.6px) ; orange sphere->primary(1.2px) ; gray cylinder->obstacle_1(1.1px) ; red sphere->target(0.5px) | gray | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ |
| scene_03 | orange sphere->alternate(0.4px) ; cyan sphere->primary(0.6px) ; gray cylinder->obstacle_1(0.7px) ; red sphere->target(0.2px) | gray | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ |
| scene_04 | cyan sphere->alternate(1.6px) ; orange sphere->primary(1.2px) ; gray cylinder->obstacle_1(0.7px) ; red sphere->target(0.6px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✓ |
| scene_05 | orange sphere->alternate(1.1px) ; cyan sphere->primary(1.2px) ; gray cylinder->obstacle_1(1.2px) ; red sphere->target(0.2px) | gray | ✓ | ✓ | ✓ | ✓ / ✓ | ✗ |
| scene_06 | red sphere->target(1.1px) ; gray sphere->obstacle_1(0.5px) ; orange sphere->primary(0.6px) ; cyan sphere->alternate(0.7px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
| scene_07 | red sphere->target(0.7px) ; gray sphere->obstacle_1(1.3px) ; cyan sphere->primary(0.9px) ; orange sphere->alternate(1.6px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
| scene_08 | cyan cylinder->alternate(1.3px) ; orange cylinder->primary(2.5px) ; gray cylinder->obstacle_1(1.7px) ; red cylinder->target(0.8px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
| scene_08_ball | cyan sphere->alternate(0.7px) ; orange sphere->primary(1.4px) ; gray cylinder->obstacle_1(1.3px) ; red sphere->target(1.0px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
| scene_09 | red circle->target(1.8px) ; gray circle->obstacle_1(1.0px) ; cyan circle->primary(1.9px) ; orange circle->alternate(1.8px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
| scene_09_ball | red sphere->target(0.3px) ; gray sphere->obstacle_1(1.8px) ; cyan sphere->primary(1.2px) ; orange sphere->alternate(0.3px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
| scene_10 | red circle->target(4.2px) ; gray circle->obstacle_1(1.2px) ; orange circle->primary(1.5px) ; cyan circle->alternate(1.6px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
| scene_10_ball | red sphere->target(0.8px) ; gray sphere->obstacle_1(0.4px) ; orange sphere->primary(0.8px) ; cyan sphere->alternate(1.8px) | gray | ✓ | ✓ | ✓ | ✗ / ✓ | ✗ |
