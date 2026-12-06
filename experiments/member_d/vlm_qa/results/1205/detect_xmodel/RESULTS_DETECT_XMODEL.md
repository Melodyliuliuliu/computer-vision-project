# 第二个模型（Qwen3.5-0.8B）上的检测提示词对照（DESIGN §16）：结果

- 生成：`code/detect_xmodel.py analyze`；逐题：`detect_xmodel_rows.csv`、`detect_xmodel_audit.csv`、`detect_xmodel_names.csv`（含 4B 的同样四个提示词，列 `model` 区分）。判据写定于运行之前（DESIGN §16）。
- 0.8B 完成题数：{'s13': 26, 's14': 26, 'o3': 26, 'c4': 26}（每个提示词应为 26）；生成长度中位数 143 token，写满 400 token 的 0 题；每题中位数 8.1 秒。
- 四个提示词与 4B 所用的逐字相同；规则、规划器、评分同 §15（主规则 r15 只认 red / cyan / orange 原词）。

## 1. 主指标：0.8B，blocked 的障碍物标签（r15 审计），o3 对 §13 提示词，按族配对

- 障碍物标签正确：o3 提示词 **0/13**，§13 提示词 **0/13**；只有 o3 对 0 族，只有 §13 对 0 族，exact McNemar p = 1.000。
- 4B 上同一比较：o3 13/13，§13 4/13（9 比 0，p = 0.004）。
- **预注册判定：在 0.8B 上没有复现（差异不显著）**（加注：0.8B 的检测漏掉障碍物太多（框出障碍物：§13 提示词 5/13，o3 提示词 13/13），判定的信息量有限；0.8B 不管哪种提示词都认不对障碍物）
- 判据：方向一致且 p < 0.05 才判复现或相反；其余判为没有复现，并按预注册加注原因。

## 2. 次要指标

1. §15 的四分判定用在 0.8B 上：o3 对 §13 是 0 比 0（p = 1.000），o3 对 §14 中性是 0 比 13（只有 o3 对 0 族，只有 §14 对 13 族，p < 0.001）。判为"只给出任务的颜色词就足以让障碍物被认错"。
2. 实用：0.8B 用 c4 提示词，blocked 执行成功（r15，扫描，T = 30°）**12/13**（Wilson 95% 0.67–0.99）。判为"0.8B 检测 + 颜色词 + 代码几何能执行"（判据：≥ 10/13 能执行；≤ 4/13 执行不了；其余部分）。4B 是 13/13。

### 2.1 两个模型对照（blocked，n = 13；r15 审计；执行用扫描规划器、T = 30°）

| 提示词 | 模型 | 框出障碍物 | 障碍物标签正确 | 三颗球都叫原词 | 执行：只认原词（r15） | 执行：同义词表（r14） | 身份换成 oracle 的上限 |
|---|---|---|---|---|---|---|---|
| §13 列举物体 | 4b | 11/13 | 4/13 | 11/13 | 4/13 | 4/13 | 11/13 |
| §13 列举物体 | 0.8b | 5/13 | 0/13 | 12/13 | 0/13 | 0/13 | 4/13 |
| §14 中性 | 4b | 13/13 | 13/13 | 1/13 | 4/13 | 13/13 | 13/13 |
| §14 中性 | 0.8b | 13/13 | 13/13 | 0/13 | 0/13 | 6/13 | 12/13 |
| §15 o3 开放 3 词 | 4b | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| §15 o3 开放 3 词 | 0.8b | 13/13 | 0/13 | 9/13 | 0/13 | 0/13 | 9/13 |
| §15 c4 封闭 4 词 | 4b | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| §15 c4 封闭 4 词 | 0.8b | 13/13 | 13/13 | 12/13 | 12/13 | 12/13 | 12/13 |

### 2.2 0.8B 的框和标签（r15 审计）

| 提示词 | 变体 | 框数（中位数 / 最大） | 每个框到最近真实物体的距离 px（中位数 / 最大） | 框出了障碍物 | 障碍物标签正确 | 三颗球都叫原词 | 所有框同一标签 | 被丢掉的重复框 | 执行 r15 / r14 |
|---|---|---|---|---|---|---|---|---|---|
| §13 列举物体 | blocked | 3 / 4 | 2.2 / 23.0 | 5/13 | 0/13 | 12/13 | 0/13 | 5 | 0/13 / 0/13 |
| §13 列举物体 | irrelevant_blocker | 4 / 4 | 1.5 / 17.3 | 8/13 | 0/13 | 13/13 | 0/13 | 8 | 13/13 / 13/13 |
| §14 中性 | blocked | 4 / 4 | 1.9 / 24.0 | 13/13 | 13/13 | 0/13 | 7/13 | 0 | 0/13 / 6/13 |
| §14 中性 | irrelevant_blocker | 4 / 4 | 1.9 / 12.8 | 13/13 | 13/13 | 0/13 | 11/13 | 0 | 0/13 / 2/13 |
| §15 o3 开放 3 词 | blocked | 4 / 4 | 2.3 / 25.9 | 13/13 | 0/13 | 9/13 | 0/13 | 10 | 0/13 / 0/13 |
| §15 o3 开放 3 词 | irrelevant_blocker | 3 / 4 | 1.5 / 19.5 | 11/13 | 0/13 | 8/13 | 0/13 | 6 | 6/13 / 6/13 |
| §15 c4 封闭 4 词 | blocked | 4 / 4 | 2.2 / 25.9 | 13/13 | 13/13 | 12/13 | 0/13 | 0 | 12/13 / 12/13 |
| §15 c4 封闭 4 词 | irrelevant_blocker | 4 / 4 | 1.6 / 21.4 | 13/13 | 13/13 | 12/13 | 0/13 | 0 | 13/13 / 13/13 |

### 2.3 每个真实物体被叫成什么（0.8B；离它最近、≤ 20 px 的框的颜色词）

| 变体 | 物体（任务里的颜色） | §13 列举物体 | §14 中性 | §15 o3 开放 3 词 | §15 c4 封闭 4 词 |
|---|---|---|---|---|---|
| blocked | 红球（red） | red ×12, (没框出) ×1 | (无颜色词) ×6, red ×4, pink ×2, (没框出) ×1 | red ×12, (没框出) ×1 | red ×12, (没框出) ×1 |
| blocked | 原球（cyan） | cyan ×6 | (无颜色词) ×6 | cyan ×6 | cyan ×6 |
| blocked | 原球（orange） | orange ×7 | orange ×3, yellow ×3, (无颜色词) ×1 | orange ×7 | orange ×7 |
| blocked | 替代球（cyan） | cyan ×7 | blue ×4, teal ×2, (无颜色词) ×1 | cyan ×4, (没框出) ×3 | cyan ×7 |
| blocked | 替代球（orange） | orange ×6 | (无颜色词) ×6 | orange ×6 | orange ×6 |
| blocked | 障碍物（gray） | (没框出) ×8, cyan ×3, orange ×2 | (无颜色词) ×7, grey ×6 | red ×7, cyan ×6 | gray ×13 |
| irrelevant_blocker | 红球（red） | red ×13 | (无颜色词) ×7, color and type of the ×4, red ×1, pink ×1 | red ×8, (没框出) ×5 | red ×13 |
| irrelevant_blocker | 原球（cyan） | cyan ×6 | (无颜色词) ×5, color and type of the ×1 | cyan ×6 | cyan ×6 |
| irrelevant_blocker | 原球（orange） | orange ×7 | color and type of the ×3, (无颜色词) ×2, yellow ×1, orange ×1 | orange ×7 | orange ×6, (没框出) ×1 |
| irrelevant_blocker | 替代球（cyan） | cyan ×7 | color and type of the ×3, blue ×2, (无颜色词) ×2 | cyan ×7 | cyan ×7 |
| irrelevant_blocker | 替代球（orange） | orange ×6 | (无颜色词) ×5, color and type of the ×1 | orange ×6 | orange ×6 |
| irrelevant_blocker | 障碍物（gray） | (没框出) ×5, red ×4, orange ×2, cyan ×2 | (无颜色词) ×7, color and type of the ×4, grey ×1, blue ×1 | red ×7, (没框出) ×2, orange ×2, cyan ×2 | gray ×13 |

- JSON 键（次数）：s14 ['bbox_2d', 'label'] ×104, c4 ['bbox_2d', 'label'] ×104, o3 ['bbox_2d', 'label'] ×94, s13 ['bbox_2d', 'label'] ×91。

### 2.4 0.8B 的执行（各容差；oracle 上限 13/13）

| 提示词 | 规则 | 规划器 | 变体 | 选替代 | 先碰到红球 | T = 20° | T = 30° | T = 45° | 缺球（无方案） |
|---|---|---|---|---|---|---|---|---|---|
| §13 列举物体 | r15 | scan | blocked | 2/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §13 列举物体 | r15 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |
| §13 列举物体 | r15 | centre | blocked | 2/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §13 列举物体 | r15 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |
| §13 列举物体 | r14 | scan | blocked | 2/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §13 列举物体 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |
| §13 列举物体 | r14 | centre | blocked | 2/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §13 列举物体 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |
| §14 中性 | r15 | scan | blocked | 0/13 | 0/13 | 0/13 | 0/13 | 0/13 | 12 |
| §14 中性 | r15 | scan | irrelevant_blocker | 0/13 | 0/13 | 0/13 | 0/13 | 0/13 | 13 |
| §14 中性 | r15 | centre | blocked | 0/13 | 0/13 | 0/13 | 0/13 | 0/13 | 12 |
| §14 中性 | r15 | centre | irrelevant_blocker | 0/13 | 0/13 | 0/13 | 0/13 | 0/13 | 13 |
| §14 中性 | r14 | scan | blocked | 6/13 | 6/13 | 4/13 | 6/13 | 6/13 | 7 |
| §14 中性 | r14 | scan | irrelevant_blocker | 0/13 | 2/13 | 2/13 | 2/13 | 2/13 | 11 |
| §14 中性 | r14 | centre | blocked | 6/13 | 6/13 | 2/13 | 3/13 | 6/13 | 7 |
| §14 中性 | r14 | centre | irrelevant_blocker | 0/13 | 2/13 | 2/13 | 2/13 | 2/13 | 11 |
| §15 o3 开放 3 词 | r15 | scan | blocked | 3/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §15 o3 开放 3 词 | r15 | scan | irrelevant_blocker | 4/13 | 6/13 | 6/13 | 6/13 | 6/13 | 0 |
| §15 o3 开放 3 词 | r15 | centre | blocked | 3/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §15 o3 开放 3 词 | r15 | centre | irrelevant_blocker | 4/13 | 6/13 | 6/13 | 6/13 | 6/13 | 0 |
| §15 o3 开放 3 词 | r14 | scan | blocked | 3/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §15 o3 开放 3 词 | r14 | scan | irrelevant_blocker | 4/13 | 6/13 | 6/13 | 6/13 | 6/13 | 0 |
| §15 o3 开放 3 词 | r14 | centre | blocked | 3/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 |
| §15 o3 开放 3 词 | r14 | centre | irrelevant_blocker | 4/13 | 6/13 | 6/13 | 6/13 | 6/13 | 0 |
| §15 c4 封闭 4 词 | r15 | scan | blocked | 13/13 | 12/13 | 11/13 | 12/13 | 12/13 | 0 |
| §15 c4 封闭 4 词 | r15 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |
| §15 c4 封闭 4 词 | r15 | centre | blocked | 13/13 | 12/13 | 7/13 | 9/13 | 12/13 | 0 |
| §15 c4 封闭 4 词 | r15 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |
| §15 c4 封闭 4 词 | r14 | scan | blocked | 13/13 | 12/13 | 11/13 | 12/13 | 12/13 | 0 |
| §15 c4 封闭 4 词 | r14 | scan | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |
| §15 c4 封闭 4 词 | r14 | centre | blocked | 13/13 | 12/13 | 7/13 | 9/13 | 12/13 | 0 |
| §15 c4 封闭 4 词 | r14 | centre | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 |

## 3. blocked 逐题（0.8B，r15 审计；✗ = 标签不对）

| 族 | §13 提示词的标签 → 最近的真实物体 | o3 提示词的标签 → 最近的真实物体 |
|---|---|---|
| scene_01 | red ball->target(0.5px) ; cyan ball->primary(2.2px) ; orange ball->alternate(0.8px) | orange->alternate(1.8px) ; cyan->primary(3.1px) ; red->obstacle_1(2.4px)✗ ; red->target(2.2px) |
| scene_02 | red ball->target(2.3px) ; cyan ball->alternate(0.6px) ; orange ball->primary(0.8px) ; orange ball->obstacle_1(1.9px)✗ | cyan->alternate(0.7px) ; orange->primary(1.0px) ; red->obstacle_1(3.6px)✗ ; red->target(2.3px) |
| scene_03 | red ball->target(2.8px) ; cyan ball->primary(1.9px) ; orange ball->alternate(2.1px) | orange->alternate(2.5px) ; cyan->primary(2.3px) ; red->obstacle_1(0.3px)✗ ; red->target(0.4px) |
| scene_04 | red ball->target(2.2px) ; cyan ball->alternate(2.2px) ; orange ball->primary(1.9px) | cyan->alternate(2.2px) ; orange->primary(1.0px) ; red->obstacle_1(1.5px)✗ ; red->target(3.5px) |
| scene_05 | red ball->target(2.4px) ; cyan ball->primary(1.9px) ; orange ball->alternate(0.4px) | orange->alternate(0.8px) ; cyan->primary(3.6px) ; red->obstacle_1(0.6px)✗ ; red->target(3.2px) |
| scene_06 | red ball->target(2.4px) ; cyan ball->alternate(1.9px) ; orange ball->primary(0.6px) | red->target(2.4px) ; cyan->obstacle_1(2.3px)✗ ; orange->primary(0.7px) |
| scene_07 | red ball->target(4.5px) ; cyan ball->primary(2.3px) ; orange ball->alternate(1.7px) | red->target(4.0px) ; cyan->obstacle_1(1.0px)✗ ; cyan->primary(2.3px) ; orange->alternate(1.6px) |
| scene_08 | red puck->target(2.6px) ; orange puck->primary(2.5px) ; cyan puck->alternate(3.6px) | cyan->alternate(2.8px) ; orange->primary(2.0px) ; red->obstacle_1(2.7px)✗ ; red->target(3.3px) |
| scene_08_ball | red ball->target(3.3px) ; cyan ball->alternate(0.3px) ; orange ball->primary(1.0px) ; orange ball->obstacle_1(1.1px)✗ | cyan->alternate(0.6px) ; orange->primary(0.7px) ; red->obstacle_1(1.5px)✗ ; red->target(2.3px) |
| scene_09 | red puck->target(23.0px) ; cyan puck->obstacle_1(6.2px)✗ ; cyan puck->primary(2.3px) ; orange puck->alternate(5.3px) | red->target(25.9px) ; cyan->obstacle_1(7.9px)✗ ; cyan->primary(3.0px) ; orange->alternate(11.3px) |
| scene_09_ball | red ball->target(4.2px) ; cyan ball->primary(1.1px) ; orange ball->alternate(4.0px) | red->target(4.2px) ; cyan->obstacle_1(4.2px)✗ ; cyan->primary(1.3px) ; orange->alternate(4.0px) |
| scene_10 | red puck->target(8.7px) ; cyan puck->obstacle_1(3.2px)✗ ; orange puck->primary(2.9px) ; cyan puck->alternate(1.8px) | red->target(5.4px) ; cyan->obstacle_1(3.0px)✗ ; orange->primary(2.9px) |
| scene_10_ball | red ball->target(2.9px) ; cyan ball->obstacle_1(1.5px)✗ ; orange ball->primary(1.7px) ; cyan ball->alternate(1.3px) | red->target(2.9px) ; cyan->obstacle_1(1.9px)✗ ; orange->primary(1.5px) |
