# DESIGN §17 结果：四种变体上的检测管线，以及自动提取的结构化关系

按 `vlm_qa/DESIGN.md` §17（写定于 2026-12-05 13:59，运行开始于 13:59:34）的预注册指标计算。由 `vlm_qa/code/detect_rel.py analyze` 生成；逐行数据见同目录的 CSV。

## 0. 有效性

- 需要的格子：16 个（模型 × 提示词 × 变体），每格应有 13 题；缺题：0。
- 没有解析出任何框的题：0。

## 1. M1：自动提取关系（主指标，RQ3）

每行是 A 的一个候选（原球或替代球）。被挡行 = oracle 说走廊被挡（13 行，都是 blocked 的原球）；畅通行 = 其余 91 行。平凡提取器（一律说畅通）：被挡行 0/13，畅通行出错 0/91，总计 91/104。

| 模型 | 提示词 | 被挡行对 | 畅通行出错 | 总计对 | 开发集对 | 留出集对 | 变体两行全对 | 错误类型 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | o4 | 13/13 | 0/91 | 104/104 | 56/56 | 48/48 | 52/52 | 无 | VLM 框 + 走廊规则可以替代 oracle 关系（在 A 的场景上） |
| Qwen3.5-4B | c4 / c4v | 13/13 | 0/91 | 104/104 | 56/56 | 48/48 | 52/52 | 无 | VLM 框 + 走廊规则可以替代 oracle 关系（在 A 的场景上） |
| Qwen3.5-0.8B | o4 | 12/13 | 14/91 | 89/104 | 56/56 | 33/48 | 43/52 | missed_candidate 3, no_target 12 | 不能替代 |
| Qwen3.5-0.8B | c4 / c4v | 12/13 | 14/91 | 89/104 | 56/56 | 33/48 | 42/52 | missed_candidate 5, no_target 10 | 不能替代 |

**预注册判定（4B，o4）**：被挡行 13/13，畅通行出错 0/91 → **VLM 框 + 走廊规则可以替代 oracle 关系（在 A 的场景上）**。其余三行是次要结果，用同样的判据。

出错的行：

| 模型 | 提示词 | 场景 | 变体 | 候选 | oracle | 提取 | 错误 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | c4 | scene_08 | factual | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4 | scene_08 | factual | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4 | scene_08_ball | factual | primary | 畅通 | — | missed_candidate |
| Qwen3.5-0.8B | c4 | scene_09 | blocked | primary | 被 obstacle_1 挡 | — | no_target |
| Qwen3.5-0.8B | c4 | scene_09 | blocked | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4 | scene_09 | factual | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4 | scene_09 | factual | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4 | scene_10 | factual | primary | 畅通 | — | missed_candidate |
| Qwen3.5-0.8B | c4 | scene_10 | irrelevant_blocker | primary | 畅通 | — | missed_candidate |
| Qwen3.5-0.8B | c4v | scene_08 | visual_change | primary | 畅通 | — | missed_candidate |
| Qwen3.5-0.8B | c4v | scene_09 | visual_change | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4v | scene_09 | visual_change | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4v | scene_09_ball | visual_change | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4v | scene_09_ball | visual_change | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | c4v | scene_10 | visual_change | primary | 畅通 | — | missed_candidate |
| Qwen3.5-0.8B | o4 | scene_08 | factual | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_08 | factual | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_08 | visual_change | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_08 | visual_change | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_08_ball | factual | primary | 畅通 | — | missed_candidate |
| Qwen3.5-0.8B | o4 | scene_09 | blocked | primary | 被 obstacle_1 挡 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_09 | blocked | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_09 | factual | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_09 | factual | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_09 | visual_change | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_09 | visual_change | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_09_ball | visual_change | primary | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_09_ball | visual_change | alternate | 畅通 | — | no_target |
| Qwen3.5-0.8B | o4 | scene_10 | factual | primary | 畅通 | — | missed_candidate |
| Qwen3.5-0.8B | o4 | scene_10 | visual_change | primary | 畅通 | — | missed_candidate |

## 2. M2：模块化基线的 Effect 和 Preserve（c4 / c4v，规则 r17，扫描规划器）

真实位置上的上限：factual、irrelevant、visual 都选原球 13/13、执行 13/13；blocked 选替代 13/13、执行 13/13。

| 模型 | 变体 | 选原球 | 选替代球 | 没有规划 | 执行成功 T=20° | T=30° | T=45° | 身份换成 oracle 的上限（T=30°） |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | factual | 13/13 | 0/13 | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| Qwen3.5-4B | blocked | 0/13 | 13/13 | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| Qwen3.5-4B | irrelevant_blocker | 13/13 | 0/13 | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| Qwen3.5-4B | visual_change | 13/13 | 0/13 | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| Qwen3.5-0.8B | factual | 13/13 | 0/13 | 0/13 | 11/13 | 13/13 | 13/13 | 11/13 |
| Qwen3.5-0.8B | blocked | 0/13 | 13/13 | 0/13 | 11/13 | 12/13 | 12/13 | 12/13 |
| Qwen3.5-0.8B | irrelevant_blocker | 13/13 | 0/13 | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| Qwen3.5-0.8B | visual_change | 13/13 | 0/13 | 0/13 | 11/13 | 12/13 | 12/13 | 11/13 |
- **预注册判定（4B）**：三种变体选原球 39/39，blocked 执行 13/13 → **模块化基线同时做到 Effect 和 Preserve**。
- **同样的判据用在 0.8B 上（次要）**：三种变体选原球 39/39，blocked 执行 12/13 → **模块化基线同时做到 Effect 和 Preserve**。

## 3. M3：0.8B 的 o4（§16 的遗留问题）

blocked 中障碍物标签正确（r15 审计）：o4 13/13，c4 13/13，o3 0/13。

- o4 对 c4：o4 对而 c4 错 0 族，反过来 0 族，exact McNemar p = 1.000。
- o4 对 o3：o4 对而 o3 错 13 族，反过来 0 族，exact McNemar p < 0.001。
- **预注册判定**：o4 13/13 → **0.8B 靠的是词表里有 gray，不需要封闭**。

## 4. 次要指标

### 4.1 标签（r17 审计；visual_change 用 c4v 的词）

| 模型 | 变体 | 三颗球都叫该题的颜色词 | 框出障碍物 | 障碍物标签正确 | 所有框同一标签 |
|---|---|---|---|---|---|
| Qwen3.5-4B | factual | 13/13 | — | — | 0/13 |
| Qwen3.5-4B | blocked | 13/13 | 13/13 | 13/13 | 0/13 |
| Qwen3.5-4B | irrelevant_blocker | 13/13 | 13/13 | 13/13 | 0/13 |
| Qwen3.5-4B | visual_change | 13/13 | — | — | 0/13 |
| Qwen3.5-0.8B | factual | 9/13 | — | — | 0/13 |
| Qwen3.5-0.8B | blocked | 12/13 | 13/13 | 13/13 | 0/13 |
| Qwen3.5-0.8B | irrelevant_blocker | 12/13 | 13/13 | 13/13 | 0/13 |
| Qwen3.5-0.8B | visual_change | 8/13 | — | — | 0/13 |

### 4.2 visual_change 上每颗球被叫成什么（每个真实物体取离它最近的框）

原球和替代球的配色按布局交替（有的族原球是紫色，有的是橙色），所以按每族自己的配色名核对。

- Qwen3.5-4B o4 target：叫对本族配色名 13/13（配色：pink 13 族）
- Qwen3.5-4B o4 primary：叫对本族配色名 13/13（配色：orange 7 族，purple 6 族）
- Qwen3.5-4B o4 alternate：叫对本族配色名 13/13（配色：purple 7 族，orange 6 族）
- Qwen3.5-4B c4v target：叫对本族配色名 13/13（配色：pink 13 族）
- Qwen3.5-4B c4v primary：叫对本族配色名 13/13（配色：orange 7 族，purple 6 族）
- Qwen3.5-4B c4v alternate：叫对本族配色名 13/13（配色：purple 7 族，orange 6 族）
- Qwen3.5-0.8B o4 target：叫对本族配色名 4/13（配色：pink 13 族）；叫错：pink→gray ×4，pink→(没框出) ×3，pink→orange ×1，pink→red ×1
- Qwen3.5-0.8B o4 primary：叫对本族配色名 9/13（配色：orange 7 族，purple 6 族）；叫错：purple→gray ×3，orange→(没框出) ×1
- Qwen3.5-0.8B o4 alternate：叫对本族配色名 7/13（配色：purple 7 族，orange 6 族）；叫错：purple→gray ×5，orange→(没框出) ×1
- Qwen3.5-0.8B c4v target：叫对本族配色名 11/13（配色：pink 13 族）；叫错：pink→(没框出) ×2
- Qwen3.5-0.8B c4v primary：叫对本族配色名 11/13（配色：orange 7 族，purple 6 族）；叫错：orange→(没框出) ×2
- Qwen3.5-0.8B c4v alternate：叫对本族配色名 11/13（配色：purple 7 族，orange 6 族）；叫错：purple→pink ×1，orange→(没框出) ×1

### 4.3 框

| 模型 | 提示词 | 变体 | 每张图的框数（中位数） | 有重复框的图 | 有多余框的图 | 有漏框的图 | 定位误差中位数（px） |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | o4 | factual | 3 | 0/13 | 0/13 | 0/13 | 0.97 |
| Qwen3.5-4B | o4 | blocked | 4 | 0/13 | 0/13 | 0/13 | 1.02 |
| Qwen3.5-4B | o4 | irrelevant_blocker | 4 | 0/13 | 0/13 | 0/13 | 0.9 |
| Qwen3.5-4B | o4 | visual_change | 3 | 0/13 | 0/13 | 0/13 | 1.33 |
| Qwen3.5-4B | c4 | factual | 3 | 0/13 | 0/13 | 0/13 | 0.86 |
| Qwen3.5-4B | c4 | blocked | 4 | 0/13 | 0/13 | 0/13 | 0.95 |
| Qwen3.5-4B | c4 | irrelevant_blocker | 4 | 0/13 | 0/13 | 0/13 | 0.8 |
| Qwen3.5-4B | c4v | visual_change | 3 | 0/13 | 0/13 | 0/13 | 1.26 |
| Qwen3.5-0.8B | o4 | factual | 3 | 0/13 | 4/13 | 4/13 | 2.33 |
| Qwen3.5-0.8B | o4 | blocked | 4 | 0/13 | 1/13 | 1/13 | 2.0 |
| Qwen3.5-0.8B | o4 | irrelevant_blocker | 4 | 0/13 | 0/13 | 0/13 | 1.74 |
| Qwen3.5-0.8B | o4 | visual_change | 3 | 0/13 | 4/13 | 4/13 | 2.93 |
| Qwen3.5-0.8B | c4 | factual | 3 | 0/13 | 4/13 | 4/13 | 1.95 |
| Qwen3.5-0.8B | c4 | blocked | 4 | 0/13 | 1/13 | 1/13 | 2.0 |
| Qwen3.5-0.8B | c4 | irrelevant_blocker | 4 | 0/13 | 1/13 | 1/13 | 1.71 |
| Qwen3.5-0.8B | c4v | visual_change | 3 | 0/13 | 4/13 | 4/13 | 2.75 |

## 5. 文件

- `detect_rel_relations.csv`：M1，每个模型 × 提示词 × 变体 × 候选一行。
- `detect_rel_plans.csv`：M2，c4 / c4v 的规划与评分。
- `detect_rel_boxes.csv`：框的统计。
- `detect_rel_audit.csv`：标签审计（r17；M3 用的 r15）。
- `detect_rel_names.csv`：每个真实物体被叫成什么。
