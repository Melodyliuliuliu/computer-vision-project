# §14 事后诊断（不在预注册之内）

- 写于 2026-12-05 10:23，在读过 `RESULTS_DETECT_NEUTRAL.md`（10:21:31 生成）之后。不改变 §14 的预注册判定。
- 生成：`code/detect_neutral_posthoc.py`；§14 每颗球的颜色词和渲染颜色：`posthoc_neutral_balls.csv`。

## 1. 每个真实物体被叫成什么（离它最近、≤ 20 px 的框的颜色词）

| 变体 | 物体（任务里的颜色） | §13 列举物体 | §14 中性 |
|---|---|---|---|
| blocked | 红球（red） | red ×13 | red ×7, pink ×6 |
| blocked | 原球（cyan） | cyan ×4, red ×2 | blue ×5, cyan ×1 |
| blocked | 原球（orange） | orange ×7 | orange ×5, yellow ×2 |
| blocked | 替代球（cyan） | cyan ×7 | blue ×6, cyan ×1 |
| blocked | 替代球（orange） | orange ×4, red ×2 | orange ×3, brown ×3 |
| blocked | 障碍物 | red ×4, other ×3, (没框出) ×2, orange ×2, gray ×1, cyan ×1 | gray ×13 |
| irrelevant_blocker | 红球（red） | red ×13 | red ×7, pink ×6 |
| irrelevant_blocker | 原球（cyan） | cyan ×6 | blue ×6 |
| irrelevant_blocker | 原球（orange） | orange ×7 | orange ×3, yellow ×3, beige ×1 |
| irrelevant_blocker | 替代球（cyan） | cyan ×7 | blue ×6, cyan ×1 |
| irrelevant_blocker | 替代球（orange） | orange ×6 | yellow ×3, orange ×2, brown ×1 |
| irrelevant_blocker | 障碍物 | other ×9, orange ×3, cyan ×1 | gray ×11, blue ×2 |

## 2. §14 的颜色词是否忠于渲染出的颜色（每颗真实的球，取半径一半以内像素的平均）

| 任务里的颜色 | 4B 的词 | 个数 | 平均 RGB | 色相 ° | 亮度 | 饱和度 |
|---|---|---|---|---|---|---|
| red | pink | 12 | (214, 153, 148) | 4 | 0.71 | 0.46 |
| red | red | 14 | (175, 98, 92) | 4 | 0.52 | 0.34 |
| cyan | blue | 23 | (119, 179, 182) | 183 | 0.59 | 0.35 |
| cyan | cyan | 3 | (157, 202, 204) | 183 | 0.70 | 0.32 |
| orange | beige | 1 | (206, 172, 136) | 31 | 0.67 | 0.41 |
| orange | brown | 4 | (158, 117, 62) | 34 | 0.43 | 0.44 |
| orange | orange | 13 | (208, 174, 135) | 32 | 0.67 | 0.44 |
| orange | yellow | 8 | (195, 159, 116) | 32 | 0.61 | 0.44 |

## 3. 同义词表的档位敏感性（§14 blocked，扫描规划器，T = 30°）

- 只用第 0 档（red / cyan / orange 原词，其余规则不变）：4/13。
- 只用第 0–1 档：4/13。
- 第 0–2 档（预注册的主规则）：13/13。
- 对照：§14 的输出按 §13 原规则（子串匹配，没有灰色系规则）评分是 4/13（RESULTS_DETECT_NEUTRAL.md §4）。
