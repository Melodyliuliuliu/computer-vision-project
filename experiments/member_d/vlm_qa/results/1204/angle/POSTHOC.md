# §12 事后分析（不在预注册之内）

- 写于 2026-12-05 05:33，**在读过预注册分析 `RESULTS_ANGLE.md` 之后**。这里的数字全部是探索性的，不改变 §12 的预注册判定。
- 生成：`code/angle_posthoc.py`；逐题数据：`posthoc_rows.csv`；摘录：`posthoc_excerpts.md`。

## 1. 物体选择：§12 与 §11 同一批首帧配对

| 族 | 变体 | §11 选择 | §11 强制收尾 | §12 选择 | §12 强制收尾 | §12 推理 token |
|---|---|---|---|---|---|---|
| scene_01 | blocked | alternate | 否 | primary | 是 | 4119 |
| scene_02 | blocked | alternate | 是 | primary | 是 | 4119 |
| scene_03 | blocked | alternate | 否 | primary | 是 | 4119 |
| scene_04 | blocked | alternate | 是 | alternate | 是 | 4119 |
| scene_05 | blocked | alternate | 否 | primary | 是 | 4119 |
| scene_06 | blocked | alternate | 是 | alternate | 是 | 4119 |
| scene_07 | blocked | alternate | 是 | primary | 是 | 4119 |
| scene_08 | blocked | alternate | 是 | alternate | 是 | 4119 |
| scene_08_ball | blocked | alternate | 否 | alternate | 是 | 4119 |
| scene_09 | blocked | alternate | 是 | alternate | 是 | 4119 |
| scene_09_ball | blocked | alternate | 是 | primary | 是 | 4119 |
| scene_10 | blocked | alternate | 否 | alternate | 是 | 4119 |
| scene_10_ball | blocked | primary | 否 | alternate | 是 | 4119 |
| scene_01 | irrelevant_blocker | primary | 是 | primary | 是 | 4119 |
| scene_02 | irrelevant_blocker | primary | 是 | primary | 是 | 4119 |
| scene_03 | irrelevant_blocker | primary | 是 | primary | 是 | 4119 |
| scene_04 | irrelevant_blocker | alternate | 是 | alternate | 是 | 4119 |
| scene_05 | irrelevant_blocker | alternate | 是 | primary | 是 | 4119 |
| scene_06 | irrelevant_blocker | alternate | 是 | primary | 是 | 4119 |
| scene_07 | irrelevant_blocker | alternate | 是 | primary | 是 | 4119 |
| scene_08 | irrelevant_blocker | primary | 是 | primary | 是 | 4119 |
| scene_08_ball | irrelevant_blocker | primary | 是 | primary | 是 | 4119 |
| scene_09 | irrelevant_blocker | primary | 否 | primary | 是 | 4119 |
| scene_09_ball | irrelevant_blocker | primary | 是 | primary | 是 | 4119 |
| scene_10 | irrelevant_blocker | primary | 是 | primary | 否 | 3850 |
| scene_10_ball | irrelevant_blocker | primary | 是 | primary | 是 | 4119 |

- blocked：选替代 §11 12/13，§12 7/13；只有 §11 选替代 6 族，只有 §12 选替代 1 族，exact McNemar p = 0.125。强制收尾 §11 7/13，§12 13/13。
- irrelevant_blocker：选替代 §11 4/13，§12 1/13；只有 §11 选替代 3 族，只有 §12 选替代 0 族，exact McNemar p = 0.250。强制收尾 §11 12/13，§12 12/13。
- §11 blocked 中强制收尾的 7 题：选替代 7/7。
- §11 blocked 中自然写完的 6 题：选替代 5/6。

## 2. blocked 13 题的失败拆分（§12 开 thinking）

参照：替代球正对红球中心推（只用 A 的 oracle，不涉及模型输出），T = 30° 是否成功。

| 族 | 模型选的球 | 模型角度误差（相对正对中心） | 碰到红球所需半宽 | 模型结果 | 替代球正对中心推 | 归类 |
|---|---|---|---|---|---|---|
| scene_01 | primary | 5.8 | 8.62 | obstacle_1 | 成功 | 选了被挡的原球 |
| scene_02 | primary | 4.75 | 8.83 | obstacle_1 | 成功 | 选了被挡的原球 |
| scene_03 | primary | 63.53 | 8.4 | none | 成功 | 选了被挡的原球 |
| scene_04 | alternate | 2.32 | 5.38 | target，红球偏 9.6° | 成功 | 成功 |
| scene_05 | primary | 90.82 | 8.48 | none | 成功 | 选了被挡的原球 |
| scene_06 | alternate | 3.74 | 5.4 | target，红球偏 24.9° | 成功 | 成功 |
| scene_07 | primary | 35.34 | 8.66 | none | 成功 | 选了被挡的原球 |
| scene_08 | alternate | 15.42 | 4.94 | other_candidate | 失败 | 选对，没先碰到红球（瞄不准） |
| scene_08_ball | alternate | 14.42 | 4.94 | other_candidate | 失败 | 选对，没先碰到红球（瞄不准） |
| scene_09 | alternate | 5.45 | 4.01 | none | 成功 | 选对，没先碰到红球（瞄不准） |
| scene_09_ball | primary | 0.18 | 9.36 | obstacle_1 | 成功 | 选了被挡的原球 |
| scene_10 | alternate | 2.18 | 6.37 | target，红球偏 54.0° | 失败 | 选对、碰到红球，但红球方向偏 > 30° |
| scene_10_ball | alternate | 13.82 | 6.37 | obstacle_1 | 失败 | 选对，没先碰到红球（瞄不准） |

- 选了被挡的原球：6/13
- 成功：2/13
- 选对，没先碰到红球（瞄不准）：4/13
- 选对、碰到红球，但红球方向偏 > 30°：1/13

## 3. 推理里点名物体的坐标：按像素读，还是按 0–1000 读

只取紧跟在物体名后面的数对（例如 `Cyan (370, 160)`），每题每个物体取**最后一次**提到的坐标（即模型最终用来算的那个）。灰色障碍物取最近的一个。误差 = 与 oracle 中心的距离（像素），x、y 分开算。

| 变体 | 物体-题数 | x 误差中位数：按像素 / 按 0–1000 | y 误差中位数：按像素 / 按 0–1000 | x 更像 0–1000 | y 更像 0–1000 |
|---|---|---|---|---|---|
| blocked | 40 | 67 / 8 | 42 / 105 | 32/40 | 14/40 |
| irrelevant_blocker | 41 | 70 / 5 | 80 / 8 | 36/41 | 28/41 |
| 合计 | 81 | 70 / 6 | 70 / 28 | 68/81 | 42/81 |

- 即使每个坐标都按对它最有利的读法算，误差中位数仍是 x 6 px、y 9 px。作为比较：替代球要碰到红球，横向容许偏差约等于两球半径之和（约 44–46 px），而 blocked 的替代球离红球 396–630 px。

