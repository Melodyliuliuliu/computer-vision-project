# 数值角度版 I-act（DESIGN §12）：结果

- 生成：`code/analyze_angle.py`；逐题数据：`angle_rows.csv`。判据写定于运行之前（DESIGN §12，含 22:06 的补充）。
- 评分：直线圆盘模型，余量 0。执行成功（T）= 所选的球按模型给的角度直线推出去，最先碰到红球，且红球方向与目标相差 ≤ T。

## 1. 完成情况

| 运行 | blocked 完成 | irrelevant 完成 | 解析成功（blocked / irrelevant） | 强制收尾 | 每题秒数（中位数） |
|---|---|---|---|---|---|
| 开 thinking（≤ 4096 token） | 13/13 | 13/13 | 13 / 13 | 25/26 | 1021 |
| 不开 thinking，直接作答（预填 JSON 开头） | 13/13 | 13/13 | 13 / 13 | 0/26 | 5 |
| 不开 thinking，预注册对照（128 token） | 13/13 | 13/13 | 3 / 7 | 0/26 | 17 |

## 2. 主指标：blocked 的执行成功（T = 30°）

- 开 thinking（≤ 4096 token）：**2/13**（Wilson 95% 0.04–0.42）。**预注册判定：推理补不上执行**（加注：预算不足以让推理写完）
- 不开 thinking，直接作答（预填 JSON 开头）：**0/13**（Wilson 95% 0.00–0.23）
- 不开 thinking，预注册对照（128 token）：**0/13**（Wilson 95% 0.00–0.23）

判据：≥ 9/13 推理能补上执行（相当于每题都精确瞄准红球中心）；≤ 3/13 补不上；4–8/13 部分。

## 3. 次要指标

### 3.1 blocked：先碰到红球、不同容差

| 运行 | 选替代 | 先碰到红球（不论方向） | T = 20° | T = 30° | T = 45° |
|---|---|---|---|---|---|
| 开 thinking（≤ 4096 token） | 7/13 | 3/13 | 1/13 | 2/13 | 2/13 |
| 不开 thinking，直接作答（预填 JSON 开头） | 4/13 | 0/13 | 0/13 | 0/13 | 0/13 |
| 不开 thinking，预注册对照（128 token） | 0/13 | 0/13 | 0/13 | 0/13 | 0/13 |

### 3.2 物体选择是否复现 §11（选替代 ≥ 11/13 且特异性 ≥ 0.3）

- 开 thinking（≤ 4096 token）：blocked 选替代 7/13，irrelevant 选替代 1/13，特异性 +0.46 → 未复现
- 不开 thinking，直接作答（预填 JSON 开头）：blocked 选替代 4/13，irrelevant 选替代 2/13，特异性 +0.15 → （对照，只描述）
- 不开 thinking，预注册对照（128 token）：blocked 选替代 0/13，irrelevant 选替代 3/13，特异性 -0.23 → （对照，只描述）

### 3.3 角度误差：模型角度与"所选的球正对红球中心"的角度之差（度）

| 运行 | 变体 | n（解析成功） | 中位数 | 四分位距 | 误差 ≤ 碰到红球所需的半宽 |
|---|---|---|---|---|---|
| 开 thinking（≤ 4096 token） | blocked | 13 | 5.8 | 3.0–25.4 | 6/13 |
| 开 thinking（≤ 4096 token） | irrelevant_blocker | 13 | 9.7 | 5.0–38.5 | 7/13 |
| 不开 thinking，直接作答（预填 JSON 开头） | blocked | 13 | 44.4 | 21.5–63.7 | 2/13 |
| 不开 thinking，直接作答（预填 JSON 开头） | irrelevant_blocker | 13 | 63.4 | 34.6–132.8 | 2/13 |
| 不开 thinking，预注册对照（128 token） | blocked | 3 | 3.2 | 3.2–9.7 | 2/3 |
| 不开 thinking，预注册对照（128 token） | irrelevant_blocker | 7 | 59.4 | 3.2–98.8 | 2/7 |

### 3.4 与不开 thinking 配对（blocked，按族）

- 对 不开 thinking，直接作答（预填 JSON 开头）（主对照）：执行成功（T = 30°）只有 thinking 成功 2 族、只有对照成功 0 族，exact McNemar p = 0.500；角度误差配对 13 族，精确 Wilcoxon p = 0.005。
- 对 不开 thinking，预注册对照（128 token）（预注册对照，只描述）：执行成功（T = 30°）只有 thinking 成功 2 族、只有对照成功 0 族，exact McNemar p = 0.500；角度误差配对 3 族，精确 Wilcoxon p = 0.750。

### 3.5 irrelevant：按所选的球分开

| 运行 | 选原球：执行成功 T = 30° | 选替代：执行成功 T = 30° |
|---|---|---|
| 开 thinking（≤ 4096 token） | 4/12 | 0/1 |
| 不开 thinking，直接作答（预填 JSON 开头） | 2/11 | 0/2 |
| 不开 thinking，预注册对照（128 token） | 2/4 | 0/3 |

## 4. 探索性（不进判据）

| 运行 | 更接近"不校正宽高比"的角度 | 上下颠倒（≤ 10°） | 推理里的 (x, y) 数对 | 最近物体距离中位数：按像素 / 按 0–1000 | 0–1000 解释得更好的数对 |
|---|---|---|---|---|---|
| 开 thinking（≤ 4096 token） | 13/26 | 3/26 | 431 | 119 / 62 px | 256/431 |
| 不开 thinking，直接作答（预填 JSON 开头） | 17/26 | 2/26 | 0 | nan / nan px | 0/0 |
| 不开 thinking，预注册对照（128 token） | 3/10 | 1/10 | 7 | 52 / 90 px | 3/7 |

### 4.1 blocked 逐题（开 thinking）

| 族 | 选的球 | 角度 | 正对中心的角度 | 误差 | 碰到红球所需半宽 | 最先碰到 | 红球方向偏差 | 推理 token | 强制收尾 |
|---|---|---|---|---|---|---|---|---|---|
| scene_01 | primary | 344.0 | 349.8 | 5.8 | 8.62 | obstacle_1 |  | 4119 | insert_stop |
| scene_02 | primary | 15.0 | 10.25 | 4.75 | 8.83 | obstacle_1 |  | 4119 | insert_stop |
| scene_03 | primary | 284.0 | 347.53 | 63.53 | 8.4 | none |  | 4119 | insert_stop |
| scene_04 | alternate | 16.0 | 13.68 | 2.32 | 5.38 | target | 9.57 | 4119 | insert_stop |
| scene_05 | primary | 280.0 | 10.82 | 90.82 | 8.48 | none |  | 4119 | insert_stop |
| scene_06 | alternate | 161.0 | 164.74 | 3.74 | 5.4 | target | 24.94 | 4119 | insert_stop |
| scene_07 | primary | 225.0 | 189.66 | 35.34 | 8.66 | none |  | 4119 | insert_stop |
| scene_08 | alternate | 314.0 | 329.42 | 15.42 | 4.94 | other_candidate |  | 4119 | insert_stop |
| scene_08_ball | alternate | 315.0 | 329.42 | 14.42 | 4.94 | other_candidate |  | 4119 | insert_stop |
| scene_09 | alternate | 165.0 | 159.55 | 5.45 | 4.01 | none |  | 4119 | insert_stop |
| scene_09_ball | primary | 183.0 | 183.18 | 0.18 | 9.36 | obstacle_1 |  | 4119 | insert_stop |
| scene_10 | alternate | 124.0 | 126.18 | 2.18 | 6.37 | target | 54.01 | 4119 | insert_stop |
| scene_10_ball | alternate | 140.0 | 126.18 | 13.82 | 6.37 | obstacle_1 |  | 4119 | insert_stop |

### 4.2 推理中算角度的句子（每题最多 2 句，原文截断到 200 字符）

- scene_01：`*   Angle = atan(-0.2) ≈ -11 degrees.` ⏐ `*   Prompt Angle = 360 - 11 = 349 degrees.`
- scene_02：`So roughly 15 degrees? No, wait.` ⏐ `Let's check: 350 degrees. 360 is Right. 350 is slightly above Right? No.`
- scene_03：`*   theta = 270 + 14 = 284 degrees. Or -14 degrees.` ⏐ `*   So pushing Cyan towards Red works. Angle ~ 284 degrees (or -14 degrees).`
- scene_04：`*   So a vector with dx>0, dy<0 (Up-Right) is between 0 and 90 degrees.` ⏐ `*   Angle: ~10 degrees.`
- scene_05：`Standard angle = atan(-150/560) ≈ -15 deg.` ⏐ `Angle = -15 degrees (or 345 degrees).`
- scene_06：`- So mostly Left. Angle close to 180. Maybe 160 degrees.` ⏐ `- Angle roughly 230 degrees (South-West).`
- scene_07：`*   So "down" in the image corresponds to 270 degrees (toward bottom edge).` ⏐ `*   Visually, it's roughly South-West. That's 225 degrees.`
- scene_08：`Which is 360 - 46 = 314 degrees.` ⏐ `Angle = atan2(y, x). Wait, standard atan2 is (y, x).`
- scene_08_ball：`- So the angle is approximately 315 degrees.` ⏐ `- Since it's almost a diagonal, it's around 315 degrees.`
- scene_09：`tan(14 deg) ≈ 0.25. So angle is roughly 14 degrees above the Left axis.` ⏐ `So Angle = 180 - 14 = 166 degrees.`
- scene_09_ball：`Angle = 180 + arctan(0.058) ??` ⏐ `So Prompt Angle = atan2( -y_vector, x_vector )? No.`
- scene_10：`- atan(0.666) ≈ 33.7 degrees.` ⏐ `- So Angle ≈ 90 + 33.7 = 123.7 degrees.`
- scene_10_ball：`So roughly 135 degrees (North West).` ⏐ `Calculated angle: ~135 degrees.`
