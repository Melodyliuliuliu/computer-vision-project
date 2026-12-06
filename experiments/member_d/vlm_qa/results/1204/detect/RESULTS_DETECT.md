# 4B 只做检测 + 代码算几何（DESIGN §13）：结果

- 生成：`code/detect_plan.py analyze`；逐题数据：`detect_rows.csv`。判据写定于运行之前（DESIGN §13）。
- 评分与 §12 相同：规划出的（物体, 角度）在 A 的 oracle 几何上直线推出去，最先碰到红球且红球方向与目标相差 ≤ T 才算成功。

## 1. 检测

| 读法 | 变体 | 完成 | 三颗球都找到 | 障碍物个数对得上 | 定位误差中位数 px：红球 / 原球 / 替代球 / 障碍物 |
|---|---|---|---|---|---|
| 0–1000（主） | blocked | 13/13 | 11/13 | 4/13 | 1.1 / 1.3 / 1.1 / 1.1 |
| 0–1000（主） | irrelevant_blocker | 13/13 | 13/13 | 9/13 | 0.9 / 1.0 / 0.9 / 1.0 |
| 像素（次） | blocked | 13/13 | 11/13 | 4/13 | 286.3 / 226.8 / 388.7 / 256.4 |
| 像素（次） | irrelevant_blocker | 13/13 | 13/13 | 9/13 | 285.8 / 254.7 / 402.2 / 118.9 |

## 2. 主指标：blocked，扫描规划器，0–1000 读法，T = 30°

- **4/13**（Wilson 95% 0.13–0.58）；同一规划器用 oracle 几何的上限：13/13。
- **预注册判定：感知也不够精确**
- 判据：≥ 10/13 感知足够精确；≤ 4/13 感知也不够精确；5–9/13 部分。

## 3. 次要指标

| 规划器 | 读法 | 变体 | 选替代 | 先碰到红球 | T = 20° | T = 30° | T = 45° | 用了 fallback | oracle 上限（T = 30°） |
|---|---|---|---|---|---|---|---|---|---|
| scan | k | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 13/13 |
| scan | k | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 13/13 |
| scan | px | blocked | 4/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 | 13/13 |
| scan | px | irrelevant_blocker | 0/13 | 6/13 | 4/13 | 5/13 | 6/13 | 0 | 13/13 |
| centre | k | blocked | 4/13 | 4/13 | 4/13 | 4/13 | 4/13 | 0 | 9/13 |
| centre | k | irrelevant_blocker | 0/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0 | 13/13 |
| centre | px | blocked | 4/13 | 0/13 | 0/13 | 0/13 | 0/13 | 0 | 9/13 |
| centre | px | irrelevant_blocker | 0/13 | 12/13 | 6/13 | 6/13 | 9/13 | 0 | 13/13 |

- 与 §12（4B 开 thinking 自己给角度）按族配对，blocked T = 30°：只有本实验成功 4 族，只有 §12 成功 0 族，exact McNemar p = 0.125（两边设定不同，只作描述）。

## 4. blocked 逐题（扫描规划器，0–1000 读法）

| 族 | 框数 | 三球都找到 | 障碍物（检测/真实） | 定位误差 px：红 / 原 / 替 / 障 | 规划：球, 角度 | oracle 规划：球, 角度 | 角度差 | 结果 |
|---|---|---|---|---|---|---|---|---|
| scene_01 | 4 | 是 | 1/1 | 1.3 / 1.1 / 0.7 / 0.9 | alternate, 16.12（scan） | alternate, 16.15 | 0.03 | target，红球偏 4.9°，成功 |
| scene_02 | 4 | 是 | 1/1 | 1.4 / 1.3 / 1.4 / 1.8 | alternate, 343.23（scan） | alternate, 343.05 | 0.18 | target，红球偏 7.44°，成功 |
| scene_03 | 4 | 是 | 1/1 | 0.2 / 0.2 / 0.2 / 1.2 | alternate, 17.95（scan） | alternate, 17.98 | 0.03 | target，红球偏 3.39°，成功 |
| scene_04 | 4 | 是 | 1/1 | 1.5 / 1.2 / 1.6 / 0.8 | alternate, 14.75（scan） | alternate, 14.62 | 0.13 | target，红球偏 3.27°，成功 |
| scene_05 | 3 | 是 | 0/1 | 0.2 / 1.8 / 1.1 / nan | primary, 12.6（scan） | alternate, 340.18 |  | obstacle_1 |
| scene_06 | 4 | 是 | 0/1 | 1.1 / 0.6 / 0.4 / nan | primary, 192.8（scan） | alternate, 163.45 |  | obstacle_1 |
| scene_07 | 4 | 否 | 0/1 | 0.3 / nan / nan / nan | —, （missing） | alternate, 164.98 |  | no_plan |
| scene_08 | 4 | 是 | 0/1 | 1.3 / 2.5 / 0.8 / nan | primary, 351.65（scan） | alternate, 328.58 |  | obstacle_1 |
| scene_08_ball | 3 | 是 | 0/1 | 1.0 / 1.4 / 0.7 / nan | primary, 352.23（scan） | alternate, 328.58 |  | obstacle_1 |
| scene_09 | 4 | 是 | 0/1 | 2.2 / 126.8 / 2.0 / nan | primary, 183.38（scan） | alternate, 159.25 |  | obstacle_1 |
| scene_09_ball | 4 | 否 | 0/1 | 0.3 / nan / nan / nan | —, （missing） | alternate, 159.25 |  | no_plan |
| scene_10 | 4 | 是 | 0/1 | 4.4 / 94.6 / 2.0 / nan | primary, 86.03（scan） | alternate, 128.62 |  | obstacle_1 |
| scene_10_ball | 4 | 是 | 0/1 | 0.1 / 0.6 / 1.4 / nan | primary, 84.23（scan） | alternate, 128.62 |  | obstacle_1 |
