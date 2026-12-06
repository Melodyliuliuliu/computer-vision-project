# §13 事后诊断（不在预注册之内）

- 写于 2026-12-05 05:53，在读过 `RESULTS_DETECT.md` 之后。不改变 §13 的预注册判定。
- 生成：`code/detect_posthoc.py`；逐题：`posthoc_detect_rows.csv`。

## 1. 标签审计：每个框对应最近的真实物体，标签是否叫对了它的颜色

| 变体 | 框都在某个真实物体 20 px 内 | 框出了障碍物 | 障碍物标签正确（没叫成红/青/橙） | 所有框标签都一样 | 标签正确的框 |
|---|---|---|---|---|---|
| blocked | 13/13 | 11/13 | 4/13 | 2/13 | 39/50 |
| irrelevant_blocker | 13/13 | 13/13 | 9/13 | 0/13 | 48/52 |

- 所有框到最近真实物体的距离：中位数 1.1 px，最大 4.4 px（共 102 个框）。

## 2. 如果身份都对：4B 的框 + oracle 身份 + 同一个扫描规划器

这里用 oracle 只是为了给框贴对身份；位置和大小仍是 4B 的框。这是"4B 的框 + 正确标签"的上限，不是可以实际运行的规划器。

- blocked：T = 30° 成功 11/13；其中框出了障碍物的 11 题成功 11。
- irrelevant_blocker：T = 30° 成功 13/13；其中框出了障碍物的 13 题成功 13。

## 3. blocked 逐题标签

| 族 | 框数 | 标签 → 最近的真实物体（距离） | 身份对时的结果 |
|---|---|---|---|
| scene_01 | 4 | orange ball->alternate(0.7px) ; cyan ball->primary(1.1px) ; red ball->target(1.3px) ; gray ball->obstacle_1(0.9px) | alternate, 16.12：成功 |
| scene_02 | 4 | red ball->target(1.4px) ; cyan ball->alternate(1.4px) ; orange ball->primary(1.3px) ; other objects->obstacle_1(1.8px) | alternate, 343.23：成功 |
| scene_03 | 4 | red ball->target(0.2px) ; cyan ball->primary(0.2px) ; orange ball->alternate(0.2px) ; other objects->obstacle_1(1.2px) | alternate, 17.95：成功 |
| scene_04 | 4 | cyan ball->alternate(1.6px) ; orange ball->primary(1.2px) ; red ball->target(1.5px) ; other objects->obstacle_1(0.8px) | alternate, 14.75：成功 |
| scene_05 | 3 | red ball->target(0.2px) ; cyan ball->primary(1.8px) ; orange ball->alternate(1.1px) | primary, 12.6：失败 |
| scene_06 | 4 | red ball->target(1.1px) ; red ball->obstacle_1(0.5px) ; orange ball->primary(0.6px) ; cyan ball->alternate(0.4px) | alternate, 163.5：成功 |
| scene_07 | 4 | red ball->target(0.3px) ; red ball->obstacle_1(0.4px) ; red ball->primary(0.2px) ; red ball->alternate(1.2px) | alternate, 164.98：成功 |
| scene_08 | 4 | red puck->target(1.3px) ; cyan puck->alternate(0.8px) ; orange puck->primary(2.5px) ; orange puck->obstacle_1(2.3px) | alternate, 328.45：成功 |
| scene_08_ball | 3 | red ball->target(1.0px) ; cyan ball->alternate(0.7px) ; orange ball->primary(1.4px) | primary, 352.23：失败 |
| scene_09 | 4 | red puck->target(2.2px) ; cyan puck->obstacle_1(0.7px) ; cyan puck->primary(1.9px) ; orange puck->alternate(2.0px) | alternate, 158.95：成功 |
| scene_09_ball | 4 | red ball->target(0.3px) ; red ball->obstacle_1(2.8px) ; red ball->primary(1.0px) ; red ball->alternate(1.1px) | alternate, 158.85：成功 |
| scene_10 | 4 | red puck->target(4.4px) ; orange puck->obstacle_1(1.2px) ; orange puck->primary(0.6px) ; cyan puck->alternate(2.0px) | alternate, 128.5：成功 |
| scene_10_ball | 4 | red ball->target(0.1px) ; red ball->obstacle_1(0.4px) ; orange ball->primary(0.6px) ; cyan ball->alternate(1.4px) | alternate, 128.68：成功 |
