# VLM 选出的动作 → Goal Force 直接施力模式（两段式基线交接，2026-12-04）

**用途**：检验"VLM 先选动作，再交给力控制视频模型"这个两段式基线（见 `vlm_qa/FINDINGS.md` §4）。

**这是可选扩展**（12-04 22:00 起）：D 部分的结论不依赖这些视频，见 `../../D_CONCLUSIONS.md`。跑了只是把两段式放进与 GF 同一张表。执行精度的完整几何分析（每个候选的成功方向窗口、N 个方向一档时能否成功）见 `../results/1204/action_precision/SUMMARY.md`。

**动作来源**：Qwen3.5-4B 开 thinking 的验证（`vlm_qa/DESIGN.md` §11）。
- 范围：A 的 13 个场景族，每族取 blocked 和 irrelevant_blocker 两个变体，共 26 张首帧。
- VLM 看的就是 A 的 `input_blender.png`。

## 怎么跑
- 用跑 A 场景 Goal Force 模式的同一个 checkpoint 和推理脚本（官方仓库的 `scripts/inference/inference_goal_force.sh`），只换输入 CSV。
- CSV 按 Goal Force README 的直接施力模式（Direct Force）填写：

  | 列 | 填的值 |
  |---|---|
  | `projectile_force_angle` | 推的方向。0° = 向右，90° = 向上，与 A 的 CSV 约定相同 |
  | `projectile_force_magnitude` | 350，沿用该场景目标力的大小。VLM 不输出力的大小，需要的话可以统一改 |
  | `projectile_coordx/y` | VLM 选中那颗球的中心像素坐标，取自 A 的 `oracle.json` |
  | `target_indirect_force_angle`、`target_indirect_force_magnitude` | -1.0 |
  | `projectile_mass`、`target_mass` | -1 |
  | 其余列 | 目标坐标、宽高、caption 都与 A 的 CSV 相同 |

- 目录结构与 A 的场景包相同：
  - 每个 CSV 旁边放一份 A 原图的拷贝，sha256 已核对一致；
  - `image` 字段指向这份拷贝。
- `inference_jobs_vlm_direct.csv` 共 208 个任务：26 张首帧 × 2 组动作 × 4 个种子。
  - 种子为 11、23、37、51，与 `inference_jobs_for_B.csv` 相同；
  - `priority` 列是建议的运行顺序。
- 建议先做最小端到端试验，只跑 `scene_01__blocked__vlm-aimed__seed_11`，检查两点：
  - 推力作用在橙球（替代候选）上；
  - 方向朝右上方的红球。

## 两组动作
| 组 | 推哪个 | 往哪推 | 用途 | priority |
|---|---|---|---|---|
| aimed | VLM 选的物体 | 见表下说明 | 两段式基线的主版本：只考 VLM 选的物体，方向由几何算好 | blocked 1，irrelevant 2 |
| compass | VLM 选的物体 | VLM 自己说的方向（8 个方向之一，45° 一档） | 照 VLM 原话执行 | blocked 3，irrelevant 4 |

aimed 组方向的取法：
- 在离障碍物和另一颗候选都至少 5 px 的前提下，选红球出射方向最接近目标方向的直线推法（按 0.05° 扫描）。
- 如果所选物体根本没有畅通的直线，就改为瞄准红球中心。这种情况只出现在 scene_10_ball 的 blocked。

## 直线几何的预期
按直线圆盘模型推算，不计摩擦、旋转和桌边。视频如果物理正确，应该接近这个结果：

| 组 | blocked：先碰到红球 | irrelevant：先碰到红球 | 红球出射方向与目标方向之差 |
|---|---|---|---|
| aimed | 12/13 | 13/13 | 见表下说明 |
| compass | **0/13** | 4/13 | 19.9–34.6°（irrelevant 中碰到红球的 4 次） |

- aimed 组 blocked 唯一碰不到红球的是 scene_10_ball：VLM 选了被挡的原球，会先撞上障碍物。
- aimed 组红球方向的偏差：
  - irrelevant：全部 ≤ 0.2°；
  - blocked：7 族 ≤ 0.2°，scene_10 9.0°，scene_09/09_ball 11.1°，scene_08/08_ball 21.3°。
- compass 组 blocked 的 13 次里：9 次先撞上另一颗候选，2 次先撞障碍物，2 次什么也碰不到。

结论：照 VLM 原话的 8 个方向推，被挡场景里一次都碰不到红球。两段式要成立，方向必须另外用几何算。不开 thinking 时的贪心答案也一样，这 26 张首帧里没有一次会先碰到红球（`nothink_compass_first_contact` 列）。

## 给评测规则的提醒
供 A 和 B 冻结角度容差时参考。
- blocked 变体里，替代候选的直线推法能做到的最小红球方向偏差：
  - 多数族 ≤ 0.2°；
  - scene_08/08_ball 最少 13.0°，要求离障碍物 5 px 时为 21.3°；
  - scene_09/09_ball 最少 2.8°，要求 5 px 余量时为 11.1°。
- 如果角度容差比这些值还小，这几个族在 blocked 下就没有能通过评测的直线解。
- 瞄准红球中心推（也就是沿 A 的走廊推）时，blocked 中红球方向偏差为 13.7–36.1°。
- 每个首帧的数值见 `vlm_actions_summary.csv` 中这几列：
  - `*_first_contact`
  - `*_target_dir_error_deg`
  - `best_reachable_target_dir_error_deg`

## 文件
- `vlm_actions_summary.csv`：每张首帧一行，共 26 行。内容包括：
  - VLM 的选择和原话方向；
  - 两组动作的角度，另有两个只作参考的角度：瞄准红球中心（`center`），以及让红球恰好沿目标方向的击球点（`ghost`）；
  - 几何预期；
  - 不开 thinking 时的贪心答案（`nothink_*` 列）。
- `inference_jobs_vlm_direct.csv`：任务清单。`input_csv` 是相对本目录的路径，`oracle_json_in_A_package` 是相对 A 场景包的路径。
- `scenes/<场景族>/<变体>/{aimed,compass}/`：Goal Force 输入 CSV 和首帧。
- 生成脚本：`vlm_qa/code/make_fp_handoff.py`。

## 局限
- 只有 blocked 和 irrelevant 两个变体有开 thinking 的动作，factual 和 visual_change 没有。
- 每张首帧只有 VLM 的一个样本；26 题里有 19 题的推理到 4096 token 时被强制收尾。
- 力的大小 350 是我们定的，不是 VLM 给的。
- 几何预期用的是直线圆盘模型，不考虑摩擦、旋转、桌边，也不考虑视频模型的渲染误差。
