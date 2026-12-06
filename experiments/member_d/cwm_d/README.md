# D：CWM 补充实验（10/29《四人分工方案》）

任务原文：跑通 CWM，构建位移提示，评估未被提示区域的运动；完成小规模对照实验。
交付：CWM 实验代码、运动补全结果、跨模型比较与展示材料。

## 目录
| 路径 | 内容 |
|---|---|
| `code/cwm_smoke.py` | 冒烟测试：Goal Force 施力 → CWM 位移提示 → 预测帧 → RAFT 光流 → 逐物体统计 |
| `third_party/cwm_dynamics/` | 官方代码 neuroailab/cwm_dynamics @ `c3a4d6a`（sparse checkout：`cwm/`、`external/`），未做任何修改 |
| `weights/stanford_neuroai_models/cwm/3frame_cwm_8x8.pth` | 官方权重，1,331,340,207 字节，sha256 见同目录 `.sha256` |
| `weights/torch/hub/checkpoints/` | torchvision RAFT-large 权重（20.1 MB，download.pytorch.org） |
| `data/causalcascade_inputs_main/` | 从 B 仓库复制的 4 个 factual 场景（首帧、施力 CSV、预览图）和 C 的 `object_frames.csv`，来源见 `SOURCE.txt` |
| `results/1203/smoke/` | 冒烟测试输出：`SUMMARY.md`、`smoke_report.json`、面板图、各条件的预测帧 |
| `data/causalcascade_gt/` | 4 个场景族的事件图（main@d6a4156 原样复制），用于给物体分物理角色 |
| `code/cross_model*.py` | CWM vs Goal Force 跨模型比较：主表、稳健性检查、诊断图 |
| `results/1203/cross_model/` | 跨模型比较输出：`FINDINGS.md`（结论与局限）、`SUMMARY.md`、`CHECKS.md`、`objects.csv`、`diag/` |
| `.venv/` | 独立环境：复用 Anaconda 的 torch 2.7.1（`--system-site-packages`），只额外安装 timm 1.0.31 和 einops 0.8.2 |
| `depth2d/` | 2D 邻接 vs 3D 接触实验：`DESIGN.md`（设计与判据）、`code/`（布局、渲染、CWM、分析）、`results/1203/`（结论见 `FINDINGS.md`） |
| `depth2d/data/causalcascade_blend/` | straight 场景的 `.blend`（Hugging Face 上的 CausalCascade 数据集，CC-BY-4.0；sha256 和来源见 `SOURCE.txt`） |
| `.venv_bpy/` | 渲染环境：Python 3.11.18 + bpy 5.0.1 + numpy 1.26.4（`conda create --solver classic`；本机 conda 的 libmamba 求解器不可用） |

## 运行
```bash
cd cwm_d
.venv/bin/python -I code/cwm_smoke.py --out results/MMDD/smoke
```
默认用 MPS，加 `--device cpu` 可切到 CPU。在 M4 上，一次 CWM 前向约 1.3–2.7 s（MPS 和 CPU 差不多，随系统负载变化）；4 个场景全部跑完约 2 分钟，峰值内存 1.9 GB。

## 绕开官方代码的几个坑（脚本已处理）
1. 不要执行 `pip install -e .`：`setup.py` 会把版本钉死在 torch==2.0.0、numpy==1.23.5、gradio==4.31.0。
2. 只要 import `cwm.model.model_pretrain`，就会触发 `external/__init__.py` 自动 git clone RAFT 和 CutLER、pip 安装 pydensecrf、下载 DINO。脚本会在 import 前用替身模块替换 `external`：光流改用 torchvision RAFT，`FlowSampleFilter` 直接取官方源码里的那个类。
3. 权重用 `torch.load(weights_only=True)` 加载，只把 numpy 标量/dtype 和 `argparse.Namespace` 加进白名单，不做任意反序列化。
4. `get_intervention_outcome` 的位移参数虽然叫 `[x1,y1,x2,y2]`，实际顺序是（行, 列）像素坐标。它会原地修改输入，而且只支持 batch=1。脚本里传的是 patch 中心坐标。
5. 施力的约定：B 的 CSV 里 `projectile_coordy` 从图像底部往上量，`projectile_force_angle` 是数学角度（逆时针为正、y 轴朝上）。854×480 的首帧要先**缩放**（不是裁剪）到 832×480，这些都已和 B 的预览图核对过。
6. `get_segment` 依赖 DINO（CutLER）权重，目前没有下载，所以暂时不用。
7. 小问题：`pos_embed` 不是 buffer，`model.to('mps')` 时不会跟着搬到 GPU，每次前向都要从 CPU 复制一遍，影响不大。

## 全部 35 个场景（2026-12-03）
```bash
caffeinate -i .venv/bin/python -I code/cwm_all35.py --out results/MMDD/all35   # 约 13 分钟，可断点续跑
.venv/bin/python -I code/analyze_all35.py results/MMDD/all35                    # 生成 SUMMARY.md 和 all35_rows.csv
```
和冒烟测试相比多了三项：
- 独占区域指标：每个物体的框扣掉与其他物体重叠的部分；
- 两个垂直方向的推力对照；
- 余弦按每个条件实际挪动的方向计算。

结果见 `results/1203/all35/SUMMARY.md`，要点：
- **对照**：239 个物体全都不动。
- **被推的物体**：k=1、k=2 和反向推时都是 35/35 整体平移，平移量约等于提示的位移。k=3 时 29/35，失败的 6 个全是落球场景，表现为拖影。
- **没被提示的物体**：204 个里有 162 个始终不动。20 个只在正向推时才动（push-like），全部出现在 L 形多米诺场景。
- **质量编辑**：单帧图像里看不出质量。改质量前后的首帧只差渲染噪声（平均 |差| 1.4–2.2/255），CWM 在 10 对里都没有改变任何物体的状态。（12-06 更正：原来写的"首帧逐字节相同"不对，逐字节相同的只有重渲染那一批，见 `results/1203/cross_model/FINDINGS.md` 文末。）

## 跨模型比较：CWM vs Goal Force（2026-12-03）
```bash
.venv/bin/python -I code/cross_model.py --out results/MMDD/cross_model          # SUMMARY.md + objects.csv
.venv/bin/python -I code/cross_model_checks.py --out results/MMDD/cross_model   # CHECKS.md
.venv/bin/python -I code/cross_model_diag.py <gen> --out results/MMDD/cross_model/diag
```
- **输入**：CWM 用 `results/1203/all35` 的结果；Goal Force 用 C 的 `object_frames.csv`（35 个生成视频）；物理角色来自事件图。
- **CWM 的两种判定**：一种是和 GF 相同的像素规则，另一种是只认真实运动的光流规则。
- 结论写在 `results/1203/cross_model/FINDINGS.md`，要点：
  - **被推物体**：两个模型都会沿施力方向推动它。GF 有 32/35 动了，方向余弦中位数 0.92。
  - **早期一致性**：总体 κ 约 0.5，但几乎全部来自 l_turn 一个场景族；其余场景族里，两个模型早期都不动未被推物体。
  - **CWM 的传播方式**：CWM 推动的是画面上挨着、且在推的方向上的物体（包括 3D 里在被推物体后方的 Domino_7），不是沿 3D 接触传播。
  - **像素规则会高估**：它把 CWM 的模糊和褪色也算作运动。背景对照误报 13%，光流规则为 0%。
  - **GF 长时程**：连锁基本走不完，next 阶段物体最终动了的只有 17/58。
  - **反事实编辑**：两个模型的反应都不可靠。
  - **样本量**：14 个事实场景只有 4 张不同的首帧，只能算个案分析。
- 下一步最有用的是拿到 35 个 GF 视频，对 GF 也跑光流规则。

## 2D 邻接 vs 3D 接触（2026-12-03）
设计文档：`depth2d/DESIGN.md`。目标是检验推一个物体时，模型（CWM、Goal Force）按“画面上挨着”还是按“3D 里接触”决定谁跟着动。判据在看结果之前写定（§8）。

**CWM 第 1 轮的结论**（详见 `depth2d/results/1203/FINDINGS.md`）：
- CWM 按画面邻接决定谁跟着动，不按 3D 接触。
  - B 在画面上紧挨 A（轮廓相距约一个补丁以内）时，不管 B 在 A 后方 1.5 m、4 m 还是前方 1.5 m，A 被推离 B 时 B 几乎都被整个拖走，位移约等于 A 的位移（耦合度中位数 0.95–1.00）。
  - 画面上分开的 B（CH、FAR）没有被带走。
  - 单帧里的深度线索很强（B 的着地点比 A 高或低 2–4 个补丁），所以不是画面里缺深度信息。
- 预先写定的判据：反推（拖）R = 0.92（95% 区间 0.83–1.00），正推 R = 1.00，两者都符合 H2D。B40 vs FAR 的反推 p = 0.031。
- 唯一减弱的是前方 2.5 m（F25），但那里的 B 被画成了重影，也不是物理上正确的“原样不动”。这个减弱是深度还是 2D 距离造成的，还分不开。
- **结论是暂定的**：
  - 人工基线还没做；
  - 推背景的对照有 1/54 误报。原因是背景补丁停在 B 旁边一格，B 被它推走了。
- 其他发现：
  - 正推读出受混淆（推的终点补丁落在 B 上），所以以反推为准；
  - 固定 B 时，6/36 个布局里 A 也推不动了；
  - 同深度、画面上隔 3–4.5 个补丁的 B 在正推时会被“隔空推”。

**CWM 第 2 轮（2026-12-04，判据预先写在 DESIGN §15；详见 FINDINGS §9）**：
- 84 个布局，按 A、B 投影轮廓的最近距离匹配（约 4 px 和约 56 px 两档，外加 B 在后 1.5 m 时的距离扫描），背景补丁离物体至少 3 格。
- 有效性检查全部通过：两个对照误报都是 0/84，A 都在动，不推时 84/84 静止。
- 轮廓距离相同时，五种深度（同深度、后 1.5/4 m、前 1.5/2.5 m）的 B 都被拖走（6/6、6/6、5/6、6/6、4/6，耦合度中位数 0.94–1.01）。按判据，第 1 轮 F25 的减弱是 2D 距离造成的，不是深度。
- 隔空推（约 56 px、正推 1 格）在各深度都有，B 在前方时减弱（6/6、6/6、6/6、4/6、3/6）。
- 分组半径约 3 个补丁（约 50 px）。17–34 px 处有些 B 是被画成拖影，光流因此给出虚高的位移。
- 产出：`results/1203/r2/`（`layouts/`、`renders/`、`cwm/RESULTS_R2.md`、`cwm/coupling_r2.png`）；代码 `code/make_layouts_r2.py`、`code/run_r2.sh`、`code/analyze_r2.py`。
- 论文版主图（12-05，只重画、不重跑）：`results/1205/fig_cwm_drag.png`，代码 `code/fig_cwm_drag.py`，在 `force-physics-research` 下运行 `python -I cwm_d/depth2d/code/fig_cwm_drag.py`。

**步骤和产出**（命令见 DESIGN §13）
1. **布局**：v1 用拟合相机（`results/1203/layouts.json`，保留）；v2 直接读 `.blend` 的相机和网格（`results/1203/layouts_v2/`），54 个布局，主要条件 2D 间隙误差 ≤ 0.1 px。
2. **本机渲染**：`code/render_layouts.py`，环境 `.venv_bpy`，2026-12-03。计算时间约 50 分钟（插电时每张约 32 s，用电池时 75–80 s）。
   - 设置照搬 B 的 rerender。
   - 每个布局都有：首帧、可见/完整实例掩码、深度、Bullet 物理真值，在 `results/1203/renders/`。
   - 检查：`RENDER_CHECKS.md`（150 ms 真值 54/54，Bullet 整段真值 50/54）、`DEPTH_CUES.md`、`COLOR_MASKS.md`。
3. **GF 输入已备好**：`renders/gf_inputs_P2/`（主条件，54 个）、`gf_inputs_P1/`（24 个），优先级见 `manifest.csv`，运行说明见 `renders/README_GF.md`。需要有 GPU 的队友。
4. **人工基线材料**：`results/1203/human_baseline/`（54 张打乱顺序的图、答题表；答案键单独存放，不要给答题人看）。
   - 评分（12-05 写好，早于任何答卷）：在 `force-physics-research` 下运行 `python -I cwm_d/depth2d/code/score_human_baseline.py --answers 答卷1.csv 答卷2.csv 答卷3.csv`，输出到 `cwm_d/depth2d/results/<当天 MMDD>/human_baseline/RESULTS_HUMAN.md`。
   - 判据（DESIGN §7）：每个条件问题 1 的人工正确率 ≥ 90%。每个条件 18 个回答，错 2 个就是 89%。
5. **CWM**：`code/cwm_depth2d.py` → `results/1203/cwm/`（每个布局约 10 秒）。
   - 预先写定的分析：`code/analyze_depth2d.py` → `cwm/RESULTS.md`、`p_B_follows_by_cell.png`。
   - 事后补充分析：`code/cwm_followup.py` → `cwm/FOLLOWUP.md`、`coupling_by_cell.png`。
   - 示例图：`code/examples_figure.py` → `cwm/examples_a-1_domino.png`。
6. **第 0 阶段**（动机）：CWM 在 15 张重渲染首帧上的结果在 `results/1203/all35_rerender/`，汇总表 `depth2d/results/1203/phase0_table.md`。画面上相接、3D 里相距 4.0–5.3 m 的 3 个物体，正推、反推时都被拖动。（12-06 更正：原来写的是 4 个，其中平台场景的柱子 Tower_Base 原点离被推木块 3.2 m，但它就是托着这块的柱子，实际接触，不该算。）

**待做**（按信息量排序）：
1. 人工基线（3 人各约 10 分钟）；
2. GF 的 78 个视频；
3. ~~针对混淆的 CWM 第 2 轮~~：2026-12-04 已完成，见上。
4. 相机抬高。

## 已知局限
- CWM 只预测 150 ms 后的一帧，测不了多米诺长链。
- 用的是 224×224 的正方形裁剪，画面右侧的物体可能被裁掉。
- 35 个场景和跨模型比较的逐物体统计用的是 C 的轴对齐框，框之间会重叠。depth2d 已改用渲染出的实例掩码；那 35 个场景还没有掩码。
- 像素规则（灰度差 > 0.08 的像素占框 ≥ 10%）会把 CWM 的模糊和褪色算成运动。判断 CWM 是否推动了物体，要以光流为准。
- 反过来，光流看不到“重影”：CWM 不确定物体动不动时会把它画糊，光流接近 0。depth2d 里同时报告像素变化（`cwm/FOLLOWUP.md` §6）。
- CWM 的“推”要求被移动的补丁原样出现在终点。被推物体在 224 尺度下比位移窄时，终点补丁会盖到紧挨着的物体上，等于在提示里规定了遮挡关系。所以 depth2d 以反推为主读出。
- 垂直方向的推几乎推不动物体（54 个布局里只有 2 个和 16 个），不能用来检验拖动。
