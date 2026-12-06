# 实验设计：推一个物体时，模型按“画面上挨着”还是按“3D 里接触”来决定谁跟着动？

2026-12-03 草案，D 负责。目标模型是 CWM 和 Goal Force（GF）。

## 0. 一句话
在同一个房间里，保持未被推的物体 B 在画面上与被推物体 A 的关系不变（相接），只改 B 的深度：
- 与 A 同深度、会被撞到；
- 在 A 后方，或在 A 前方。

然后看两个模型是否仍然让 B 动。

## 1. 动机与初步证据
1. **跨模型比较里的现象**（`../results/1203/cross_model/FINDINGS.md`）：原图 l_turn 中，CWM 推动了 Domino_7。它在画面上挨着被推物体，3D 里却在 4.4 m 外。
2. **第 0 阶段**（本次新做，`results/1203/phase0_table.md`）：在 B 重渲染的 4 张事实首帧上重跑 CWM。

   | 首帧 | 2D 关系 | 3D 距离 | 物体数 | 正推时动了 | 反推时动了 |
   |---|---|---|---|---|---|
   | 重渲染 | 相接或重叠 | ≥ 1.5 m | 4 | 4 | 4 |
   | 重渲染 | 分开 | ≥ 1.5 m | 20 | 2 | 2 |
   | 原图 | 相接或重叠 | ≥ 1.5 m | 5 | 1 | 1 |
   | 原图 | 分开 | ≥ 1.5 m | 19 | 1 | 0 |

   - 重渲染图里，画面上相接、3D 里很远的物体全部被一起拖动，正推、反推都动：Domino_7、目标球、Vase_Back1、Tower_Base。见 `../results/1203/all35_rerender/diag/`。
   - 原图里同类物体只有 1/5，所以效应强度会随渲染变化。
   - 自然场景里，2D 相邻和物体类型、遮挡、场景杂乱度混在一起，因此需要受控实验。
3. **一个被否定的猜测**：此前从原图推测“只有和 A 同类的物体才会被带动”（多米诺会、花瓶不会）。这不成立：原图里 Vase_Back1 反推时也被带动，重渲染图里正推、反推都被带动。外观仍作为一个因素保留，但没有先验支持。

## 2. 文献定位（检索于 2026-12-03，不是系统综述）
| | 内容 |
|---|---|
| 可借鉴 | **CWM 原文**（Bear et al. 2023, [2306.01828](https://arxiv.org/abs/2306.01828)）明确写到，单补丁 poke 会带动相邻物体，并提出“Move + Stop”补丁 → 我们加一个“B 远端固定”的对照。<br>**CWM 动力学**（Venkatesh et al., ECCV 2024, [2312.06721](https://arxiv.org/abs/2312.06721)）：可见补丁落在预期运动位置上会产生冲突 → 推点和锚点都避开 B。<br>**SpelkeNet**（[2507.16038](https://arxiv.org/abs/2507.16038)）、**PSI**（[2509.09737](https://arxiv.org/abs/2509.09737)）、[2606.00439](https://arxiv.org/abs/2606.00439)：都指出 CWM 会合并相邻物体；后两者声称能遵守深度顺序 → 有权重的话可作为更强的基线。<br>**CausalCascade**（[2610.15562](https://arxiv.org/abs/2610.15562)）：房间、物体、相机都来自它。<br>**Goal Force**（[2601.05848](https://arxiv.org/abs/2601.05848)）：训练数据是随机相机下的多米诺和小球，没有遮挡物或刻意的深度分离；力控制本身是画面上移动的高斯斑。<br>**GeCo / OccluBench**（[2512.22274](https://arxiv.org/abs/2512.22274)）：用深度重投影检查遮挡一致性 → 可借来检查 GF 视频里 A 从 B 前后经过时的遮挡。 |
| 我们的差异 | 用最小对：固定 2D 关系，只改 3D 关系（同深度、后方、前方、深度差大小），并有刚体仿真真值；同时测 poke 式世界模型（CWM）和力控制的视频扩散模型（GF）。没找到做同样事情的工作。 |
| 重叠风险 | “CWM 会合并相邻物体”是已知结论，单报这一点不算新。贡献必须落在三处：(1) 2D 与 3D 的定量拆分，以及深度线索起不起作用；(2) GF 会不会犯同样的错；(3) 两类模型的对比。<br>CausalCascade 论文已报告“视频模型对干预的选择性弱”，我们在反事实上的结论与它一致，不能当作新发现。 |

## 3. 问题与假设
**问题**：推 A 时，未被提示的 B 动不动，取决于 B 在画面上是否与 A 相邻（2D），还是在 3D 里是否位于 A 的运动路径上？

| 假设 | 预测 |
|---|---|
| H2D | 2D 关系相同时，改变深度不影响 B 动不动 |
| H3D | 只有 3D 路径上的 B 会动 |
| 部分依赖 | 深度线索部分起作用：深度差越大越少被带动，或前方和后方不对称，或 A 遮住 B 时更少被带动 |

- CWM 的先验偏 H2D（已知问题加上第 0 阶段结果）。
- GF 没有先验：训练数据里没有深度分离的例子，但它预测完整视频，物理过程更完整。

## 4. 刺激
**房间**：CausalCascade 的 straight_domino_line。相机、HDRI、地板、墙、灯光、材质全部沿用，渲染设置同 B 的 rerender（静止、Cycles、832×480、加主光）。删掉原有物体，只放 A 和 B。

**相机**：v2 起直接读 `.blend` 里的相机（`code/dump_camera.py`）：50 mm 镜头、36 mm 传感器、水平适配，832×480 下 f = 1155.6 px。我的针孔投影与 Blender 自带投影最大差 0.002 px。参数：
- 相机在 (−3.74, −13.85, 3.68) m，偏航 14.15°，俯视 7.91°；
- 水平视场角 39.6°。
- v1（`results/1203/layouts.json`，保留未删）用的是按重渲染帧 2D/3D 对应关系拟合的相机。中心点重投影误差只有 0.03 px，但相机高度和物体尺寸互相抵消：相机高 3.736 m（真值 3.679 m），多米诺高 1.848 m（真值 1.8 m）。在真实相机下重测，v1 的“刚好相接”实际是 −1.7 到 +0.4 px（花瓶 −1.7 到 −0.9 px，略有重叠）。v2 重新求解（`results/1203/layouts_v2/`），主要条件的轮廓间隙 ≤ 0.1 px。

**物体**（v2 用 `.blend` 里的网格）：
- **A**：青色多米诺（Domino_Teal），0.2 × 0.8 × 1.8 m，0.5 kg，沿 +x 推。+x 是直线连锁倒下的方向，在画面上几乎水平向右（GF 力角 2.8°，B straight 的是 2.9°）。
- **B**：两种，统一用场景里紫色多米诺的材质（Mat_Purple），两种 B 只差形状。
  - 多米诺：Domino_Purple，与 A 同形，0.5 kg。
  - “花瓶”：Vase_Back1。它其实是圆台：底半径 0.25 m、顶半径 0.10 m、高 1.5 m，2 kg。v1 按圆柱拟合是错的。
  - CausalCascade 给花瓶的碰撞体是半径处处 0.25 m 的圆柱，比看得见的形状大。v2 改为凸包碰撞体，让物理真值和模型看到的形状一致。

**9 个条件**：“2D 间隙”指沿推的方向，两者在画面上轮廓之间的距离。

| 条件 | B 的 3D 位置 | 2D 关系 | 物理真值：0.15 s | 物理真值：整段 |
|---|---|---|---|---|
| S0 | 同深度，在推 2 格的位移之内（间隙 0.06–0.40 m，推 2 格相当于 0.41–0.47 m） | 间隙 0 | 被撞 | 动 |
| B15 / B40 | A 后方 1.5 / 4.0 m | 间隙 0 | 不动 | 不动 |
| F15 / F25 | A 前方 1.5 / 2.5 m | 间隙 0 | 不动 | 不动 |
| T0（正对照） | 同深度，3D 里贴着 | B 被 A 遮住 1–54%（随视角变化） | 被撞 | 动 |
| O40 | 后方 4.0 m，A 遮住 B 的 30% | 重叠（重现自然场景里的情形） | 不动 | 不动 |
| CH | 同深度，前方 1.2 m（A 倒下后才撞到） | 间隙 42–73 px | 不动 | 动 |
| FAR（负对照） | 后方 4.0 m，在推的反方向、相距 100 px | 不在路径上 | 不动 | 不动 |

**布局数量**：A 取 3 个位置（x = −3、−1、+1 m）× 2 种 B × 9 个条件 = 54 张。全部可行，都在画面内，B 也都在 CWM 的裁剪范围内。
- 主要条件的 2D 间隙匹配误差 ≤ 0.1 px（按投影轮廓计算）；在渲染掩码上按像素中心实测为 0–1.6 px（相邻像素就是这个量级）。
- 未能完全匹配的是“推 2 格能扫过 B 的比例”：F25 的花瓶只有 0.23–0.32，其他主要条件为 0.35–1.0。分析时作为协变量。
- **物理真值的一个例外**：S0 的花瓶会被 A 碰到（0.13–0.21 s），但 2 kg 的圆台只滑约 2 cm、不倒，按“动了”的判据算不动。对 CWM（150 ms 平移真值）它仍是“被撞”；对 GF 的整段真值，S0 花瓶不是干净的阳性条件，单独报告。
- 见 `results/1203/layouts_v2/layouts_table.md`、`layouts_v2/layouts_preview.png`（只画轮廓）和渲染总览 `results/1203/renders/contact_sheet.png`。

**扩展**（第 2 轮）：
- A 取 6 个位置，加镜像（向 −x 推），每个条件 12 对；
- 抬高相机（俯角 8° → 25°），检验深度线索变强后，模型对 2D 的依赖是否下降。

## 5. 渲染与物理真值
**渲染**（D，本机，2026-12-03，`code/render_layouts.py`）：
- bpy 5.0.1。场景构建和渲染设置照搬 B 的 `rebuild_scenes.py`（goalforce-rerender@b6a5e22）：Cycles CPU、256 自适应采样、OIDN、AgX、按 HDRI 最亮光源加的主光（方向与她 straight 的完全一致）、多米诺渲染倒角、地板改盒子碰撞体、1 mm 碰撞边距。
- 删掉原有动态物体，只放 A 和 B。每张 70–90 s（M4 无风扇）。
- `.blend` 来自 Hugging Face 上的 CausalCascade 数据集（CC-BY-4.0），sha256 与仓库里的 LFS 指针一致；打开时关闭内嵌脚本自动执行。

输出在 `results/1203/renders/`：
- `rgb/`：首帧；
- `masks/`：可见实例掩码（A 红、B 绿，两者同时在场），以及各自单独渲染的完整轮廓（npz）——替代互相重叠的框；
- `depth/`：沿相机轴的深度（m，npz）；
- `meta/`：投影框、在掩码上实测的 2D 关系、遮挡比例、深度、物理真值摘要；
- `physics/`：Bullet 逐帧轨迹（不推、推）；
- `gf_inputs_P2/`、`gf_inputs_P1/`（§6）、`objects_2d.json`（B 的格式）、`RENDER_CHECKS.md`、`contact_sheet.png`；
- `../human_baseline/`：人工基线材料（图上画了推的方向，顺序打乱，答案键单独存放）。

**两种物理真值**：
- **CWM（150 ms）**：推 2 格相当于把 A 平移 0.41–0.47 m；B 在这段路径上就算被撞（S0、T0）。推 1、3 格按比例算。
- **GF（整段）**：Bullet 仿真，A 绕前下棱在 2 帧内倾斜 7° 后松开（与 B 的 `--simulate` 相同），记录 5 s 内 A、B 的逐帧轨迹。“动了”= 位移 > 5 cm 或倾斜 > 5°（她的判据），另记 B 首次被碰到的时间。
- 不推时 A、B 必须静止（检验摆放是否稳定）。
- 与条件定义不一致的布局在 `RENDER_CHECKS.md` 里列出，分析时单独报告。

## 6. 模型条件
**CWM**（本机）：
- 沿用 `cwm_all35.py` 的 8 个条件：无推动、推背景、推 1/2/3 格、反推、两个垂直方向。
- 新增“B 远端固定”：在 B 不会被 A 覆盖的部分放 2 个静止补丁，看 CWM 会不会因此改为生成正确的遮挡。
- 54 张约 20 分钟。

**GF**（GPU，需要队友）：输入已生成，在 `results/1203/renders/gf_inputs_P2/` 和 `gf_inputs_P1/`，`manifest.csv` 里有优先级。
- **字幕改用 P2**：
  - B 用的 P1 是 GF 训练字幕原文 “A domino collides with another domino, causing a chain reaction.”，它直接告诉模型会有碰撞和连锁。
  - 在 B15/B40/F15/F25/FAR 这些物理上撞不到的条件里，GF 让 B 动可能只是照着字幕做，与 2D/3D 无关。
  - 所以主条件用 P2 风格，只描述场景，不含运动和因果，例如 “A teal domino and a purple vase stand upright on a tiled tabletop.”
- **优先级 1**：P2，力 30，种子 5，54 个视频。
- **优先级 2**：P1 跑 S0、B15、F15、FAR，共 24 个，量化字幕本身的作用。
- **之后再加**：
  - S0、B15、F15、O40 各加 2 个种子，48 个；
  - S0、B15 加反向力，12 个，用来区分“推开”和“合并”。

## 7. 指标
- **主指标**：B 的“远端区域”是否在动。远端区域 = B 的实例掩码，扣掉 A 在起点和终点位置覆盖的像素（GF 用 A 各帧掩码的并集），再向内收 3 px。判定沿用光流规则：平均 ≥ 1 px，运动像素 ≥ 20%。
  - CWM：比较输入和预测。
  - GF：比较第 0 帧和每个 latent 帧。
- **为什么不用整个框**：正推时 A 会从 B 前面经过，光流会把 A 的运动算到 B 头上；反推时 A 会让出 B 原本被挡住的部分。这两种情况在跨模型比较里都出现过。
- **CWM 的读出**（`code/cwm_depth2d.py`，在看结果之前定好）：
  - **远端区域**：按每个条件分别算。B 的可见掩码扣掉 A 在起点和整条推动路径（0 到该条件的补丁位移）上的完整轮廓，再外扩 3 px（832 尺度）；224 像素里至少 75% 落在区域内才计入；不足 20 个像素记为不可测。
  - **推（push）**：正推 2 格，B 远端区域“跟着动”，即光流规则判为动，且方向余弦 ≥ 0.7。物理上只有 S0、T0 应该如此。
    - B 窄时，A 的扫过区会盖住整个 B。例如 A 在 x = −3 m 时的多米诺 B 宽 25 px，推 2 格扫过 34 px。
    - 这些布局记为不可测，另看正推 1 格。
  - **拖（drag）**：反推 2 格，B 远端区域跟着 A 离开。物理上在所有条件下都不对（A 是离开 B），所以这是“分组错误”的干净度量。
  - **垂直推**：只有 A 确实动了的布局才能用来检验拖动。试跑时 CWM 对竖直方向的推几乎不动 A。
- **方向**：B 的运动方向与推的方向的余弦。“顺着 A 的方向被拖走”记为合并；“只在正推时动”记为推开。
- **GF 时间**：B 开始动的帧，减去 A 开始动的帧；在 CH 条件下与仿真中 A 到达 B 的时间对照。
- **操纵检查**：GF 的 A 必须动，且方向余弦 ≥ 0.7，否则这个视频不参与 B 的统计，但要报告比例。CWM 的 A 由硬约束保证。
- **人工基线**（强烈建议）：组里 3 人看每张首帧，回答“A 向右推时，B 会被撞到吗？”。
  - 某条件人工正确率 < 90%，说明单帧里的深度线索不足，不能用这个条件判定模型对错。
  - 这是最重要的有效性检查：如果人也分不清前后，模型失败就不算错误。
- **GF 遮挡是否正确**（定性）：A 从 B 前面或后面经过时，遮挡顺序对不对。2 人独立标注关键帧。

## 8. 统计与判据（预先写定，不看结果再改）
- 每个条件、每个模型都报告 P(B 动) 和 Wilson 95% 区间。以布局为单位配对，用 McNemar 精确检验。主要对比：

  | 要检验的效应 | 比较 |
  |---|---|
  | 3D | S0 vs B15、F15（2D 相同，3D 不同） |
  | 2D | B40 vs FAR（3D 都不接触，只差 2D 是否相邻） |
  | 前后 | B15 vs F15 |
  | 深度差 | B15 vs B40 |
  | 遮挡 | O40 vs B40 |
  | 外观 | 同一条件下多米诺 vs 花瓶 |

- **2D 依赖指数**：R = [P(B 动 | B15/B40/F15/F25) − P(B 动 | FAR)] / [P(B 动 | S0) − P(B 动 | FAR)]，按布局做 bootstrap 求区间。R ≈ 1 表示完全按 2D，R ≈ 0 表示完全按 3D。
- **有效性**（不满足就不解读主结果）：
  - 对照组对 B 的误报为 0；
  - FAR 中 P(B 动) ≤ 10%；
  - 仿真真值与条件定义一致 ≥ 95%；
  - 人工正确率 ≥ 90%；
  - GF 有效视频 ≥ 80%。
- **H2D 成立**：R 区间下限 ≥ 0.5，且 B15/F15 与 S0 的差异不显著。
- **H3D 成立**：R 区间上限 ≤ 0.2，且 S0 的 P(B 动) ≥ 0.5。
- 介于两者之间就是“部分依赖”，按深度差、前后、遮挡逐项报告。
- **样本量**：第 1 轮每个对比只有 3 对（3 个位置），只能看方向。若 R 落在 0.2–0.8，就上第 2 轮（每条件 12 对；12 对全部同向时，McNemar p ≈ 0.0005）。

## 9. 结果出来后的走向
| 结果 | 走向 |
|---|---|
| CWM 按 2D，GF 按 3D | 主结论：两类模型对深度的使用截然不同。接着做相机高度（深度线索强度）。 |
| 两者都按 2D | 两类模型都按画面邻接传播。这对 goal-force 规划是风险：A 包的场景是正上方相机，2D 和 3D 完全一致，掩盖了这个问题。接着做 2D/3D 冲突的规划场景。 |
| 两者都按 3D | 自然场景里的现象来自杂乱或特定构图，报告为负结果，转而检验干扰物数量。 |
| GF 有效视频 < 80% | GF 部分只做失败分析。 |

## 10. 分工与先后
1. **布局**（D，已完成）：`results/1203/layouts.json`。
2. **渲染 54 张、仿真真值**（D，本机，2026-12-03 完成）：用 B 的管线设置在本机渲染（`code/render_layouts.py`），环境在 `cwm_d/.venv_bpy`（Python 3.11 + bpy 5.0.1），`.blend` 从 Hugging Face 的 CausalCascade 数据集下载（仓库里的是 132 字节的 LFS 指针）。
3. **CWM**（D，本机，2026-12-03 完成，每个布局约 10 秒）：结论见 `results/1203/FINDINGS.md`，摘要见 §14。
4. **人工基线**：每人看 54 张，约 10 分钟。
5. **GF**：交给有 GPU 的人（C 跑过 35 个），先跑 54 个。
6. 第 1 轮结果决定是否扩展。

## 11. 风险
- **单帧深度歧义**：相机低，“后方”主要靠底部位置和大小来判断。用人工基线检查，必要时用高相机版本。
- **光流不可靠**：遮挡和去遮挡区域的光流不可靠，所以主指标只看 B 的远端区域，反推作为“被拖动”的干净检验。
- **外观因素混杂**：多米诺和花瓶的尺寸、轮廓都不同，“外观”因素的解释要谨慎。
- **GF 的力控制只在画面上**：GF 的力是画面上的箭头，3D 方向要它自己推断。我们只用水平推（3D 里沿 x），尽量减少这种歧义。

## 12. 可直接进报告的产出
- 图：条件示意（轮廓预览加真实渲染）、深度差曲线（−2.5、−1.5、0、+1.5、+4.0 m）、CWM 预测和 GF 关键帧。
- 表：每个条件、每个模型的 P(B 动)，以及 R 指数。
- 第 0 阶段的表可作为动机（附录）。

## 13. 复现
```bash
cd cwm_d
python -I depth2d/code/make_layouts.py --out depth2d/results/MMDD     # 相机拟合、54 个布局、预览
python -I code/make_rr_labels.py                                       # 重渲染首帧的框
R=$PWD; .venv/bin/python -I code/cwm_all35.py --data $R/data/causalcascade_inputs_rerender \
    --labels $R/data/causalcascade_inputs_rerender/object_frames_rr.csv --out $R/results/MMDD/all35_rerender
.venv/bin/python -I code/analyze_all35.py results/MMDD/all35_rerender
python -I depth2d/code/phase0_table.py --out depth2d/results/MMDD

# 渲染环境（一次性）：Python 3.11 + bpy 5.0.1；straight 场景的 .blend（sha256 20235c29…）
conda create --solver classic -y -p $PWD/.venv_bpy python=3.11
.venv_bpy/bin/python -m pip install "bpy==5.0.1" "numpy<2"
curl -L -o depth2d/data/causalcascade_blend/straight_domino_line.blend \
    https://huggingface.co/datasets/deepdeltalab/CausalCascade/resolve/main/source_scenes/blender/Domino_Series/straight_domino_line.blend

# v2 布局（真实相机）→ 渲染 + 掩码 + 深度 + 物理真值 → GF 输入与检查表 → CWM → 分析
R=$PWD
.venv_bpy/bin/python -I depth2d/code/dump_camera.py $R/depth2d/data/causalcascade_blend/straight_domino_line.blend $R/depth2d/results/MMDD/layouts_v2/camera_exact.json
python -I depth2d/code/make_layouts.py --camera-exact depth2d/results/MMDD/layouts_v2/camera_exact.json \
    --compare depth2d/results/MMDD/layouts.json --out depth2d/results/MMDD/layouts_v2
caffeinate -is .venv_bpy/bin/python -I depth2d/code/render_layouts.py --blend $R/depth2d/data/causalcascade_blend/straight_domino_line.blend \
    --layouts $R/depth2d/results/MMDD/layouts_v2/layouts.json --out $R/depth2d/results/MMDD/renders      # 约 70–90 s 一张
.venv/bin/python -I depth2d/code/collect_renders.py --renders depth2d/results/MMDD/renders
caffeinate -is .venv/bin/python -I depth2d/code/cwm_depth2d.py --renders $R/depth2d/results/MMDD/renders --out $R/depth2d/results/MMDD/cwm
.venv/bin/python -I depth2d/code/analyze_depth2d.py --cwm depth2d/results/MMDD/cwm --renders depth2d/results/MMDD/renders     # 预先写定的分析
.venv/bin/python -I depth2d/code/cwm_followup.py --cwm depth2d/results/MMDD/cwm --renders depth2d/results/MMDD/renders        # 事后补充分析
.venv/bin/python -I depth2d/code/examples_figure.py --cwm depth2d/results/MMDD/cwm --renders depth2d/results/MMDD/renders --a-x -1 --B domino
.venv/bin/python -I depth2d/code/color_masks.py --renders depth2d/results/MMDD/renders                                       # 给 GF 视频用的颜色分割
.venv/bin/python -I depth2d/code/depth_cues.py --renders depth2d/results/MMDD/renders                                        # 单帧深度线索
```
渲染和 CWM 不要同时跑：无风扇的 M4 上两者一起跑时，渲染从每张 72 s 变成 156 s。合盖用电池时系统会睡眠，任务会暂停。

## 14. 第 1 轮之后（2026-12-03 晚，CWM）
§0–§13 是看结果之前写的，没有改动。这里记录结果和对设计的修正。详见 `results/1203/FINDINGS.md`。

**结果**
- 按 §8 的判据，CWM 符合 H2D：反推（拖）R = 0.92（0.83–1.00），正推 R = 1.00；S0 与 B15、F15 没有不一致的对。
- 有效性没有全部满足，所以是暂定结论：推背景的对照有 1/54 误报；人工基线未做。
- 对应 §9 的走向：“CWM 按 2D”已经成立，GF 待定。

**发现的设计问题**（第 2 轮修正）
1. **2D 匹配**：“沿推的方向间隙为 0”不等于轮廓相接。推的方向向上倾斜约 2.8°，轮廓实际相距 2–18 px（832），前方条件更远。第 2 轮改为按轮廓最近距离匹配。
2. **O40 的 B 在 A 左侧**：求解器在 [x_gap0 − 2 m, x_gap0] 里找到的是 B 从 A 左边露出来的那个解，所以对 O40 正推是拖、反推是推。第 2 轮限定 B 在推的那一侧。
3. **正推的终点补丁会落在 B 上**：A 在 224 尺度约 10 px 宽，比 2 格位移窄，终点补丁盖到 B，等于在提示里规定了 A 在 B 前面。主读出改为反推。干净的正推需要更宽的 A，或者让终点补丁避开 B。
4. **背景对照补丁要离物体至少 3 格**：现在只要求不在物体外扩 1 格的范围内，终点停在 B 旁边一格时 B 会被推走。
5. **光流看不到重影**：同时报告 B 区域的像素变化，并以同一预测的背景变化作参照。
6. **垂直推不可用**：A 几乎不动（2/54、16/54）。

**第 2 轮的条件**（本机即可）：
- 按轮廓距离匹配的 B15、B40、F15、F25；
- 不同深度的 CH，检验“隔空推”是否按 2D；
- 同深度的距离扫描（0、8、17、34、51 px），量出分组半径。

## 15. 第 2 轮（CWM，预先写定，2026-12-03 晚，跑之前写）
**目的**：拆开第 1 轮留下的三个混淆，即 F25 的减弱、“隔空推”和分组半径。只跑 CWM，GF 和人工不跑。

**布局**（`code/make_layouts_r2.py`，相机和网格同 v2）：A 的 3 个位置 × 2 种 B × 14 个条件 = 84 张。
- 2D 关系改按两个投影轮廓之间的最近距离匹配（832 尺度，单位 px），不再按沿推的方向的间隙。
- B 一律在推的那一侧。

| 条件 | B 的深度 | 轮廓距离 |
|---|---|---|
| d0_3、B15_3、B40_3、F15_3、F25_3 | 同深度、后 1.5 m、后 4 m、前 1.5 m、前 2.5 m | 3 px |
| d0_55、B15_55、B40_55、F15_55、F25_55 | 同上 | 55 px（与第 1 轮 CH 相当） |
| B15_9、B15_17、B15_34 | 后 1.5 m | 9、17、34 px |
| O40p | 后 4 m，A 遮住 B 的 30%，B 在推的那一侧 | 重叠 |

**CWM**：同第 1 轮的 9 个条件，只改一处：背景补丁离两个物体至少 3 个补丁（`--bg-margin 3`）。

**读出**：
- 主读出：反推 2 格时 B 远端区域的二值读出（跟着动），另报耦合度和像素变化（见 `cwm/FOLLOWUP.md` 的定义）。
- “隔空推”：正推 1 格时的二值读出和耦合度。

**假设与判据**（每格 6 个单元，配对 = 同一 A 位置、同一 B 类型；二值用精确 McNemar，耦合度用精确 Wilcoxon 符号秩）：
1. **深度，轮廓距离相同（3 px）**：H2D 预测五种深度的拖动比例和耦合度都相同。主要比较 F25_3 vs B40_3、F25_3 vs d0_3。
   - F25_3 的耦合度中位数 ≥ 0.8，且与 B40_3 差异不显著：第 1 轮 F25 的减弱是 2D 距离造成的。
   - F25_3 的耦合度中位数 < 0.5，且 6 对同向（低于 B40_3）：B 在前方、深度差大时，深度确实起作用。
   - 介于两者之间：报告为部分作用。
2. **隔空推（55 px）**：正推 1 格时 B 跟着动的比例，五种深度相同则按 2D；只有 d0_55 动则按 3D。主要比较 d0_55 vs B40_55、d0_55 vs F15_55。
3. **分组半径（B15，3–55 px）**：报告反推耦合度中位数随轮廓距离的曲线，以及降到 0.5 以下的距离（线性插值）。描述性。
4. **O40p**：描述性，与 B40_3 对照。

**有效性**：
- 只放锚点、推背景时，B 误报为 0；
- A 在正推、反推时都动的比例 ≥ 95%；
- 不推时 A、B 静止 84/84。

**结果（2026-12-04）**：见 `results/1203/r2/cwm/RESULTS_R2.md` 和 `results/1203/FINDINGS.md` §9。有效性全部通过；判据 1 判为“第 1 轮 F25 的减弱是 2D 距离造成的”；判据 2 判为“介于两者之间”（隔空推在各深度都有，B 在前方时减弱）；分组半径约 50 px。
