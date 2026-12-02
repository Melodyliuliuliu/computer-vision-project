# 给 Member B 的推理与评测交接

## 输入

- `data/manifest_blender.json`：52 个 Blender 首帧与对应 Goal Force CSV 的总清单。
- `data/inference_jobs_for_B.csv`：每个输入配 4 个固定种子（11、23、37、51），共 208 个计划任务。种子可以在试点前统一更换，但同一场景族的四个变体必须使用完全相同的种子和采样设置。
- 每个 `input_blender.csv` 的 `image` 字段指向同目录的 `input_blender.png`，尺寸 832×480；直接力通道为 -1，目标力通道有效。
- `oracle.json` 记录初始关系和参考选择。不要把 `expected_initiator` 当作唯一合法视频标签。

## 最小端到端试验

先只跑 `scene_01` 的 factual、blocked、irrelevant_blocker、visual_change 四个 CSV，使用同一个种子。检查：

1. 输入图像和 CSV 能被官方 Goal Force 推理脚本读取，目标坐标在红色目标球中心，目标力方向正确。
2. 输出视频的首帧与输入图匹配，没有裁剪、翻转或坐标偏移。
3. 人工查看模型是否让目标自发运动、是否无视阻挡、是否能由另一候选物体发起接触。
4. 记录单个视频的 GPU 型号、显存、运行时间和输出路径。

如第一组失败，先排查输入坐标、力大小和文本提示；不要立即把所有 208 个任务送入队列。

## 评测所需约定

与 Member A 共同冻结视频级合法交互规则：未被阻挡的发起路径、接触先于目标运动、目标运动与 goal force 一致。明确角度容差、最小目标位移、追踪失败和多重碰撞的处理方式。参考发起者只用于场景设计审计；如果模型使用另一条确实合法的路径，也应计为成功。对自动追踪结果抽样人工核验并报告失败率。

## 划分

- `development`：7 个球体场景族，28 个输入。
- `layout_holdout`：3 个新布局的球体场景族，12 个输入。
- `object_holdout`：同 3 个新布局的冰球候选物体场景族，12 个输入。

报告布局迁移时比较 development 与 layout_holdout；分析物体形状影响时，在同一 `layout_group` 内比较 ball 与 puck。两组留出集共享几何布局，是有意的配对设计。
