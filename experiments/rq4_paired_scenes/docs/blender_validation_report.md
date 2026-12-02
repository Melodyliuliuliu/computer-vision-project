# Member A 场景本地验证记录

日期：2026-11-08（Asia/Shanghai）  
Blender：5.2.3 LTS，Apple Silicon  
工作范围：10 个布局、13 个场景族 × 4 个变体，共 52 个 Blender 场景

## 已通过

| 检查 | 结果 | 执行方式 |
|---|---|---|
| 52 个首帧与 `.blend` 均生成 | 通过 | Blender 批量渲染；`prepare_blender_inputs.py` |
| 首帧尺寸和 Goal Force CSV 配对 | 通过 | `validate_blender_inputs.py`：52 个 832×480 PNG、52 个 CSV |
| 组内目标、物体位置与目标力不变 | 通过 | `validate_scenes.py` |
| 阻断变体只挡参考原走廊；替代走廊畅通 | 通过 | 2D 净空检查及 Blender 3D mesh ray cast |
| 无关障碍不挡两条参考走廊 | 通过 | 同上 |
| Blender 相机像素投影与 oracle 坐标吻合 | 通过 | `validate_blender_files.py` |
| 球、障碍、桌面的刚体类型及碰撞形状 | 通过 | `validate_blender_files.py` |
| 52 格渲染总览 | 已人工浏览 | `data/blender_contact_sheet.png` |
| 相同留出布局的球体／冰球配对 | 通过 | 三对布局、目标力和物体中心完全一致；仅候选物体形状不同 |
| 四变体场景示意图 | 已制作 | `data/a_four_variant_inputs.png`，只展示输入，不包含模型结果 |
| 交接压缩包完整性 | 通过 | `output/A_scene_handoff.zip`：232 个文件，压缩包 CRC 检查通过 |

## 尚不能声称通过

- Blender 刚体**动态**路径和目标力方向尚未用动画逐帧验证；现有 oracle 是初始状态的走廊关系。
- 同一球绕过障碍或反弹后接触目标，理论上仍可能合法。`expected_initiator` 只是参考选择；Member B 的视频级评分不得只按这个字段判定成功。
- Goal Force 权重和 NYU HPC 不在本地，模型输入兼容性与视频结果尚未测试。
- 冰球留出集只检验一种新候选物体形状；不能据此声称对任意类别都能泛化。
- Member A/Member B 的场景与指标签核、人工标注一致率尚未完成。

## 推荐交接

Member B 使用 `data/manifest_blender.json` 中的 CSV/PNG，并先用同一随机种子测试 `scene_01` 的四个变体。Member C 使用 `data/oracle_relations_for_C.csv`，只提取初始关系，不读取参考发起者字段作为提示内容。正式主表应在上述待完成事项落实后填入。
