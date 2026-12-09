# ⚠️ 重新渲染（RE-RENDERED）：RQ4 配对场景，斜俯视版本

**这是 Member A 的 `experiments/rq4_paired_scenes` 重新渲染出来的版本，原包没有改动。**
原来的首帧是正交俯视相机拍的，灰色圆柱障碍物在画面里只是一个扁平的圆盘，看起来和球差不多。
这个版本只换了相机，场景内容一个都没动。

![对比](data/topdown_vs_oblique_scene_01.png)

（上排：原始俯视；下排：重新渲染的斜俯视。黑圈标的是新的 Goal Force 目标坐标。）

## 改了什么

| | 原始（`rq4_paired_scenes`） | 重新渲染（本目录） |
|---|---|---|
| 相机 | 正交，正上方 `(0,0,10)` 朝下 | 透视，俯角 45°，距桌面中心 9 个单位，焦距 38 mm（36 mm 传感器），从画面下方一侧看向 `(0,0,0)` |
| 桌面 | 8.32 × 4.8 | x、y 方向放大 4 倍，画面里看不到桌边（只影响视觉，桌面高度不变） |
| oracle 像素字段 | 俯视像素 | `center_px`、`center_norm`、`radius_px` 用新相机重新投影；原值保留在 `topdown_center_px`、`topdown_radius_px` |
| Goal Force CSV | 俯视下的目标坐标和角度 | `target_coordx/y` 和 `target_indirect_force_angle` 重新投影 |

画面里"上"仍然对应世界 +y（远离相机的方向），所以 13 个场景族的力方向投影后还是 0°、90°、180°。

## 没改的东西

所有物体的 3D 位置、大小、颜色、材质、灯光、刚体设置都没改。`relations`（`path_clear` / `blocked_by`）、`expected_initiator`、力的大小、caption、split 也都和原包一致。`validate_oblique.py` 会逐项检查这些字段。

## 文件

```
scripts/rerender_oblique.py        打开原始 .blend（只读）→ 换相机 → 渲染 → 重投影 oracle/CSV
scripts/make_goalforce_inputs.py   从原包原样复制，生成本目录的 gf_inputs/
scripts/validate_oblique.py        检查 + 生成 contact sheet 和对比图
data/scenes/<scene>/<variant>/     input_blender.png / input_blender.csv / oracle.json
data/blender/<scene>/<variant>.blend
data/manifest_blender.json
data/blender_contact_sheet_oblique.png    52 格总览
data/topdown_vs_oblique_scene_01.png      原始 vs 重新渲染
gf_inputs/                         和原包相同的格式（52 个 CSV + images/ + manifest.csv + all_csvs.txt）
```

重新生成（在 repo 根目录运行，需要 `bpy`，测试过 bpy 5.3.1；原包用的是 Blender 5.2.3）：

    pip install bpy
    python experiments/rq4_paired_scenes_oblique/scripts/rerender_oblique.py
    python experiments/rq4_paired_scenes_oblique/scripts/make_goalforce_inputs.py
    python experiments/rq4_paired_scenes_oblique/scripts/validate_oblique.py

## 已通过的检查（`validate_oblique.py`）

- 52 张 832×480 的 PNG 和 52 个 CSV；CSV 里的目标坐标、角度和 oracle 一致。
- 场景内容和原 oracle 一致（relations、expected_initiator、颜色分配、形状、力的大小、障碍物数量）。
- 同一场景族的 4 个变体里，目标像素、力方向、候选球像素完全相同。
- 每个投影出来的物体中心都在画面内，并且确实落在渲染出的物体上，而不是背景。
- contact sheet 已经人工看过：圆柱都能看出是立着的，没有物体互相遮挡。

## 用这个版本之前要注意

1. **和原始俯视的结果不能直接比较。** Part C 等已经跑出来的视频都是用俯视首帧生成的。
2. **下游代码默认的是俯视。** Part C 的 `evaluate.py` 和 `extract_relations.py` 假设物体在图像里是圆，用 oracle 的 `center_px`、`radius_px` 画圆盘来判断。透视下物体近大远小，圆柱是竖着的长方形轮廓，这些阈值需要重新检查。
3. **T2 prompt 里的方位词**（比如 "to the upper left of"）是从像素坐标算的，要用新的 oracle 重新生成。
4. `center_px` 是物体 3D 中心的投影。物体落在桌面上的那个点另存为 `ground_contact_px`。
5. 建议先做小规模 pilot（比如 scene_01–03 的 factual + blocked，T0），确认 Goal Force 在斜俯视下是否还把圆柱当成撞击者，再决定是否全部改用这个版本。

## 在 HPC 上跑 pilot（Goal Force 的 goal-force 模式）

默认跑 **scene_01 的 4 个变体，seed 11**。它的 caption 和 seed 都和 Part C 在俯视首帧上跑的 T0 一样，所以结果可以和 Part C 的 T0 一对一比较。

```bash
git clone -b rq4-paired-scenes-oblique-rerender https://github.com/Melodyliuliuliu/computer-vision-project
cd computer-vision-project/goal-force
# 第一次：按 goal-force/README.md 建 conda 环境，然后下载权重
python scripts/download_files/download_checkpoints.py      # -> checkpoints/goal_force/step-3000.safetensors
# 交互式跑：
bash ../experiments/rq4_paired_scenes_oblique/scripts/run_goalforce.sh
# 或者用 Slurm（先填好 pilot.sbatch 里标了 FILL 的几行）：
sbatch ../experiments/rq4_paired_scenes_oblique/scripts/pilot.sbatch
```

- 想换成冰球场景：`LIST=../experiments/rq4_paired_scenes_oblique/gf_inputs/pilot_scene_09_csvs.txt`
- 输出在 `goal-force/checkpoints/goal_force/step-3000-videos/`。每个 CSV 会生成一个 `.mp4`，外加一个画了 goal-force 箭头的 `-with-prompt.mp4`。**先看箭头是不是落在红球上、方向对不对**，这是检查重投影坐标最直接的办法。
- 一定要用 `git clone`，不要下载 zip 包。`gf_inputs/images/` 里是符号链接，zip 会把链接弄坏，脚本会提示 `Missing image`。
