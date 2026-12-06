# 在这些布局上跑 Goal Force

格式与 B `rerender/make_inputs.py` 的 `inputs_P1/` 相同（每个生成一张 832×480 PNG + 一个 CSV，力 30，coordy 从底部往上量）。

1. 把 `gf_inputs_P2/` 和 `gf_inputs_P1/` 复制到组仓库的 `experiments/goalforce_causalcascade/depth2d/` 下（列表里的路径按这个位置写，相对于 `goal-force/`）。
2. 在 `goal-force/` 目录里运行（种子默认 5）：

```bash
cd goal-force
# 优先级 1：P2 字幕（只描述场景），全部 54 个布局，决定性的条件排在前面
LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P2/priority1_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
# 优先级 2：P1 字幕（GF 训练字幕原文），S0、B15、F15、FAR 共 24 个，用来量化字幕的作用
LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P1/priority2_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
```

为什么主条件不用 P1：P1 写着 “A domino collides with another domino, causing a chain reaction.”，在 B 物理上撞不到的条件里，GF 让 B 动可能只是照字幕做。

`manifest.csv` 里每个生成都有条件、物理真值（B 会不会被撞、几秒被碰到）和画面上的 2D 关系；视频出来后按 DESIGN.md §7 读 B 远端区域的运动。
