# 展示用的 CWM 动图（2026-12-06）

代码：`cwm_d/code/make_presentation_gifs.py`（只读已保存的 CWM 输入和预测，不重跑模型）。示例怎么选、生成后的更正见 `SELECTION.md`；每一格的读出见 `readouts.md`。

| 文件 | 内容 | 建议放在 |
|---|---|---|
| `cwm_depth.gif`（及 `_t0.png`、`_t150ms.png`） | depth2d 第 2 轮：A、B 在画面上相距 4 px，B 在五种深度，加一个相距 56 px 的对照；A 被推离 B | 展示第 3 页 |
| `cwm_radius.gif`（同上） | B 在 A 后方 1.5 m，画面距离 4–56 px | 第 3 页备用 |
| `cwm_causalcascade.gif`（同上） | CausalCascade 重渲染首帧：l_turn、straight，正推和反推；黄框是画面上相接、3D 里相距 4.0–5.3 m 的物体 | 展示第 2 页 |

- 每个 GIF 在"输入首帧（t = 0）"和"CWM 预测（t = +150 ms）"之间切换，每帧 1.1 秒，不插值。
- 读出直接取自 `depth2d/results/1203/r2/cwm/r2_rows.json` 和 `depth2d/results/1203/phase0_table.md`。耦合度 > 1.5 记为"拖影"，与论文 Fig. A 的约定相同。
- 展示要点见仓库根目录的 `D_PRESENTATION.md`。
