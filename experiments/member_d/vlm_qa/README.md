# vlm_qa：VLM 问答补充实验（D，2026-12-04）

视频之外的补充实验。把视觉语言模型（VLM）当作只输出高层动作的规划器，在本地 Mac（MPS）上跑开源模型，不需要 GPU。

- **研究一**：在 A 的 52 个反事实场景上，原路径被挡时，VLM 会不会改选一个路径畅通的发起物体。这对应项目主问题。
- **研究二**：用 depth2d 的人工基线题，检验 VLM 会不会像 CWM 一样，把 2D 上挨着当成 3D 里接触。

预注册（假设、判据、统计方法）写在 [DESIGN.md](DESIGN.md)，在任何模型运行之前定稿。结论写在 [FINDINGS.md](FINDINGS.md)。

## 目录
| 路径 | 内容 |
|---|---|
| `code/make_items.py` | 由 A 的场景包和 depth2d 渲染生成题目（`items/s1_items.jsonl`、`items/s2_items.jsonl`，含真值） |
| `code/make_vp_items.py` | VP 分支（DESIGN §10）：在图上画出候选到目标的直线，生成 `items/vp_items.jsonl` 和 `items/vp_images/` |
| `code/download_models.py` | 按固定版本下载三个模型，并核对文件大小 |
| `code/run_vlm.py` | 推理：选项题读 next-token 概率，I-act 题用贪心解码；中断后可续跑 |
| `code/make_think_items.py` | 开 thinking 验证（DESIGN §11）：从研究一取 blocked 和 irrelevant 的 I-act 原题，按族交替，写 `items/think_items.jsonl`（26 题） |
| `code/act_choice_probs.py` | §11 的事后对照（未预注册）：不开 thinking 时读出 I-act 选两种颜色的 next-token 概率，用来检验"单靠采样能否解释开 thinking 后的选择"；输出 `results/1204/qwen3.5-4b/act_choice_probs_nothink.jsonl` |
| `code/make_fp_handoff.py` | 把 §11 中 4B 开 thinking 选出的动作写成 Goal Force 直接施力模式的输入 CSV（两组：方向由几何算好的 aimed、照原话的 compass），并做直线几何的执行检查；输出 `handoff_1204_fp/` |
| `code/action_precision.py` | 事后几何分析（不涉及模型输出）：A 的 52 个变体 × 2 个候选，扫描所有直线推法，算成功方向窗口的宽度、N 个方向一档时能否成功；输出 `results/1204/action_precision/`（FINDINGS §2.6） |
| `code/make_angle_items.py` | 数值角度版 I-act（DESIGN §12）：§11 的 26 张首帧，提示词最后一段换成数值角度，先 13 道 blocked、再 13 道 irrelevant；写 `items/angle_items.jsonl` |
| `code/analyze_angle.py` | §12 的预注册分析：执行成功（直线圆盘模型）、角度误差、与两个不开 thinking 的对照配对比较、探索性检查；输出 `results/1204/angle/RESULTS_ANGLE.md` 和 `angle_rows.csv` |
| `code/angle_posthoc.py` | §12 的事后分析（不在预注册之内，读过预注册结果后写）：与 §11 的选择配对、blocked 失败拆分、推理里点名物体的坐标按像素还是按 0–1000、推理摘录；输出 `results/1204/angle/POSTHOC.md`、`posthoc_rows.csv`、`posthoc_coords.csv`、`posthoc_excerpts.md`（FINDINGS §2.7） |
| `code/detect_posthoc.py` | §13 的事后诊断（读过结果后写）：每个框对应最近的真实物体、标签对不对；只把身份改正（用 oracle）时的规划成功数；输出 `results/1204/detect/POSTHOC_DETECT.md`、`posthoc_detect_rows.csv` |
| `code/fig_choice_vs_exec.py` | 汇总图：4B 各种规划方式（§2.3、§11、§12、§13，以及有 §14 结果时的 §14；加 `--vocab-rows` 时再加 §15 c4）在 13 个 blocked 族上的"选对"与"执行成功"；输出 `results/1204/blocked_choice_vs_exec.png`（到 §13 为止）、`results/1205/blocked_choice_vs_exec.png`（含 §14）和 `results/1205/blocked_choice_vs_exec_s15.png`（含 §15） |
| `code/detect_xmodel.py` | DESIGN §16：同样四个检测提示词（§13 列举物体、§14 中性、§15 o3、§15 c4，逐字复制）在 Qwen3.5-0.8B 上重跑。子命令 `smoke-items` / `smoke-check`（2 张不在测试集里的 factual 首帧，查格式和坐标约定）；`items` 写 `items/detect_xmodel_items.jsonl`（104 题）；`baseline` 算 4B 的参照数；`analyze` 输出 `results/1205/detect_xmodel/`（含 4B 的同样四个提示词，列 `model` 区分） |
| `code/fig_prompt_labels_xmodel.py` | §16 的两个模型对照图（四种提示词 × 四栏，4B 实心、0.8B 空心）；输出 `results/1205/detect_xmodel/prompt_labels_xmodel.png` |
| `code/fig_prompt_labels.py` | §13、§14、§15 五种检测提示词在 13 个 blocked 族上的对照（小多图）：障碍物有没有被叫成球的颜色、三颗球是否都叫任务原词、只认原词时的执行、用同义词表时的执行；输出 `results/1205/detect_vocab/prompt_labels.png` |
| `code/detect_rel.py` | DESIGN §17：检测管线补齐四种变体，并从检测框自动提取结构化关系（RQ3 的自动版）。子命令 `items` 写 `items/detect_rel_items_4b.jsonl`（52 题）和 `items/detect_rel_items_08b.jsonl`（78 题）；`baseline` 算写定前的数（不看标签的走廊规则在真实位置上与 A 的表 104/104 一致、平凡提取器、规划器上限、r17 与 r15 逐框一致）；`analyze` 输出 `results/1205/detect_rel/` |
| `code/run_detect_rel.sh` | §17 的运行队列：先 4B、后 0.8B，起止时间和退出码记在 `results/1205/queue_detect_rel.log` |
| `code/think_rep.py` | DESIGN §18（交付清单 P1-1）：§11 换随机种子的复现。按 §11 的口径给新种子评分，套 §18 的判据，并报两个种子合并、逐族一致性、种子间和对贪心的 McNemar；`--selftest` 把 §11 自己的输出当新种子，应逐项得到 §11 的数。输出 `results/1205/think_rep/` |
| `code/run_think_rep.sh` | §18 的运行脚本（4B，thinking，`--seed 1205`，其余同 §11），起止时间和退出码记在 `results/1205/queue_think_rep.log`；12-06 06:01 跑完，退出码 0，结果见 FINDINGS §2.13 |
| `code/detect_rel_selftest.py` | §17 提取器的阴性对照（代码自检，不是实验）：同一批输出上把所有框平移约 50 px（应全部变成 no_target），或删掉障碍物的框（blocked 行应全部变成 missed_block，畅通行不变） |
| `code/fig_precision.py` | 结论三的图：13 族配对的成功窗口（factual 原球 vs blocked 替代球）和离散方向的上限；输出 `results/1205/precision_windows.png`（数据来自 `results/1204/action_precision/precision_rows.csv`） |
| `code/detect_plan.py` | DESIGN §13：4B 只做检测（不开 thinking），几何由代码算。子命令 `items` 写 `items/detect_items.jsonl`；`oracle` 算两个规划器用 oracle 几何的上限；`analyze` 解析检测框、规划、按 oracle 几何评分，输出 `results/1204/detect/` |
| `code/detect_neutral.py` | DESIGN §14：§13 的检测提示词删掉物体列表（中性提示词），其余不变。子命令 `items` 写 `items/detect_neutral_items.jsonl`；`baseline` 按 §14 的标签规则（同义词表、灰色系算障碍物、忽略桌面和阴影）重评 §13 的输出；`analyze` 输出 `results/1205/detect_neutral/`（主指标、机制检查、标签审计、逐题） |
| `code/detect_neutral_posthoc.py` | §14 的事后诊断（读过结果后写）：每个真实物体被叫成什么（§13 对 §14）、4B 的颜色词是否忠于渲染颜色、同义词表的档位敏感性；输出 `results/1205/detect_neutral/POSTHOC_NEUTRAL.md`、`posthoc_neutral_balls.csv` |
| `code/detect_vocab.py` | DESIGN §15：不列举物体，在 §14 的中性提示词里插入一句颜色词说明，三组（c4 封闭 red/cyan/orange/gray；o4 开放同样四个词；o3 开放、不给 gray）。子命令 `items` 写 `items/detect_vocab_items.jsonl`（78 题）；`baseline` 按 r15（只认原词）和 r14 重评 §13、§14 的输出；`analyze` 输出 `results/1205/detect_vocab/`（主指标、机制检查、标签审计、每个物体被叫成什么、逐题） |
| `code/queue_runs.py` | 依次跑多个模型（MPS 上一次只放一个模型），在 `caffeinate -is` 下后台运行 |
| `code/analyze_vlm.py` | 预注册分析：表格、检验、`RESULTS.md` 和图 |
| `items/` | 研究一 572 题，研究二 690 题；第二轮 depth2d 的箭头图在 `items/depth2d_r2_images/` |
| `handoff_1204_fp/` | 给 GPU 组员的两段式基线交接：26 张首帧 × 2 组动作的 GF 输入 CSV、208 个任务的清单、逐题汇总和说明（见其中的 README） |
| `models/` | 模型权重（不进版本库），来源见 `models/MODELS.md` |
| `results/1204/<模型>/` | 每个模型的原始输出：`raw_s1.jsonl`、`raw_s2.jsonl`、`raw_vp.jsonl`、`run.log`、`run_meta.json`；4B 另有中止的 thinking 探索 `raw_s1_think.jsonl`（3 题，元数据 `run_meta_s1_think.json`）和 §11 验证 `raw_s1_think4096.jsonl`（元数据 `run_meta_s1_think4096.json`，日志 `run_s1_think4096.log`）；§12 的 `raw_s1_angle_nothink.jsonl`、`raw_s1_angle_direct.jsonl`、`raw_s1_angle_think4096.jsonl`；§13 的 `raw_s1_detect.jsonl`（各有对应的 `run_meta_*.json` 和日志） |
| `results/1205/` | §14：`qwen3.5-4b/raw_s1_detect_neutral.jsonl`（元数据 `run_meta_s1_detect_neutral.json`，日志 `run_s1_detect_neutral.log`）；`detect_neutral/`（结果）；`blocked_choice_vs_exec.png`（含 §14 的汇总图）；`queue_detect_neutral.log` 记录起止时间。§15：`qwen3.5-4b/raw_s1_detect_vocab.jsonl`（元数据 `run_meta_s1_detect_vocab.json`，日志 `run_s1_detect_vocab.log`）；`detect_vocab/`（结果和 `prompt_labels.png`）；`blocked_choice_vs_exec_s15.png`（含 §15 c4 的汇总图）；`queue_detect_vocab.log`。§16：`qwen3.5-0.8b/raw_s1_detect_xmodel.jsonl`（元数据 `run_meta_s1_detect_xmodel.json`，日志 `run_s1_detect_xmodel.log`）；`detect_xmodel/`（结果和 `prompt_labels_xmodel.png`）；`queue_detect_xmodel.log`。注意：`queue_think4096.log`、`queue_angle4096.log`、`queue_detect.log`（在 `results/1204/`）和 `queue_detect_neutral.log` 里的 "exit code" 行恒为 0，因为启动脚本里的 `$(date)` 覆盖了 `$?`。这四次运行是否完整以 raw 文件为准：都是 26 行，运行日志都以 "done, 26 new items" 结束。§15 起已改正。`queue_runs.py` 写的日志（`queue_qwen.log` 等）记录的是真实返回码。§18：`qwen3.5-4b/raw_s1_think4096_s2.jsonl`（元数据 `run_meta_s1_think4096_s2.json`，日志 `run_s1_think4096_s2.log`）；`think_rep/`（结果）；`queue_think_rep.log`。§17：`qwen3.5-4b/` 和 `qwen3.5-0.8b/` 下的 `raw_s1_detect_rel.jsonl`（元数据 `run_meta_s1_detect_rel.json`，日志 `run_s1_detect_rel.log`）；`detect_rel/`（结果）；`queue_detect_rel.log`。结论三的图 `precision_windows.png`。 |
| `results/smoke_1205_xmodel/` | §16 写定前的格式冒烟：Qwen3.5-0.8B 在 2 张 factual 首帧（不在测试集里）上跑 §13 和 o3 两个提示词，共 4 题 |
| `results/smoke_1204/`、`results/smoke_1204_prefill/`、`results/smoke_1204_think/` | 冒烟测试；第二个是 Gemma 预填格式的试验，已否决，见 FINDINGS §5；第三个检查 §11 的强制收尾（预算 48 token） |
| `results/1204/` | `RESULTS.md`、逐场景/逐布局 CSV、图（§11 的图是 `s1_think_vs_nothink.png`；§2.3/§11/§12/§13 的汇总图是 `blocked_choice_vs_exec.png`，由 `code/fig_choice_vs_exec.py` 画）；`angle/`（§12）、`detect/`（§13）；`queue_think4096.log`、`queue_angle4096.log`、`queue_detect.log` 记录各次运行的起止时间 |

## 复现（在 force-physics-research 目录下）
1. 生成题目：
   ```bash
   python -I vlm_qa/code/make_items.py --a-package A_scene_handoff_named --hb cwm_d/depth2d/results/1203/human_baseline --r2-renders cwm_d/depth2d/results/1203/r2/renders --out vlm_qa/items
   ```
2. 下载模型（约 21.4 GB）：
   ```bash
   python -I vlm_qa/code/download_models.py --out vlm_qa/models
   ```
3. 每个模型跑一遍（把 `<目录>` 和 `<名字>` 换成 `Qwen3.5-0.8B`/`qwen3.5-0.8b`、`Qwen3.5-4B`/`qwen3.5-4b`、`gemma-4-E2B-it`/`gemma-4-e2b`）：
   ```bash
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/<目录> --name <名字> --items vlm_qa/items/s1_items.jsonl vlm_qa/items/s2_items.jsonl --out vlm_qa/results/1204
   ```
4. VP 分支（先生成题目，再对每个模型跑 `--items vlm_qa/items/vp_items.jsonl`）：
   ```bash
   python -I vlm_qa/code/make_vp_items.py --a-package A_scene_handoff_named --items vlm_qa/items
   ```
5. 开 thinking 验证（DESIGN §11；4B，26 题，MacBook Air 上实际用了 6.4 小时）：
   ```bash
   python -I vlm_qa/code/make_think_items.py --items vlm_qa/items
   ```
   ```bash
   caffeinate -is python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/think_items.jsonl --out vlm_qa/results/1204 --thinking --think-budget 4096 --answer-budget 128 --sampling qwen-think --force-answer --tag s1_think4096
   ```
6. §11 的事后对照（约 2 分钟）：
   ```bash
   python -I vlm_qa/code/act_choice_probs.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/think_items.jsonl --results vlm_qa/results/1204
   ```
7. 两段式交接（Goal Force 直接施力模式的 CSV；输出目录必须是新的）：
   ```bash
   python -I vlm_qa/code/make_fp_handoff.py --a-package A_scene_handoff_named --items vlm_qa/items --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/handoff_1204_fp
   ```
8. 执行精度的几何分析（约 1 秒；输出目录必须是新的，或加 `--force` 覆盖，结果确定）：
   ```bash
   python -I vlm_qa/code/action_precision.py --a-package A_scene_handoff_named --items vlm_qa/items --out vlm_qa/results/1204/action_precision
   ```
9. 数值角度版 I-act（DESIGN §12；先跑两个不开 thinking 的对照，各几分钟；开 thinking 的 26 题约 6.5 小时）：
   ```bash
   python -I vlm_qa/code/make_angle_items.py --items vlm_qa/items
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/angle_items.jsonl --out vlm_qa/results/1204 --max-new-tokens 128 --tag s1_angle_nothink
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/angle_items.jsonl --out vlm_qa/results/1204 --max-new-tokens 128 --prefill '{"object": "' --parse-prefill --tag s1_angle_direct
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/angle_items.jsonl --out vlm_qa/results/1204 --thinking --think-budget 4096 --sampling qwen-think --force-answer --tag s1_angle_think4096
   python -I vlm_qa/code/analyze_angle.py --a-package A_scene_handoff_named --items vlm_qa/items --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/results/1204/angle
   ```
   冒烟测试（预算 48 token）的输出在 `results/smoke_1204_angle/`。§12 的事后分析（约 1 秒）：
   ```bash
   python -I vlm_qa/code/angle_posthoc.py --a-package A_scene_handoff_named --items vlm_qa/items --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/results/1204/angle
   ```
10. 4B 只做检测 + 代码算几何（DESIGN §13；26 题，不开 thinking）：
   ```bash
   python -I vlm_qa/code/detect_plan.py items
   python -I vlm_qa/code/detect_plan.py oracle
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/detect_items.jsonl --out vlm_qa/results/1204 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect
   python -I vlm_qa/code/detect_plan.py analyze
   python -I vlm_qa/code/detect_posthoc.py
   python -I vlm_qa/code/fig_choice_vs_exec.py --out vlm_qa/results/1204/blocked_choice_vs_exec.png
   ```
   `detect_posthoc.py` 是读过结果之后写的事后诊断（标签审计、"标签都对"时的上限，用了 oracle 身份），不在预注册之内。
11. 中性检测提示词（DESIGN §14；与 §13 只差提示词里的物体列表；26 题，约 10 分钟）：
   ```bash
   python -I vlm_qa/code/detect_neutral.py items
   python -I vlm_qa/code/detect_neutral.py baseline
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/detect_neutral_items.jsonl --out vlm_qa/results/1205 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_neutral
   python -I vlm_qa/code/detect_neutral.py analyze
   python -I vlm_qa/code/fig_choice_vs_exec.py --out vlm_qa/results/1205/blocked_choice_vs_exec.png
   ```
   `baseline` 只用 §13 已有的输出，按 §14 的标签规则重评，数字写在 DESIGN §14 里（运行之前）。
12. 颜色词提示词（DESIGN §15；不列举物体，三组提示词 × 26 张首帧 = 78 题，约 30 分钟）：
   ```bash
   python -I vlm_qa/code/detect_vocab.py items
   python -I vlm_qa/code/detect_vocab.py baseline
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b --items vlm_qa/items/detect_vocab_items.jsonl --out vlm_qa/results/1205 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_vocab
   python -I vlm_qa/code/detect_vocab.py analyze
   python -I vlm_qa/code/fig_prompt_labels.py
   python -I vlm_qa/code/fig_choice_vs_exec.py --vocab-rows vlm_qa/results/1205/detect_vocab/detect_vocab_rows.csv --vocab-audit vlm_qa/results/1205/detect_vocab/detect_vocab_audit.csv --out vlm_qa/results/1205/blocked_choice_vs_exec_s15.png
   ```
   `baseline` 只用 §13、§14 已有的输出，按 r15（只认原词）和 r14 重评，数字写在 DESIGN §15 里（运行之前）。
13. 第二个模型（DESIGN §16；Qwen3.5-0.8B 跑同样四个检测提示词，104 题，约 15 分钟）：
   ```bash
   python -I vlm_qa/code/detect_xmodel.py smoke-items
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-0.8B --name qwen3.5-0.8b --items vlm_qa/items/detect_xmodel_smoke_items.jsonl --out vlm_qa/results/smoke_1205_xmodel --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_xmodel_smoke
   python -I vlm_qa/code/detect_xmodel.py smoke-check
   python -I vlm_qa/code/detect_xmodel.py items
   python -I vlm_qa/code/detect_xmodel.py baseline
   python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-0.8B --name qwen3.5-0.8b --items vlm_qa/items/detect_xmodel_items.jsonl --out vlm_qa/results/1205 --max-new-tokens 400 --prefill '```json\n[' --parse-prefill --tag s1_detect_xmodel
   python -I vlm_qa/code/detect_xmodel.py analyze
   python -I vlm_qa/code/fig_prompt_labels_xmodel.py
   ```
   冒烟测试只用不在测试集里的图，写定 DESIGN §16 之前做；`baseline` 只用 4B 已有的输出。
14. 四种变体 + 自动提取关系（DESIGN §17；4B 52 题、0.8B 78 题，约 30 分钟）：
   ```bash
   python -I vlm_qa/code/detect_rel.py baseline
   python -I vlm_qa/code/detect_rel.py items
   bash vlm_qa/code/run_detect_rel.sh
   python -I vlm_qa/code/detect_rel.py analyze
   python -I vlm_qa/code/detect_rel_selftest.py --model 4b --arm o4
   python -I vlm_qa/code/fig_precision.py
   ```
   `baseline` 不用 §17 的任何输出；分析沿用 §15（4B）和 §16（0.8B）已有的 blocked、irrelevant 输出。
15. §11 换种子复现（DESIGN §18；26 题，约 6.5 小时，插电、不合盖）：
   ```bash
   python -I vlm_qa/code/think_rep.py --selftest
   nohup caffeinate -is bash vlm_qa/code/run_think_rep.sh &
   python -I vlm_qa/code/think_rep.py
   ```
16. 分析：
   ```bash
   python -I vlm_qa/code/analyze_vlm.py --results vlm_qa/results/1204 --items vlm_qa/items --cwm cwm_d/depth2d/results/1203/cwm cwm_d/depth2d/results/1203/r2/cwm
   ```

## 安全约定
下载的权重只当数据使用。加载时设 `local_files_only=True` 和 `trust_remote_code=False`，不下载也不执行仓库里的 `.py` 文件；Python 一律用 `-I` 运行。
