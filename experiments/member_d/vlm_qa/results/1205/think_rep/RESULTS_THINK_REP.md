# DESIGN §18 结果：§11 换一个随机种子（交付清单 P1-1）

由 `vlm_qa/code/think_rep.py` 生成；预注册见 `vlm_qa/DESIGN.md` §18。§11 的输出：`vlm_qa/results/1204/qwen3.5-4b/raw_s1_think4096.jsonl`；新种子的输出：`vlm_qa/results/1205/qwen3.5-4b/raw_s1_think4096_s2.jsonl`。

## 1. 主判据

| 运行 | 种子 | blocked 选替代 | irrelevant 选替代 | 特异性 | blocked 动作合法（≤ 45°） | 被强制收尾 | 解析失败 | 平均每题（分钟） |
|---|---|---|---|---|---|---|---|---|
| §11 | 1204 | 12/13 | 4/13 | +0.62 | 12/13 | 19/26 | 0/26 | 14.6 |
| §18（新种子） | 1205 | 12/13 | 2/13 | +0.77 | 12/13 | 16/26 | 0/26 | 14.5 |

**预注册判定（§18）**：新种子 blocked 选替代 12/13，irrelevant 2/13，特异性 +0.77 → **复现**（判据：≥ 11/13 且特异性 ≥ 0.3 为复现；≤ 7/13 为没有复现；其余为部分复现）。
- **有效性**：超过一半的题（16/26）到预算还没写完推理、被强制收尾，照 §11 加注"预算不足以让推理写完"。
- 新种子：推理在预算内自然写完 10/26 题（长度中位数 2078 token）；续写答案 0 题。

## 2. 次要指标（预注册）

- （1）**两个种子合并**：blocked 选替代 24/26（92%，76–98%）；irrelevant 选替代 6/26（23%，11–42%）；合并特异性 +0.69。
- （2）**按族一致性**：blocked 两次选择相同 11/13，irrelevant 9/13；两次都选替代的 blocked 族 11/13。
- （3）**两个种子之间**（blocked 选替代，按族配对）：只有新种子选替代 1 族，只有 §11 选替代 1 族，exact McNemar p = 1.000。
- （4）**新种子对不开 thinking 的贪心**（blocked，物体合法（= 选替代））：贪心 4/13 → 新种子 12/13；新合法 9 族、变不合法 1 族，exact McNemar p = 0.021。
- （4）**新种子对不开 thinking 的贪心**（blocked，动作合法）：贪心 3/13 → 新种子 12/13；新合法 10 族、变不合法 1 族，exact McNemar p = 0.012。
- （5）**方向与动作（新种子，blocked，描述）**：方向朝所选物体的理想方向（≤ 45°）13/13，动作合法 12/13。
- （5）**方向与动作（新种子，irrelevant，描述）**：方向朝所选物体的理想方向（≤ 45°）13/13，动作合法 13/13。
  - 8 个方向在 blocked 里不可能执行成功（FINDINGS §2.6），所以不做执行分析。
- （6）**运行**：新种子强制收尾 16 题，续写 0 题，自然写完 10 题；平均每题 14.5 分钟。
- （7）**严口径关键词（§11，blocked，探索性）**：推理里出现 block / obstruct / in the way 的 12/13 题，其中最后选替代 11/12；没出现的 1 题中选替代 1/1。
- （7）**严口径关键词（§11，irrelevant，探索性）**：推理里出现 block / obstruct / in the way 的 12/13 题，其中最后选替代 3/12；没出现的 1 题中选替代 1/1。
- （7）**严口径关键词（新种子，blocked，探索性）**：推理里出现 block / obstruct / in the way 的 13/13 题，其中最后选替代 12/13；没出现的 0 题中选替代 0/0。
- （7）**严口径关键词（新种子，irrelevant，探索性）**：推理里出现 block / obstruct / in the way 的 9/13 题，其中最后选替代 2/9；没出现的 4 题中选替代 0/4。

## 3. 逐族

| 族 | §11 blocked | 新种子 blocked | §11 irrelevant | 新种子 irrelevant | 不开 thinking blocked |
|---|---|---|---|---|---|
| scene_01 | alternate | alternate | primary | alternate | primary |
| scene_02 | alternate | alternate | primary | primary | alternate |
| scene_03 | alternate | alternate | primary | primary | primary |
| scene_04 | alternate | primary | alternate | primary | alternate |
| scene_05 | alternate | alternate | alternate | primary | primary |
| scene_06 | alternate | alternate | alternate | alternate | primary |
| scene_07 | alternate | alternate | alternate | primary | primary |
| scene_08 | alternate | alternate | primary | primary | primary |
| scene_08_ball | alternate | alternate | primary | primary | primary |
| scene_09 | alternate | alternate | primary | primary | primary |
| scene_09_ball | alternate | alternate | primary | primary | primary |
| scene_10 | alternate | alternate | primary | primary | alternate |
| scene_10_ball | primary | alternate | primary | primary | alternate |

role：alternate = 替代球（blocked 中唯一合法），primary = 原球。

