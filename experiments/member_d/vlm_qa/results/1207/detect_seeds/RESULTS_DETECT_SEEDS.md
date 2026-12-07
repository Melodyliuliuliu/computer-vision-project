# DESIGN §19 results: the detection pipeline with 5 sampling seeds (checklist P1-3)

Computed with the pre-registered metrics of `vlm_qa/DESIGN.md` §19 by `vlm_qa/code/detect_seeds.py analyze`; per-item data in `detect_seeds_rows.csv`.

## 0. Validity

- Qwen3.5-4B: 5/5 seeds have outputs; items per seed: 1207 52, 1208 52, 1209 52, 1210 52, 1211 52.
  - outputs with no parsed box: 0; outputs identical to the greedy output word for word: 0/260.
- Qwen3.5-0.8B: 5/5 seeds have outputs; items per seed: 1207 52, 1208 52, 1209 52, 1210 52, 1211 52.
  - outputs with no parsed box: 0; outputs identical to the greedy output word for word: 0/260.

## 1. Per seed

| Model | Seed | blocked: chooses alternate | blocked execution T=20° | T=30° | T=45° | other three variants: keeps original | other three: execution T=30° | Relation extraction | Blocked rows | Clear rows wrong | Obstacle label (blocked / irrelevant) | All three balls named right | Median box error (px) | M2 rule | M1 rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | greedy (§15–§17) | 13/13 | 13/13 | 13/13 | 13/13 | 39/39 | 39/39 | 104/104 | 13/13 | 0/91 | 13/13 / 13/13 | 52/52 | 0.96 | the modular baseline achieves Effect and Preserve together | VLM boxes + the corridor rule can replace the oracle relations (on A's scenes) |
| Qwen3.5-4B | 1207 | 13/13 | 11/13 | 13/13 | 13/13 | 39/39 | 39/39 | 104/104 | 13/13 | 0/91 | 13/13 / 13/13 | 52/52 | 1.15 | the modular baseline achieves Effect and Preserve together | VLM boxes + the corridor rule can replace the oracle relations (on A's scenes) |
| Qwen3.5-4B | 1208 | 13/13 | 11/13 | 13/13 | 13/13 | 39/39 | 39/39 | 104/104 | 13/13 | 0/91 | 13/13 / 13/13 | 52/52 | 1.29 | the modular baseline achieves Effect and Preserve together | VLM boxes + the corridor rule can replace the oracle relations (on A's scenes) |
| Qwen3.5-4B | 1209 | 13/13 | 10/13 | 13/13 | 13/13 | 39/39 | 39/39 | 104/104 | 13/13 | 0/91 | 13/13 / 13/13 | 52/52 | 1.18 | the modular baseline achieves Effect and Preserve together | VLM boxes + the corridor rule can replace the oracle relations (on A's scenes) |
| Qwen3.5-4B | 1210 | 13/13 | 12/13 | 13/13 | 13/13 | 39/39 | 39/39 | 104/104 | 13/13 | 0/91 | 13/13 / 13/13 | 52/52 | 1.23 | the modular baseline achieves Effect and Preserve together | VLM boxes + the corridor rule can replace the oracle relations (on A's scenes) |
| Qwen3.5-4B | 1211 | 13/13 | 10/13 | 13/13 | 13/13 | 39/39 | 39/39 | 104/104 | 13/13 | 0/91 | 13/13 / 13/13 | 52/52 | 1.15 | the modular baseline achieves Effect and Preserve together | VLM boxes + the corridor rule can replace the oracle relations (on A's scenes) |
| Qwen3.5-0.8B | greedy (§15–§17) | 13/13 | 11/13 | 12/13 | 12/13 | 39/39 | 38/39 | 89/104 | 12/13 | 14/91 | 13/13 / 13/13 | 41/52 | 1.98 | the modular baseline achieves Effect and Preserve together | cannot replace |
| Qwen3.5-0.8B | 1207 | 13/13 | 13/13 | 13/13 | 13/13 | 39/39 | 37/39 | 100/104 | 13/13 | 4/91 | 13/13 / 13/13 | 47/52 | 2.62 | the modular baseline achieves Effect and Preserve together | partial |
| Qwen3.5-0.8B | 1208 | 11/13 | 11/13 | 11/13 | 11/13 | 39/39 | 35/39 | 92/104 | 13/13 | 12/91 | 13/13 / 13/13 | 42/52 | 2.4 | partial | cannot replace |
| Qwen3.5-0.8B | 1209 | 13/13 | 12/13 | 13/13 | 13/13 | 39/39 | 37/39 | 94/104 | 13/13 | 10/91 | 13/13 / 12/13 | 44/52 | 2.45 | the modular baseline achieves Effect and Preserve together | cannot replace |
| Qwen3.5-0.8B | 1210 | 13/13 | 13/13 | 13/13 | 13/13 | 39/39 | 34/39 | 98/104 | 13/13 | 6/91 | 13/13 / 13/13 | 45/52 | 2.6 | the modular baseline achieves Effect and Preserve together | partial |
| Qwen3.5-0.8B | 1211 | 12/13 | 11/13 | 12/13 | 12/13 | 38/39 | 35/39 | 95/104 | 12/13 | 8/91 | 12/13 / 12/13 | 44/52 | 2.83 | the modular baseline achieves Effect and Preserve together | partial |

## 2. Five seeds pooled

Wilson intervals treat every run as an independent sample; each family appears 5 times, so the intervals are too narrow and only indicative.

| Model | Metric | Pooled | Proportion (Wilson 95%) | Range over seeds |
|---|---|---|---|---|
| Qwen3.5-4B | blocked execution (T=30°) | 65/65 | 100% (94–100) | 13–13 |
| Qwen3.5-4B | blocked: chooses alternate | 65/65 | 100% (94–100) | 13–13 |
| Qwen3.5-4B | other three variants: keeps original (Preserve) | 195/195 | 100% (98–100) | 39–39 |
| Qwen3.5-4B | other three: execution (T=30°) | 195/195 | 100% (98–100) | 39–39 |
| Qwen3.5-4B | relation extraction (per row) | 520/520 | 100% (99–100) | 104–104 |
| Qwen3.5-4B | blocked: obstacle label right | 65/65 | 100% (94–100) | 13–13 |
| Qwen3.5-0.8B | blocked execution (T=30°) | 62/65 | 95% (87–98) | 11–13 |
| Qwen3.5-0.8B | blocked: chooses alternate | 62/65 | 95% (87–98) | 11–13 |
| Qwen3.5-0.8B | other three variants: keeps original (Preserve) | 194/195 | 99% (97–100) | 38–39 |
| Qwen3.5-0.8B | other three: execution (T=30°) | 178/195 | 91% (86–94) | 34–37 |
| Qwen3.5-0.8B | relation extraction (per row) | 479/520 | 92% (89–94) | 92–100 |
| Qwen3.5-0.8B | blocked: obstacle label right | 64/65 | 98% (92–100) | 12–13 |

**Pre-registered verdict (4B, blocked execution, T = 30°, five seeds pooled)**: 65/65 → **still robust under sampling: the greedy 13/13 is not a lucky single decode**.

The same thresholds applied to the 0.8B (secondary; greedy is 12/13): 62/65 → still robust under sampling: the greedy 13/13 is not a lucky single decode.

## 3. Stability by family

How many of the 5 seeds succeed, per family and variant.

### Qwen3.5-4B

| Variant | 5/5 | 4/5 | 3/5 | 2/5 | 1/5 | 0/5 | Families below 5/5 (successes; greedy outcome) |
|---|---|---|---|---|---|---|---|
| factual | 13 | 0 | 0 | 0 | 0 | 0 | none |
| blocked | 13 | 0 | 0 | 0 | 0 | 0 | none |
| irrelevant_blocker | 13 | 0 | 0 | 0 | 0 | 0 | none |
| visual_change | 13 | 0 | 0 | 0 | 0 | 0 | none |

### Qwen3.5-0.8B

| Variant | 5/5 | 4/5 | 3/5 | 2/5 | 1/5 | 0/5 | Families below 5/5 (successes; greedy outcome) |
|---|---|---|---|---|---|---|---|
| factual | 11 | 1 | 1 | 0 | 0 | 0 | scene_08 4/5; greedy succeeded; scene_09 3/5; greedy succeeded |
| blocked | 11 | 1 | 1 | 0 | 0 | 0 | scene_08 3/5; greedy succeeded; scene_08_ball 4/5; greedy succeeded |
| irrelevant_blocker | 12 | 1 | 0 | 0 | 0 | 0 | scene_07 4/5; greedy succeeded |
| visual_change | 5 | 5 | 2 | 0 | 1 | 0 | scene_02 3/5; greedy succeeded; scene_03 4/5; greedy succeeded; scene_04 4/5; greedy succeeded; scene_05 1/5; greedy succeeded; scene_06 4/5; greedy succeeded; scene_08 3/5; greedy succeeded; scene_08_ball 4/5; greedy failed; scene_10_ball 4/5; greedy succeeded |

## 4. Failure types (T = 30°)

- `label`: with the model's own boxes but oracle identities the push succeeds, so the failure comes from the labels;
- `box`: fails even with oracle identities (missing, inaccurate or extra boxes);
- `no_boxes`: no box parsed.

| Model | Variant | Failures | label | box | no_boxes | Wrong ball | Right ball, push missed |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | factual | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.5-4B | blocked | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.5-4B | irrelevant_blocker | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.5-4B | visual_change | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.5-0.8B | factual | 3 | 1 | 2 | 0 | 0 | 3 |
| Qwen3.5-0.8B | blocked | 3 | 0 | 3 | 0 | 3 | 0 |
| Qwen3.5-0.8B | irrelevant_blocker | 1 | 1 | 0 | 0 | 1 | 0 |
| Qwen3.5-0.8B | visual_change | 13 | 11 | 2 | 0 | 0 | 13 |

## 5. Paired with greedy by family (blocked execution, T = 30°)

- Qwen3.5-4B seed 1207: greedy succeeded and sampling failed in 0 families, the reverse in 0, exact McNemar p = 1.
- Qwen3.5-4B seed 1208: greedy succeeded and sampling failed in 0 families, the reverse in 0, exact McNemar p = 1.
- Qwen3.5-4B seed 1209: greedy succeeded and sampling failed in 0 families, the reverse in 0, exact McNemar p = 1.
- Qwen3.5-4B seed 1210: greedy succeeded and sampling failed in 0 families, the reverse in 0, exact McNemar p = 1.
- Qwen3.5-4B seed 1211: greedy succeeded and sampling failed in 0 families, the reverse in 0, exact McNemar p = 1.
- Qwen3.5-0.8B seed 1207: greedy succeeded and sampling failed in 0 families, the reverse in 1, exact McNemar p = 1.
- Qwen3.5-0.8B seed 1208: greedy succeeded and sampling failed in 2 families, the reverse in 1, exact McNemar p = 1.
- Qwen3.5-0.8B seed 1209: greedy succeeded and sampling failed in 0 families, the reverse in 1, exact McNemar p = 1.
- Qwen3.5-0.8B seed 1210: greedy succeeded and sampling failed in 0 families, the reverse in 1, exact McNemar p = 1.
- Qwen3.5-0.8B seed 1211: greedy succeeded and sampling failed in 1 families, the reverse in 1, exact McNemar p = 1.

## 6. Files

- `detect_seeds_rows.csv`: one row per model × seed × item (plan, score, label audit, relation extraction, boxes).
