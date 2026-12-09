## 1. Record stage vs probing's labels (same seed)

| generation | max abs(m - m_probing) |
|---|---|
| ball_drop_stack_collapse__move__edit_004_obj01__cf__rr | 0.219 |
| ball_drop_stack_collapse__mass__edit_010_obj1__factual__rr | 0.172 |
| ball_drop_stack_collapse__mass__edit_010_obj1__cf__rr | 0.081 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__factual__rr | 0.076 |
| ball_drop_stack_collapse__factual__rr | 0.058 |
| l_turn_domino_obstacle_course__mass__edit_007_obj1__cf__rr | 0.024 |
| straight_domino_line__factual__rr | 0.01 |
| straight_domino_line__move__edit_012_obj03__cf__rr | 0.008 |

Contrast m_S - m_T of the patched object, probing vs record:

| pair | object | direction | probing | record | |
|---|---|---|---|---|---|
| l_turn mass 007 | Domino_3 | mass__edit_007_obj1__cf -> mass__edit_007_obj1__factual | -0.102 | -0.103 | ok |
| l_turn mass 007 | Domino_3 | mass__edit_007_obj1__factual -> mass__edit_007_obj1__cf | +0.102 | +0.103 | ok |
| ball_drop mass 010 | Block_0_0 | mass__edit_010_obj1__cf -> mass__edit_010_obj1__factual | +0.153 | -0.093 | **flipped** |
| ball_drop mass 010 | Block_0_0 | mass__edit_010_obj1__factual -> mass__edit_010_obj1__cf | -0.153 | +0.093 | **flipped** |
| straight move 012 | Domino_Purple | factual -> move__edit_012_obj03__cf | +0.229 | +0.228 | ok |
| straight move 012 | Domino_Purple | move__edit_012_obj03__cf -> factual | -0.229 | -0.228 | ok |
| ball_drop move 004 | Block_2_0 | factual -> move__edit_004_obj01__cf | +0.345 | +0.256 | ok |
| ball_drop move 004 | Block_2_0 | move__edit_004_obj01__cf -> factual | -0.345 | -0.256 | ok |

Excluded (contrast flipped): ball_drop mass 010

## 2. Pair patching, T_video (0 = target, 1 = source), excluded pair removed

| dir                                                                   |   full |   rand0 |   rand1 |   speed |
|:----------------------------------------------------------------------|-------:|--------:|--------:|--------:|
| ball_drop move 004 | factual -> move edit_004_obj01 cf                |   0.44 |    0.15 |    0.13 |    0.14 |
| ball_drop move 004 | move edit_004_obj01 cf -> factual                |   0.63 |    0.28 |    0.21 |    0.17 |
| l_turn mass 007 | mass edit_007_obj1 cf -> mass edit_007_obj1 factual |   0.41 |   -0.07 |   -0.02 |   -0.05 |
| l_turn mass 007 | mass edit_007_obj1 factual -> mass edit_007_obj1 cf |   0.92 |    0.2  |    0.09 |    0.28 |
| straight move 012 | factual -> move edit_012_obj03 cf                 |   0.74 |   -0    |   -0    |   -0    |
| straight move 012 | move edit_012_obj03 cf -> factual                 |   0.28 |    0    |   -0.01 |    0.02 |

By mode:

| group   |   n |   T_video |   T_video_sd |   T_probe |
|:--------|----:|----------:|-------------:|----------:|
| full    |   6 |     0.569 |        0.238 |     1     |
| rand    |  12 |     0.079 |        0.112 |     0.004 |
| speed   |   6 |     0.093 |        0.124 |     1.001 |

Straight chain, every domino (full and speed):

| mode   | object            | patched   |   m_T |   m_S |   m_patched |   T_video | direction     |
|:-------|:------------------|:----------|------:|------:|------------:|----------:|:--------------|
| full   | Domino_Purple     | True      | 0.234 | 0.006 |       0.171 |     0.279 | cf -> factual |
| full   | Domino_Purple.001 | False     | 0.086 | 0.008 |       0.07  |     0.207 | cf -> factual |
| full   | Domino_Teal       | False     | 0.216 | 0.216 |       0.239 |   nan     | cf -> factual |
| full   | Domino_Wood1      | False     | 0.252 | 0.229 |       0.241 |   nan     | cf -> factual |
| full   | Domino_Wood2      | False     | 0.234 | 0.172 |       0.17  |     1.039 | cf -> factual |
| speed  | Domino_Purple     | True      | 0.234 | 0.006 |       0.23  |     0.018 | cf -> factual |
| speed  | Domino_Purple.001 | False     | 0.086 | 0.008 |       0.068 |     0.227 | cf -> factual |
| speed  | Domino_Teal       | False     | 0.216 | 0.216 |       0.217 |   nan     | cf -> factual |
| speed  | Domino_Wood1      | False     | 0.252 | 0.229 |       0.251 |   nan     | cf -> factual |
| speed  | Domino_Wood2      | False     | 0.234 | 0.172 |       0.227 |     0.115 | cf -> factual |
| full   | Domino_Purple     | True      | 0.006 | 0.234 |       0.176 |     0.744 | factual -> cf |
| full   | Domino_Purple.001 | False     | 0.008 | 0.086 |       0.073 |     0.833 | factual -> cf |
| full   | Domino_Teal       | False     | 0.216 | 0.216 |       0.209 |   nan     | factual -> cf |
| full   | Domino_Wood1      | False     | 0.229 | 0.252 |       0.221 |   nan     | factual -> cf |
| full   | Domino_Wood2      | False     | 0.172 | 0.234 |       0.177 |     0.087 | factual -> cf |
| speed  | Domino_Purple     | True      | 0.006 | 0.234 |       0.005 |    -0.003 | factual -> cf |
| speed  | Domino_Purple.001 | False     | 0.008 | 0.086 |       0.007 |    -0.016 | factual -> cf |
| speed  | Domino_Teal       | False     | 0.216 | 0.216 |       0.216 |   nan     | factual -> cf |
| speed  | Domino_Wood1      | False     | 0.229 | 0.252 |       0.23  |   nan     | factual -> cf |
| speed  | Domino_Wood2      | False     | 0.172 | 0.234 |       0.166 |    -0.094 | factual -> cf |

## 3. Steering: change of the steered object's speed, in label SDs

Intended shift for readout = alpha SDs (probe shift achieved exactly).

|                                                           |     1.0 |     2.0 |     4.0 |
|:----------------------------------------------------------|--------:|--------:|--------:|
| ('ball_drop_stack_collapse__factual__rr', 'random0')      |  0.0017 | -0.011  | -0.009  |
| ('ball_drop_stack_collapse__factual__rr', 'readout')      |  0.0017 |  0.0068 |  0.0157 |
| ('l_turn_domino_obstacle_course__factual__rr', 'random0') | -0.0142 | -0.0227 | -0.0716 |
| ('l_turn_domino_obstacle_course__factual__rr', 'readout') | -0.0176 |  0.0401 |  0.1807 |
| ('simple_platform_collapse__factual__rr', 'random0')      |  0.0073 |  0.005  | -0.0017 |
| ('simple_platform_collapse__factual__rr', 'readout')      |  0.0089 |  0.014  |  0.057  |
| ('straight_domino_line__factual__rr', 'random0')          |  0.0015 | -0.0007 |  0.0027 |
| ('straight_domino_line__factual__rr', 'readout')          |  0.0007 |  0.0003 |  0.0049 |

Largest realized fraction (readout, alpha 4): 0.045
