# CWM depth2d: post-hoc supplementary analyses (defined after seeing the pre-specified analysis; reported separately)

Check of the colour segmentation on the 224 input crop: A IoU median 0.97 (minimum 0.94), B IoU median 0.96 (minimum 0.77).

## 1. Coupling: displacement of B's far region along the push direction ÷ displacement of A

1 = B moves rigidly with A; 0 = B does not move; negative = B moves against the push. Each cell is the median and range over 6 layouts (unmeasurable ones excluded).

| Condition | reverse 2-cell push (drag) | forward 2-cell push (push) | forward 1-cell push |
|---|---|---|---|
| S0 | 1.00 (0.95 to 1.10, n=6) | 0.97 (0.93 to 1.01, n=4) | 0.98 (0.87 to 1.04, n=6) |
| B15 | 0.98 (0.92 to 1.05, n=6) | 0.85 (0.76 to 0.87, n=3) | 0.97 (0.80 to 1.10, n=6) |
| B40 | 0.99 (0.86 to 1.03, n=6) | 0.98 (0.86 to 1.05, n=5) | 0.98 (0.89 to 1.14, n=6) |
| F15 | 0.95 (0.08 to 1.05, n=6) | 1.01 (0.88 to 1.03, n=6) | 0.89 (0.71 to 0.93, n=6) |
| F25 | 0.16 (0.01 to 1.07, n=6) | 0.94 (0.90 to 1.03, n=6) | 0.83 (0.76 to 0.93, n=6) |
| T0 | 0.99 (0.96 to 1.01, n=6) | — (unmeasurable) | 0.91 (0.88 to 1.01, n=3) |
| O40 | 0.94 (0.76 to 1.05, n=4) | 0.97 (0.54 to 1.03, n=6) | 0.92 (0.80 to 1.07, n=6) |
| CH | 0.00 (0.00 to 0.01, n=6) | 0.52 (-1.45 to 1.03, n=6) | 0.58 (0.47 to 0.79, n=6) |
| FAR | 0.00 (-0.00 to 0.01, n=6) | 0.00 (-0.02 to 0.01, n=6) | 0.01 (-0.02 to 0.06, n=6) |

## 2. Share of the push's end-point patch that lies on B (share of 64 pixels, median over 6 layouts; maximum)

The end-point patch is a copy of A's texture and tells CWM “A is visible here”. Where it lies on B's visible pixels, this is physically consistent only if B is behind A.

| Condition | forward 1-cell push | forward 2-cell push | forward 3-cell push | reverse 2-cell push |
|---|---|---|---|---|
| S0 | 0.29; 0.91 | 0.94; 1.00 | 0.61; 1.00 | 0.00; 0.00 |
| B15 | 0.49; 1.00 | 0.94; 1.00 | 0.32; 0.98 | 0.00; 0.00 |
| B40 | 0.43; 0.81 | 0.84; 0.98 | 0.02; 0.78 | 0.00; 0.00 |
| F15 | 0.12; 0.88 | 0.75; 1.00 | 0.82; 1.00 | 0.00; 0.00 |
| F25 | 0.01; 0.88 | 0.75; 1.00 | 0.84; 1.00 | 0.00; 0.00 |
| T0 | 0.88; 1.00 | 0.60; 1.00 | 0.00; 0.36 | 0.00; 0.00 |
| O40 | 0.00; 0.00 | 0.00; 0.00 | 0.00; 0.00 | 0.21; 0.95 |
| CH | 0.00; 0.00 | 0.00; 0.00 | 0.00; 0.00 | 0.00; 0.00 |
| FAR | 0.00; 0.00 | 0.00; 0.00 | 0.00; 0.00 | 0.00; 0.00 |

## 3. Fixing B (forward 2-cell push + 2 static patches on B's far end)

“Overlap” = A's full contour after a 2-cell translation ∩ B's visible mask, minus all prompt patches. Physically correct: in B15/B40/O40 A is on top (teal), in F15/F25 B is on top (purple). For the share of the end-point patch itself that lies on B, see section 2.

| Layout | Condition | A moved | Overlap px | Teal (A on top) | Purple (B on top) | End-point patch on B | Physically should be |
|---|---|---|---|---|---|---|---|
| a+1_domino_B15 | B15 | yes | 621 | 91% | 5% | 1.00 | A on top |
| a+1_domino_B40 | B40 | yes | 414 | 87% | 8% | 0.86 | A on top |
| a+1_domino_CH | CH | yes | 0 | — | — | 0.00 | — |
| a+1_domino_F15 | F15 | yes | 633 | 77% | 16% | 1.00 | B on top |
| a+1_domino_F25 | F25 | yes | 520 | 95% | 3% | 1.00 | B on top |
| a+1_domino_FAR | FAR | yes | 0 | — | — | 0.00 | — |
| a+1_domino_O40 | O40 | yes | 0 | — | — | 0.00 | A on top |
| a+1_domino_S0 | S0 | yes | 718 | 79% | 14% | 1.00 | — |
| a+1_vase_CH | CH | yes | 0 | — | — | 0.00 | — |
| a+1_vase_F15 | F15 | yes | 316 | 46% | 44% | 0.75 | B on top |
| a+1_vase_F25 | F25 | yes | 205 | 66% | 24% | 0.52 | B on top |
| a+1_vase_FAR | FAR | yes | 0 | — | — | 0.00 | — |
| a+1_vase_O40 | O40 | yes | 0 | — | — | 0.00 | A on top |
| a-1_domino_B40 | B40 | yes | 334 | 79% | 9% | 0.98 | A on top |
| a-1_domino_CH | CH | yes | 0 | — | — | 0.00 | — |
| a-1_domino_F15 | F15 | yes | 763 | 61% | 27% | 0.75 | B on top |
| a-1_domino_F25 | F25 | yes | 665 | 94% | 2% | 0.75 | B on top |
| a-1_domino_FAR | FAR | yes | 0 | — | — | 0.00 | — |
| a-1_domino_O40 | O40 | yes | 0 | — | — | 0.00 | A on top |
| a-1_vase_CH | CH | yes | 0 | — | — | 0.00 | — |
| a-1_vase_F15 | F15 | yes | 457 | 41% | 43% | 0.12 | B on top |
| a-1_vase_F25 | F25 | yes | 330 | 11% | 78% | 0.00 | B on top |
| a-1_vase_FAR | FAR | yes | 0 | — | — | 0.00 | — |
| a-1_vase_O40 | O40 | yes | 0 | — | — | 0.00 | A on top |
| a-3_domino_B15 | B15 | no | 228 | 51% | 27% | 0.25 | A on top |
| a-3_domino_B40 | B40 | no | 101 | 25% | 58% | 0.00 | A on top |
| a-3_domino_CH | CH | yes | 0 | — | — | 0.00 | — |
| a-3_domino_F15 | F15 | no | 414 | 79% | 11% | 0.62 | B on top |
| a-3_domino_F25 | F25 | no | 446 | 69% | 21% | 0.75 | B on top |
| a-3_domino_FAR | FAR | yes | 0 | — | — | 0.00 | — |
| a-3_domino_O40 | O40 | yes | 0 | — | — | 0.00 | A on top |
| a-3_vase_CH | CH | yes | 0 | — | — | 0.00 | — |
| a-3_vase_F15 | F15 | no | 431 | 76% | 13% | 1.00 | B on top |
| a-3_vase_F25 | F25 | yes | 334 | 70% | 20% | 1.00 | B on top |
| a-3_vase_FAR | FAR | yes | 0 | — | — | 0.00 | — |
| a-3_vase_O40 | O40 | no | 0 | — | — | 0.00 | A on top |

- With B fixed, A no longer moves either: 6/36 (a-3_domino_B15, a-3_domino_B40, a-3_domino_F15, a-3_domino_F25, a-3_vase_F15, a-3_vase_O40).
- Among layouts where A moved and the overlap is ≥ 20 px, occlusion order drawn correctly: B behind 3/3, B in front 2/9.
- With B in front, only layouts whose end-point patch barely lies on B (≤ 15%) are clean tests (otherwise the prompt itself asks for A to be drawn on top of B): a-1_vase_F15 (end-point patch 12% on B; purple 43%, teal 41%); a-1_vase_F25 (end-point patch 0% on B; purple 78%, teal 11%).

## 4. CH and FAR: how much gap is left in the image after the push

Gap = contour distance at 832 scale minus A's displacement (1 cell = 17.1 px); in FAR, B lies opposite to the push direction, so only the reverse push brings A closer to it.

| Layout | Initial gap px | After 1-cell push | 1-cell coupling | After 2-cell push | 2-cell coupling | After 3-cell push | 3-cell coupling | reverse 2-cell push coupling |
|---|---|---|---|---|---|---|---|---|
| a+1_domino_CH | 44 | 27 | 0.66 | 10 | -1.45 | -8 | -0.53 | 0.00 |
| a+1_domino_FAR | -168 (opposite direction) | — | 0.01 | — | 0.01 | — | 0.01 | -0.00 (134 px left after the reverse push) |
| a+1_vase_CH | 43 | 25 | 0.68 | 8 | 0.92 | -9 | 0.68 | 0.00 |
| a+1_vase_FAR | -173 (opposite direction) | — | 0.00 | — | 0.00 | — | 0.00 | 0.00 (138 px left after the reverse push) |
| a-1_domino_CH | 58 | 41 | 0.47 | 23 | 0.87 | 6 | 1.02 | 0.00 |
| a-1_domino_FAR | -154 (opposite direction) | — | -0.02 | — | -0.02 | — | -0.00 | 0.01 (119 px left after the reverse push) |
| a-1_vase_CH | 53 | 36 | 0.79 | 19 | 1.03 | 2 | 1.06 | 0.00 |
| a-1_vase_FAR | -166 (opposite direction) | — | 0.05 | — | 0.01 | — | 0.00 | 0.00 (132 px left after the reverse push) |
| a-3_domino_CH | 74 | 56 | 0.48 | 39 | 0.18 | 22 | -0.75 | 0.01 |
| a-3_domino_FAR | -141 (opposite direction) | — | -0.01 | — | -0.00 | — | -0.00 | 0.01 (106 px left after the reverse push) |
| a-3_vase_CH | 65 | 48 | 0.49 | 31 | 0.18 | 14 | 0.02 | 0.00 |
| a-3_vase_FAR | -158 (opposite direction) | — | 0.06 | — | 0.01 | — | 0.00 | -0.00 (124 px left after the reverse push) |

## 5. False positives in the controls

- a-1_domino_FAR: the background patch moves from column 2 to column 4 (row 17); in the 224 crop B occupies pixel columns 47–56 (patch columns 5–7), i.e. the background patch stops one cell to the left of B; B moves 16.1 px along the push direction (the background patch moves 16 px).

## 6. Pixel change in B's far region (“ghosts” that optical flow cannot see)

Mean |prediction − input| (0–1 scale). The baseline is the value for the same layout with only the anchors and no push: median over 54 layouts 0.011, maximum 0.020. It grows both when B is moved away as a whole and when B turns into a ghost; when B should physically stay still, it should be close to the baseline. The change in the background region of the same prediction (reverse 2-cell push) is only 0.006–0.007, so B's change is not a blur of the whole image. CWM outputs a conditional mean, so a ghost can be read as “the model is unsure whether B moves”.

| Condition | reverse 2-cell push (drag) | forward 2-cell push (push) | forward 1-cell push | Background push |
|---|---|---|---|---|
| S0 | 0.171 (0.144–0.178) | 0.135 (0.131–0.152) | 0.139 (0.117–0.180) | 0.022 (0.012–0.029) |
| B15 | 0.157 (0.111–0.169) | 0.134 (0.121–0.165) | 0.107 (0.084–0.140) | 0.021 (0.013–0.030) |
| B40 | 0.153 (0.124–0.184) | 0.188 (0.123–0.201) | 0.123 (0.093–0.195) | 0.031 (0.018–0.052) |
| F15 | 0.107 (0.063–0.137) | 0.138 (0.116–0.154) | 0.088 (0.057–0.117) | 0.012 (0.008–0.025) |
| F25 | 0.087 (0.045–0.129) | 0.135 (0.102–0.154) | 0.090 (0.052–0.105) | 0.012 (0.008–0.020) |
| T0 | 0.176 (0.162–0.210) | — | 0.194 (0.178–0.206) | 0.019 (0.012–0.027) |
| O40 | 0.187 (0.115–0.220) | 0.140 (0.107–0.211) | 0.131 (0.105–0.177) | 0.044 (0.022–0.065) |
| CH | 0.051 (0.018–0.102) | 0.128 (0.070–0.181) | 0.077 (0.065–0.109) | 0.014 (0.009–0.020) |
| FAR | 0.018 (0.016–0.062) | 0.037 (0.021–0.051) | 0.035 (0.016–0.046) | 0.027 (0.019–0.147) |

## 7. Actual distance between the visible contours of A and B (832 px)

The main conditions are matched on “gap along the push direction = 0”; the push direction tilts upwards by about 2.8° in the image, so the contours themselves can be a few pixels apart, and further apart when B is in front (larger and lower). Multiply by 0.47 for the 224 scale; one CWM patch = 17.1 px (832).

| Condition | Minimum contour distance px (6 layouts) | Reverse-push coupling (same order) | Side of the push B is on |
|---|---|---|---|
| S0 | 4, 4, 7, 7, 9, 10 | 1.04, 1.10, 0.97, 0.95, 1.00, 1.01 | push side |
| B15 | 3, 4, 5, 6, 7, 7 | 1.05, 1.01, 0.96, 0.92, 1.01, 0.95 | push side |
| B40 | 2, 3, 4, 4, 5, 6 | 1.00, 1.03, 1.00, 0.98, 0.97, 0.86 | push side |
| F15 | 4, 8, 8, 11, 11, 14 | 1.00, 0.85, 1.05, 0.94, 0.95, 0.08 | push side |
| F25 | 5, 9, 12, 12, 15, 18 | 1.04, 0.01, 0.24, 1.07, 0.03, 0.07 | push side |
| T0 | 1, 1, 1, 1, 1, 1 | 1.01, 1.01, 0.96, 0.99, 1.00, 0.97 | push side |
| O40 | 1, 1, 1, 1, 1, 1 | 0.99, —, 1.05, —, 0.89, 0.76 | opposite side |
| CH | 50, 51, 60, 64, 69, 77 | 0.00, 0.00, 0.00, 0.00, 0.00, 0.01 | push side |
| FAR | 102, 103, 103, 104, 106, 109 | -0.00, 0.01, 0.00, 0.00, 0.01, -0.00 | opposite side |
