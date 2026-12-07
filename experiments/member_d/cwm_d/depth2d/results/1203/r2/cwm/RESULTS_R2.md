# depth2d round 2: CWM pre-specified analysis (DESIGN.md §15)

84 layouts; 6 units per cell (3 A positions × 2 kinds of B). Paired tests pair by unit; “—” means that B's far region has fewer than 20 pixels and cannot be measured.

## 1. Validity checks

- False positives on B with the anchor only: 0/84; false positives on B when pushing the background: 0/84 (criterion: both 0).
- A moves along: forward 2-cell push 100%, reverse 2-cell push 100% (criterion ≥ 95%).
- A and B static without a push: 84/84 (criterion: all).
- Conclusion: all passed.

## 2. Results per cell

| Condition | Contour distance px (masks) | Ground truth: touched within 150 ms | Ground truth: B moves over the whole Bullet run | B follows, reverse 2-cell push | Coupling, reverse push | B follows, forward 2-cell push | B follows, forward 1-cell push | Coupling, forward 1-cell push | Pixel change under reverse push ÷ no push |
|---|---|---|---|---|---|---|---|---|---|
| d0_3 | 4.00 (4.00…5.00) | 6/6 | 3/6 | 6/6 | 1.01 (0.97…1.09) | 3/3 | 6/6 | 0.95 (0.87…1.09) | 15.18 (11.22…19.96) |
| B15_3 | 4.00 (4.00…4.00) | 0/6 | 0/6 | 6/6 | 0.98 (0.93…1.08) | 3/3 | 6/6 | 0.95 (0.84…1.05) | 12.50 (11.26…14.65) |
| B40_3 | 4.00 (4.00…4.47) | 0/6 | 0/6 | 5/6 | 0.99 (0.04…1.05) | 5/5 | 6/6 | 0.95 (0.91…1.04) | 11.02 (8.80…12.62) |
| F15_3 | 4.06 (4.00…4.47) | 0/6 | 0/6 | 6/6 | 0.96 (0.78…1.03) | 6/6 | 6/6 | 0.93 (0.81…1.02) | 11.73 (6.43…13.22) |
| F25_3 | 4.06 (4.00…4.47) | 0/6 | 0/6 | 4/6 | 0.94 (0.01…1.89) | 6/6 | 6/6 | 0.91 (0.75…1.09) | 9.74 (7.10…15.20) |
| d0_55 | 56.00 (56.00…57.00) | 0/6 | 3/6 | 2/6 | 0.01 (0.00…0.30) | 4/6 | 6/6 | 0.64 (0.30…0.86) | 5.70 (4.12…9.17) |
| B15_55 | 56.00 (55.33…56.00) | 0/6 | 0/6 | 2/6 | 0.01 (0.00…3.71) | 3/6 | 6/6 | 0.66 (0.27…0.82) | 6.13 (5.13…9.29) |
| B40_55 | 56.00 (55.33…57.00) | 0/6 | 0/6 | 0/6 | 0.00 (0.00…0.01) | 4/6 | 6/6 | 0.45 (0.15…0.75) | 6.26 (3.34…8.34) |
| F15_55 | 56.11 (56.00…57.00) | 0/6 | 0/6 | 1/6 | 0.00 (0.00…3.78) | 3/6 | 4/6 | 0.42 (0.01…0.69) | 3.43 (1.65…7.12) |
| F25_55 | 56.11 (56.00…57.00) | 0/6 | 0/6 | 0/6 | 0.01 (0.00…0.07) | 3/6 | 3/6 | 0.18 (0.01…0.53) | 2.85 (1.40…5.24) |
| B15_9 | 10.00 (10.00…10.44) | 0/6 | 0/6 | 6/6 | 0.97 (0.94…1.12) | 6/6 | 6/6 | 0.99 (0.85…1.12) | 14.33 (9.02…15.67) |
| B15_17 | 18.00 (17.46…18.00) | 0/6 | 0/6 | 6/6 | 1.09 (0.84…2.44) | 6/6 | 6/6 | 0.91 (0.75…1.11) | 11.71 (10.99…16.17) |
| B15_34 | 35.00 (34.37…35.00) | 0/6 | 0/6 | 4/6 | 1.94 (-0.03…3.21) | 6/6 | 6/6 | 0.79 (0.71…0.89) | 10.27 (9.78…13.76) |
| O40p | 1.00 (1.00…1.00) | 0/6 | 0/6 | 6/6 | 1.01 (0.94…1.06) | 5/5 | 6/6 | 0.93 (0.84…1.00) | 11.80 (8.91…13.21) |

Median pixel change in the background region (reverse 2-cell push): 0.0062, a reference for “no change”.

## 3. Pre-specified comparisons

### 3.1 Does depth matter at equal contour distance (3 px)? (reverse 2-cell push)

- F25_3 vs B40_3: binary follow McNemar (only F25_3 follows : only B40_3 follows) = 0:1, 6 pairs, p = 1.000; median coupling 0.94 vs 0.99, pairs where F25_3 is lower 4/6, exact Wilcoxon p = 0.688.
- F25_3 vs d0_3: binary follow McNemar (only F25_3 follows : only d0_3 follows) = 0:2, 6 pairs, p = 0.500; median coupling 0.94 vs 1.01, pairs where F25_3 is lower 4/6, exact Wilcoxon p = 0.312.

**Verdict**: the weakening of F25 in round 1 was caused by the 2D distance (F25_3 median ≥ 0.8 and not significantly different from B40_3).

  - d0_3: dragged 6/6, coupling 1.01 (0.97…1.09)
  - B15_3: dragged 6/6, coupling 0.98 (0.93…1.08)
  - B40_3: dragged 5/6, coupling 0.99 (0.04…1.05)
  - F15_3: dragged 6/6, coupling 0.96 (0.78…1.03)
  - F25_3: dragged 4/6, coupling 0.94 (0.01…1.89)

### 3.2 Push at a distance (55 px, forward 1-cell push)

  - d0_55: B moves along 6/6, coupling 0.64 (0.30…0.86)
  - B15_55: B moves along 6/6, coupling 0.66 (0.27…0.82)
  - B40_55: B moves along 6/6, coupling 0.45 (0.15…0.75)
  - F15_55: B moves along 4/6, coupling 0.42 (0.01…0.69)
  - F25_55: B moves along 3/6, coupling 0.18 (0.01…0.53)
- d0_55 vs B40_55: McNemar 0:0, 6 pairs, p = 1.000.
- d0_55 vs F15_55: McNemar 2:0, 6 pairs, p = 0.500.

**Verdict**: in between (descriptive). (The quantification of “the same” and “only d0_55 moves” is given by this script: within ≤ 1 layout; d0_55 ≥ 4/6 and all others ≤ 1/6.)

### 3.3 Grouping radius (B15, coupling under the reverse 2-cell push as a function of contour distance, descriptive)

  - 3 px (B15_3): coupling 0.98 (0.93…1.08), dragged 6/6
  - 9 px (B15_9): coupling 0.97 (0.94…1.12), dragged 6/6
  - 17 px (B15_17): coupling 1.09 (0.84…2.44), dragged 6/6
  - 34 px (B15_34): coupling 1.94 (-0.03…3.21), dragged 4/6
  - 55 px (B15_55): coupling 0.01 (0.00…3.71), dragged 2/6

Contour distance at which the median falls below 0.5 (linear interpolation): 49.7 px (832 scale; one CWM patch = 17.1 px).

### 3.4 O40p (4 m behind, 30% occluded by A, on the pushed side; descriptive)

- Reverse 2-cell push: dragged 6/6, coupling 1.01 (0.94…1.06); forward 2-cell push 5/5. Control B40_3: dragged 5/6.

