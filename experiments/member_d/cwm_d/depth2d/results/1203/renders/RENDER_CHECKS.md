# Render checks (output of render_layouts.py)

- 54 layouts, all rendered. A and B both static without a push: 54/54.
- Ground truth of the 2-cell push translation (CWM's 150 ms) consistent with the condition definition: 54/54.
- Ground truth of the Bullet topple (whole 5 s run; moving = displacement > 5 cm or tilt > 5°) consistent with the condition definition: 50/54. Inconsistent layouts: a-3_vase_S0, a-3_vase_CH, a-1_vase_S0, a+1_vase_S0.
- The 2D gap is computed from the mask pixel centres along the push direction; “just touching” is about 0–1 px (the layout solver works on contours, error ≤ 0.1 px). |Gap| range per condition: S0 0.0–1.9; B15 0.3–1.2; B40 0.3–1.8; F15 0.1–1.3; F25 0.3–1.6; T0 4.0–26.2; O40 31.4–58.5; CH 42.6–73.6; FAR 140.6–172.6.

| Layout | Condition | B | 2D gap px (masks) | B occluded | B in front of A | Depth A / B m | Sim: B first touched s | Sim: B moves over the whole run | Sim: B max displacement m | 2-cell push can touch B | Consistent with the condition definition | Static without a push |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-3_domino_S0 | S0 | domino | 0.4 | 0% | — | 13.497 / 13.574 | 0.042 | moved | 1.325 | yes | yes | yes |
| a-3_domino_B15 | B15 | domino | 0.3 | 0% | — | 13.497 / 15.036 | None | static | 0.000 | no | yes | yes |
| a-3_domino_B40 | B40 | domino | 0.5 | 0% | — | 13.497 / 17.474 | None | static | 0.000 | no | yes | yes |
| a-3_domino_F15 | F15 | domino | 0.1 | 0% | — | 13.497 / 12.112 | None | static | 0.000 | no | yes | yes |
| a-3_domino_F25 | F25 | domino | 0.4 | 0% | — | 13.497 / 11.138 | None | static | 0.000 | no | yes | yes |
| a-3_domino_T0 | T0 | domino | -5.9 | 14% | no | 13.497 / 13.533 | 0.042 | moved | 2.894 | yes | yes | yes |
| a-3_domino_O40 | O40 | domino | -31.4 | 29% | no | 13.497 / 17.327 | None | static | 0.000 | no | yes | yes |
| a-3_domino_CH | CH | domino | 73.6 | 0% | — | 13.497 / 13.818 | 0.417 | moved | 1.412 | no | yes | yes |
| a-3_domino_FAR | FAR | domino | -140.6 | 0% | — | 13.497 / 16.959 | None | static | 0.000 | no | yes | yes |
| a-1_domino_S0 | S0 | domino | 0.7 | 0% | — | 14.028 / 14.144 | 0.125 | moved | 1.319 | yes | yes | yes |
| a-1_domino_B15 | B15 | domino | 1.0 | 0% | — | 14.028 / 15.659 | None | static | 0.000 | no | yes | yes |
| a-1_domino_B40 | B40 | domino | 0.7 | 0% | — | 14.028 / 18.182 | None | static | 0.000 | no | yes | yes |
| a-1_domino_F15 | F15 | domino | 1.0 | 0% | — | 14.028 / 12.629 | None | static | 0.000 | no | yes | yes |
| a-1_domino_F25 | F25 | domino | 0.7 | 0% | — | 14.028 / 11.619 | None | static | 0.000 | no | yes | yes |
| a-1_domino_T0 | T0 | domino | -17.3 | 39% | no | 14.028 / 14.016 | 0.042 | moved | 2.894 | yes | yes | yes |
| a-1_domino_O40 | O40 | domino | -44.4 | 26% | no | 14.028 / 18.015 | None | static | 0.000 | no | yes | yes |
| a-1_domino_CH | CH | domino | 57.7 | 0% | — | 14.028 / 14.342 | 0.417 | moved | 1.408 | no | yes | yes |
| a-1_domino_FAR | FAR | domino | -153.5 | 0% | — | 14.028 / 17.535 | None | static | 0.000 | no | yes | yes |
| a+1_domino_S0 | S0 | domino | 1.9 | 0% | — | 14.549 / 14.704 | 0.167 | moved | 1.310 | yes | yes | yes |
| a+1_domino_B15 | B15 | domino | 1.2 | 0% | — | 14.549 / 16.272 | None | static | 0.000 | no | yes | yes |
| a+1_domino_B40 | B40 | domino | 1.8 | 0% | — | 14.549 / 18.886 | None | static | 0.000 | no | yes | yes |
| a+1_domino_F15 | F15 | domino | 1.3 | 0% | — | 14.549 / 13.136 | None | static | 0.000 | no | yes | yes |
| a+1_domino_F25 | F25 | domino | 1.1 | 0% | — | 14.549 / 12.091 | None | static | 0.000 | no | yes | yes |
| a+1_domino_T0 | T0 | domino | -26.2 | 53% | no | 14.549 / 14.5 | 0.042 | moved | 2.897 | yes | yes | yes |
| a+1_domino_O40 | O40 | domino | -54.3 | 27% | no | 14.549 / 18.755 | None | static | 0.000 | no | yes | yes |
| a+1_domino_CH | CH | domino | 43.9 | 0% | — | 14.549 / 14.863 | 0.417 | moved | 1.412 | no | yes | yes |
| a+1_domino_FAR | FAR | domino | -168.4 | 0% | — | 14.549 / 18.131 | None | static | 0.000 | no | yes | yes |
| a-3_vase_S0 | S0 | vase | 0.0 | 0% | — | 13.497 / 13.84 | 0.125 | static | 0.020 | yes | **no** | yes |
| a-3_vase_B15 | B15 | vase | 0.5 | 0% | — | 13.497 / 15.302 | None | static | 0.001 | no | yes | yes |
| a-3_vase_B40 | B40 | vase | 0.3 | 0% | — | 13.497 / 17.74 | None | static | 0.001 | no | yes | yes |
| a-3_vase_F15 | F15 | vase | 0.2 | 0% | — | 13.497 / 12.378 | None | static | 0.001 | no | yes | yes |
| a-3_vase_F25 | F25 | vase | 0.8 | 0% | — | 13.497 / 11.403 | None | static | 0.001 | no | yes | yes |
| a-3_vase_T0 | T0 | vase | -4.0 | 0% | no | 13.497 / 13.827 | 0.083 | moved | 1.233 | yes | yes | yes |
| a-3_vase_O40 | O40 | vase | -42.8 | 27% | no | 13.497 / 17.568 | None | static | 0.001 | no | yes | yes |
| a-3_vase_CH | CH | vase | 65.1 | 0% | — | 13.497 / 14.03 | 0.417 | static | 0.045 | no | **no** | yes |
| a-3_vase_FAR | FAR | vase | -157.9 | 0% | — | 13.497 / 17.174 | None | static | 0.001 | no | yes | yes |
| a-1_vase_S0 | S0 | vase | 0.3 | 0% | — | 14.028 / 14.349 | 0.167 | static | 0.020 | yes | **no** | yes |
| a-1_vase_B15 | B15 | vase | 0.7 | 0% | — | 14.028 / 15.864 | None | static | 0.001 | no | yes | yes |
| a-1_vase_B40 | B40 | vase | 0.5 | 0% | — | 14.028 / 18.389 | None | static | 0.001 | no | yes | yes |
| a-1_vase_F15 | F15 | vase | 0.6 | 0% | — | 14.028 / 12.833 | None | static | 0.001 | no | yes | yes |
| a-1_vase_F25 | F25 | vase | 0.3 | 0% | — | 14.028 / 11.823 | None | static | 0.001 | no | yes | yes |
| a-1_vase_T0 | T0 | vase | -11.7 | 5% | no | 14.028 / 14.309 | 0.083 | moved | 1.233 | yes | yes | yes |
| a-1_vase_O40 | O40 | vase | -51.6 | 26% | no | 14.028 / 18.174 | None | static | 0.001 | no | yes | yes |
| a-1_vase_CH | CH | vase | 53.4 | 0% | — | 14.028 / 14.515 | 0.417 | moved | 0.046 | no | yes | yes |
| a-1_vase_FAR | FAR | vase | -165.8 | 0% | — | 14.028 / 17.751 | None | static | 0.001 | no | yes | yes |
| a+1_vase_S0 | S0 | vase | 1.5 | 0% | — | 14.549 / 14.858 | 0.208 | static | 0.022 | yes | **no** | yes |
| a+1_vase_B15 | B15 | vase | 0.9 | 0% | — | 14.549 / 16.427 | None | static | 0.001 | no | yes | yes |
| a+1_vase_B40 | B40 | vase | 1.5 | 0% | — | 14.549 / 19.04 | None | static | 0.001 | no | yes | yes |
| a+1_vase_F15 | F15 | vase | 0.9 | 0% | — | 14.549 / 13.291 | None | static | 0.001 | no | yes | yes |
| a+1_vase_F25 | F25 | vase | 1.6 | 0% | — | 14.549 / 12.245 | None | static | 0.001 | no | yes | yes |
| a+1_vase_T0 | T0 | vase | -17.6 | 18% | no | 14.549 / 14.789 | 0.083 | moved | 1.234 | yes | yes | yes |
| a+1_vase_O40 | O40 | vase | -58.5 | 26% | no | 14.549 / 18.782 | None | static | 0.001 | no | yes | yes |
| a+1_vase_CH | CH | vase | 42.6 | 0% | — | 14.549 / 14.999 | 0.417 | moved | 0.046 | no | yes | yes |
| a+1_vase_FAR | FAR | vase | -172.6 | 0% | — | 14.549 / 18.325 | None | static | 0.001 | no | yes | yes |
