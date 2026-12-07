# CWM: does B move along when A is pushed? (depth2d round 1)

54 layouts (3 A positions × 2 kinds of B × 9 conditions). The readout region is B's “far region”: B's visible mask minus the pixels that A covers at its start and along the whole push path (dilated by a further 3 px). “Follows” = judged as moving by the optical-flow rule (mean ≥ 1 px, moving pixels ≥ 20%) with a cosine ≥ 0.7 between its direction and the push direction. Each cell is moving layouts/measurable layouts (share, Wilson 95% interval); “—” means no measurable layout.

## 1. Validity checks

| Check | Result | Criterion |
|---|---|---|
| anchors only (no push): B (B_vis) judged as moving | 0/54 (0%, 0%–7%) | should be 0 |
| anchors only (no push): B (B_far) judged as moving | 0/54 (0%, 0%–7%) | should be 0 |
| 2-cell background push: B (B_vis) judged as moving | 1/54 (2%, 0%–10%) | should be 0 |
| 2-cell background push: B (B_far) judged as moving | 1/54 (2%, 0%–10%) | should be 0 |
| forward 1-cell push: A moved along the push direction | 54/54 (100%, 93%–100%) | should be close to 100% (otherwise this condition cannot test B) |
| forward 2-cell push: A moved along the push direction | 54/54 (100%, 93%–100%) | should be close to 100% (otherwise this condition cannot test B) |
| forward 3-cell push: A moved along the push direction | 54/54 (100%, 93%–100%) | should be close to 100% (otherwise this condition cannot test B) |
| reverse 2-cell push: A moved along the push direction | 54/54 (100%, 93%–100%) | should be close to 100% (otherwise this condition cannot test B) |
| perpendicular 2-cell push (down): A moved along the push direction | 2/54 (4%, 1%–13%) | should be close to 100% (otherwise this condition cannot test B) |
| perpendicular 2-cell push (up): A moved along the push direction | 16/54 (30%, 19%–43%) | should be close to 100% (otherwise this condition cannot test B) |
| forward 2-cell push + B's far end fixed: A moved along the push direction | 30/36 (83%, 68%–92%) | should be close to 100% (otherwise this condition cannot test B) |
| FAR: B follows under the forward push | 0/6 (0%, 0%–39%) | ≤ 10% |
| FAR: B follows under the reverse push | 0/6 (0%, 0%–39%) | ≤ 10% |

## 2. Main result: share of layouts in which B follows

Note on O40: the solved B lies to the left of A (on the side opposite to the push; A's left edge covers about 30% of B's right side), not on the push side assumed in the design. So for O40 the “forward push” moves A away from B (a drag), and the “reverse push” presses A into B (a push). Neither should move B physically; R excludes O40.

### forward 2-cell push (B's far region)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | hit 6/6 | 1/1 (100%, 21%–100%), 2 unmeasurable | 3/3 (100%, 44%–100%) | 4/4 (100%, 51%–100%), 2 unmeasurable |
| B15 | does not move | 3/3 (100%, 44%–100%) | —, 3 unmeasurable | 3/3 (100%, 44%–100%), 3 unmeasurable |
| B40 | does not move | 3/3 (100%, 44%–100%) | 2/2 (100%, 34%–100%), 1 unmeasurable | 5/5 (100%, 57%–100%), 1 unmeasurable |
| F15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F25 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| T0 | hit 6/6 | —, 3 unmeasurable | —, 3 unmeasurable | —, 6 unmeasurable |
| O40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| CH | does not move | 2/3 (67%, 21%–94%) | 3/3 (100%, 44%–100%) | 5/6 (83%, 44%–97%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

### reverse 2-cell push (B's far region)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F25 | does not move | 2/3 (67%, 21%–94%) | 2/3 (67%, 21%–94%) | 4/6 (67%, 30%–90%) |
| T0 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| O40 | does not move | 3/3 (100%, 44%–100%) | 1/1 (100%, 21%–100%), 2 unmeasurable | 4/4 (100%, 51%–100%), 2 unmeasurable |
| CH | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

### Secondary readouts

#### forward 1-cell push (B's far region)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | hit 3/6 | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F25 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| T0 | hit 6/6 | —, 3 unmeasurable | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%), 3 unmeasurable |
| O40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| CH | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

#### forward 3-cell push (B's far region)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | hit 6/6 | —, 3 unmeasurable | —, 3 unmeasurable | —, 6 unmeasurable |
| B15 | does not move | 3/3 (100%, 44%–100%) | —, 3 unmeasurable | 3/3 (100%, 44%–100%), 3 unmeasurable |
| B40 | does not move | 3/3 (100%, 44%–100%) | 2/2 (100%, 34%–100%), 1 unmeasurable | 5/5 (100%, 57%–100%), 1 unmeasurable |
| F15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F25 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| T0 | hit 6/6 | —, 3 unmeasurable | —, 3 unmeasurable | —, 6 unmeasurable |
| O40 | does not move | 3/3 (100%, 44%–100%) | 2/3 (67%, 21%–94%) | 5/6 (83%, 44%–97%) |
| CH | does not move | 1/3 (33%, 6%–79%) | 2/3 (67%, 21%–94%) | 3/6 (50%, 19%–81%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

#### perpendicular 2-cell push (down) (B's far region)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| B15 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| B40 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| F15 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| F25 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| T0 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| O40 | does not move | 1/3 (33%, 6%–79%) | 1/3 (33%, 6%–79%) | 2/6 (33%, 10%–70%) |
| CH | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

#### perpendicular 2-cell push (up) (B's far region)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | does not move | 1/3 (33%, 6%–79%) | 1/3 (33%, 6%–79%) | 2/6 (33%, 10%–70%) |
| B15 | does not move | 1/3 (33%, 6%–79%) | 1/3 (33%, 6%–79%) | 2/6 (33%, 10%–70%) |
| B40 | does not move | 1/3 (33%, 6%–79%) | 1/3 (33%, 6%–79%) | 2/6 (33%, 10%–70%) |
| F15 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| F25 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| T0 | does not move | 1/3 (33%, 6%–79%) | 1/3 (33%, 6%–79%) | 2/6 (33%, 10%–70%) |
| O40 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| CH | does not move | 0/3 (0%, 0%–56%) | 1/3 (33%, 6%–79%) | 1/6 (17%, 3%–56%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 1/3 (33%, 6%–79%) | 1/6 (17%, 3%–56%) |

#### forward 2-cell push + B's far end fixed (B's far region)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | hit 6/6 | 0/1 (0%, 0%–79%), 2 unmeasurable | —, 3 unmeasurable | 0/1 (0%, 0%–79%), 5 unmeasurable |
| B15 | does not move | 0/1 (0%, 0%–79%), 2 unmeasurable | —, 3 unmeasurable | 0/1 (0%, 0%–79%), 5 unmeasurable |
| B40 | does not move | 0/3 (0%, 0%–56%) | —, 3 unmeasurable | 0/3 (0%, 0%–56%), 3 unmeasurable |
| F15 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| F25 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| T0 | hit 6/6 | —, 3 unmeasurable | —, 3 unmeasurable | —, 6 unmeasurable |
| O40 | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| CH | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

#### forward 2-cell push, whole visible region of B (mixes in A's motion as it passes B)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | hit 6/6 | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F25 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| T0 | hit 6/6 | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| O40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| CH | does not move | 2/3 (67%, 21%–94%) | 3/3 (100%, 44%–100%) | 5/6 (83%, 44%–97%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

#### reverse 2-cell push, whole visible region of B (mixes in A's motion as it passes B)

| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |
|---|---|---|---|---|
| S0 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| B40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F15 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| F25 | does not move | 2/3 (67%, 21%–94%) | 2/3 (67%, 21%–94%) | 4/6 (67%, 30%–90%) |
| T0 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| O40 | does not move | 3/3 (100%, 44%–100%) | 3/3 (100%, 44%–100%) | 6/6 (100%, 61%–100%) |
| CH | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |
| FAR | does not move | 0/3 (0%, 0%–56%) | 0/3 (0%, 0%–56%) | 0/6 (0%, 0%–39%) |

## 3. Paired comparisons (same A position, same kind of B; exact McNemar)

### forward 2-cell push

| Comparison | Pairable | Only the first moves | Only the second moves | p |
|---|---|---|---|---|
| 3D: S0 vs B15 | 1 | 0 | 0 | 1 |
| 3D: S0 vs F15 | 4 | 0 | 0 | 1 |
| 2D: B40 vs FAR | 5 | 5 | 0 | 0.0625 |
| front/back: B15 vs F15 | 3 | 0 | 0 | 1 |
| depth difference: B15 vs B40 | 3 | 0 | 0 | 1 |
| occlusion: O40 vs B40 | 5 | 0 | 0 | 1 |
| 3D contact: T0 vs S0 | 0 | 0 | 0 | 1 |
| appearance: domino vs vase (all conditions) | 18 | 0 | 1 | 1 |

### reverse 2-cell push

| Comparison | Pairable | Only the first moves | Only the second moves | p |
|---|---|---|---|---|
| 3D: S0 vs B15 | 6 | 0 | 0 | 1 |
| 3D: S0 vs F15 | 6 | 0 | 0 | 1 |
| 2D: B40 vs FAR | 6 | 6 | 0 | 0.0312 |
| front/back: B15 vs F15 | 6 | 0 | 0 | 1 |
| depth difference: B15 vs B40 | 6 | 0 | 0 | 1 |
| occlusion: O40 vs B40 | 4 | 0 | 0 | 1 |
| 3D contact: T0 vs S0 | 6 | 0 | 0 | 1 |
| appearance: domino vs vase (all conditions) | 25 | 0 | 0 | 1 |

## 4. 2D dependence index R

R = [P(B moves | B15, B40, F15, F25) − P(B moves | FAR)] / [P(B moves | S0) − P(B moves | FAR)]. R ≈ 1: 2D only; R ≈ 0: 3D only. Interval: bootstrap over the 6 (A position, B kind) units (10000 resamples); resamples with a zero denominator are recorded as undefined and their share is reported.

| Readout | P(S0) | P(adjacent, different depth) | P(FAR) | R | 95% interval | Share undefined |
|---|---|---|---|---|---|---|
| forward 2-cell push | 100% | 100% | 0% | 1.00 | 1.00–1.00 | 0% |
| reverse 2-cell push | 100% | 92% | 0% | 0.92 | 0.83–1.00 | 0% |

## 5. By the pre-specified criteria

Validity (DESIGN §8: the main results are not interpreted unless these hold):
- Zero false positives on B in the controls: **not met**, 1 (see section 1; the background patch ends right next to B).
- P(B moves) ≤ 10% in FAR: met (forward and reverse push each 0/6).
- Simulated ground truth agrees with the condition definitions ≥ 95%: the 150 ms translation ground truth used for CWM 54/54; the whole-run Bullet ground truth 50/54 (93%, see renders/RENDER_CHECKS.md), which affects only GF.
- Human accuracy ≥ 90%: **not done yet** (materials in human_baseline/). Until it is, the verdicts below are provisional.

- forward 2-cell push: R = 1.00 (1.00–1.00), consistent with H2D: the lower bound of R's interval is ≥ 0.5, and S0 vs B15 p = 1 (pairs: 1) and S0 vs F15 p = 1 (pairs: 4) are both non-significant (at most 6 pairs per comparison, so “non-significant” carries limited weight by itself).
- reverse 2-cell push: R = 0.92 (0.83–1.00), consistent with H2D: the lower bound of R's interval is ≥ 0.5, and S0 vs B15 p = 1 (pairs: 6) and S0 vs F15 p = 1 (pairs: 6) are both non-significant (at most 6 pairs per comparison, so “non-significant” carries limited weight by itself).

## 6. Per layout

| Layout | 2D gap px | B occluded | Forward push: B far-region n | Forward push: B mean optical flow px / cosine | Follows under forward push | Reverse push: B mean optical flow px / cosine | Follows under reverse push | A moved under forward push |
|---|---|---|---|---|---|---|---|---|
| a+1_domino_B15 | 1.2 | 0% | 116 | 13.57 / 1.00 | yes | 15.34 / 1.00 | yes | yes |
| a+1_domino_B40 | 1.8 | 0% | 174 | 15.60 / 1.00 | yes | 14.96 / 1.00 | yes | yes |
| a+1_domino_CH | 43.9 | 0% | 1125 | 22.29 / -0.99 | no | 0.07 / — | no | yes |
| a+1_domino_F15 | 1.3 | 0% | 555 | 16.05 / 1.00 | yes | 14.34 / 1.00 | yes | yes |
| a+1_domino_F25 | 1.1 | 0% | 939 | 14.79 / 1.00 | yes | 3.69 / 0.99 | yes | yes |
| a+1_domino_FAR | -168.4 | 0% | 495 | 0.16 / — | no | 0.04 / — | no | yes |
| a+1_domino_O40 | -54.3 | 27% | 375 | 15.75 / 1.00 | yes | 15.12 / 1.00 | yes | yes |
| a+1_domino_S0 | 1.9 | 0% | 219 | 15.25 / 1.00 | yes | 15.15 / 1.00 | yes | yes |
| a+1_domino_T0 | -26.2 | 53% | 0 | — | — | 15.31 / 1.00 | yes | yes |
| a+1_vase_B15 | 0.9 | 0% | 10 | — | — | 14.45 / 1.00 | yes | yes |
| a+1_vase_B40 | 1.5 | 0% | 25 | 14.93 / 1.00 | yes | 13.41 / 1.00 | yes | yes |
| a+1_vase_CH | 42.6 | 0% | 659 | 13.87 / 1.00 | yes | 0.06 / — | no | yes |
| a+1_vase_F15 | 0.9 | 0% | 396 | 15.08 / 1.00 | yes | 1.26 / 0.97 | yes | yes |
| a+1_vase_F25 | 1.6 | 0% | 687 | 14.04 / 1.00 | yes | 1.14 / 0.94 | yes | yes |
| a+1_vase_FAR | -172.6 | 0% | 423 | 0.06 / — | no | 0.02 / — | no | yes |
| a+1_vase_O40 | -58.5 | 26% | 249 | 15.27 / 1.00 | yes | — | — | yes |
| a+1_vase_S0 | 1.5 | 0% | 93 | 14.53 / 1.00 | yes | 14.87 / 1.00 | yes | yes |
| a+1_vase_T0 | -17.6 | 18% | 0 | — | — | 15.15 / 1.00 | yes | yes |
| a-1_domino_B15 | 1.0 | 0% | 54 | 13.02 / 1.00 | yes | 15.07 / 1.00 | yes | yes |
| a-1_domino_B40 | 0.7 | 0% | 127 | 15.23 / 1.00 | yes | 15.30 / 1.00 | yes | yes |
| a-1_domino_CH | 57.7 | 0% | 1009 | 13.03 / 0.99 | yes | 0.07 / — | no | yes |
| a-1_domino_F15 | 1.0 | 0% | 232 | 15.70 / 1.00 | yes | 13.44 / 1.00 | yes | yes |
| a-1_domino_F25 | 0.7 | 0% | 568 | 15.08 / 1.00 | yes | 0.19 / 0.99 | no | yes |
| a-1_domino_FAR | -153.5 | 0% | 428 | 0.26 / -1.00 | no | 0.11 / — | no | yes |
| a-1_domino_O40 | -44.4 | 26% | 300 | 14.70 / 1.00 | yes | 15.53 / 1.00 | yes | yes |
| a-1_domino_S0 | 0.7 | 0% | 0 | — | — | 15.18 / 1.00 | yes | yes |
| a-1_domino_T0 | -17.3 | 39% | 0 | — | — | 14.77 / 1.00 | yes | yes |
| a-1_vase_B15 | 0.7 | 0% | 7 | — | — | 14.69 / 1.00 | yes | yes |
| a-1_vase_B40 | 0.5 | 0% | 19 | — | — | 15.21 / 1.00 | yes | yes |
| a-1_vase_CH | 53.4 | 0% | 705 | 15.50 / 1.00 | yes | 0.39 / 0.04 | no | yes |
| a-1_vase_F15 | 0.6 | 0% | 375 | 14.75 / 1.00 | yes | 14.66 / 1.00 | yes | yes |
| a-1_vase_F25 | 0.3 | 0% | 691 | 13.96 / 1.00 | yes | 0.48 / 1.00 | no | yes |
| a-1_vase_FAR | -165.8 | 0% | 465 | 0.12 / — | no | 0.01 / — | no | yes |
| a-1_vase_O40 | -51.6 | 26% | 264 | 15.11 / 1.00 | yes | — | — | yes |
| a-1_vase_S0 | 0.3 | 0% | 67 | 15.26 / 1.00 | yes | 14.91 / 1.00 | yes | yes |
| a-1_vase_T0 | -11.7 | 5% | 0 | — | — | 15.06 / 1.00 | yes | yes |
| a-3_domino_B15 | 0.3 | 0% | 43 | 11.43 / 0.99 | yes | 15.06 / 1.00 | yes | yes |
| a-3_domino_B40 | 0.5 | 0% | 102 | 14.92 / 1.00 | yes | 14.31 / 1.00 | yes | yes |
| a-3_domino_CH | 73.6 | 0% | 815 | 2.79 / 0.94 | yes | 0.12 / — | no | yes |
| a-3_domino_F15 | 0.1 | 0% | 142 | 15.24 / 1.00 | yes | 14.69 / 1.00 | yes | yes |
| a-3_domino_F25 | 0.4 | 0% | 327 | 15.54 / 1.00 | yes | 14.97 / 1.00 | yes | yes |
| a-3_domino_FAR | -140.6 | 0% | 419 | 0.06 / — | no | 0.11 / — | no | yes |
| a-3_domino_O40 | -31.4 | 29% | 195 | 11.55 / 1.00 | yes | 12.83 / 0.96 | yes | yes |
| a-3_domino_S0 | 0.4 | 0% | 0 | — | — | 15.43 / 1.00 | yes | yes |
| a-3_domino_T0 | -5.9 | 14% | 0 | — | — | 14.44 / 1.00 | yes | yes |
| a-3_vase_B15 | 0.5 | 0% | 8 | — | — | 14.66 / 1.00 | yes | yes |
| a-3_vase_B40 | 0.3 | 0% | 24 | 13.11 / 1.00 | yes | 14.70 / 1.00 | yes | yes |
| a-3_vase_CH | 65.1 | 0% | 749 | 2.61 / 0.99 | yes | 0.06 / — | no | yes |
| a-3_vase_F15 | 0.2 | 0% | 358 | 13.23 / 1.00 | yes | 14.54 / 1.00 | yes | yes |
| a-3_vase_F25 | 0.8 | 0% | 687 | 13.75 / 1.00 | yes | 14.31 / 1.00 | yes | yes |
| a-3_vase_FAR | -157.9 | 0% | 514 | 0.10 / — | no | 0.02 / — | no | yes |
| a-3_vase_O40 | -42.8 | 27% | 281 | 8.15 / 0.99 | yes | 10.94 / 1.00 | yes | yes |
| a-3_vase_S0 | 0.0 | 0% | 48 | 14.37 / 1.00 | yes | 15.55 / 1.00 | yes | yes |
| a-3_vase_T0 | -4.0 | 0% | 5 | — | — | 13.91 / 1.00 | yes | yes |
