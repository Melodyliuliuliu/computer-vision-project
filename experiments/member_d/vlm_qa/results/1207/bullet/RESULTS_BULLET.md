# DESIGN §20 results: aiming windows under real rigid-body physics (checklist P1-2)

Computed with the pre-registered metrics of `vlm_qa/DESIGN.md` §20 by `vlm_qa/code/bullet_windows.py analyze`; each push is simulated by `bullet_push.py` with Blender's Bullet engine in A's .blend files. Row-level data are in the CSV files of this folder.

## 0. Validity

- A8: 22047 pushes, 0 missing; windows touching the edge of the scan range: 0.
- F0: 22047 pushes, 0 missing; windows touching the edge of the scan range: 0.
- A4: 21829 pushes, 0 missing; windows touching the edge of the scan range: 0.
- A12: 21829 pushes, 0 missing; windows touching the edge of the scan range: 0.

## 1. Window widths per arm (T = 30°, widest contiguous interval, degrees)

| Arm | Candidate | Geometry: median (min–max) | Bullet: median (min–max) | Median IoU | Median centre shift (°) | Aiming at the geometric window's centre succeeds under Bullet |
|---|---|---|---|---|---|---|
| A8 | blocked alternate | 4.9 (1.6–5.8) | 5.7 (1.4–7.7) | 0.79 | 0.15 | 13/13 |
| A8 | blocked primary | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 | None | 0/0 |
| A8 | factual primary | 9.9 (9.25–15.35) | 13.3 (12.3–19.7) | 0.77 | -0.03 | 13/13 |
| A8 | factual alternate | 5.5 (3.95–5.95) | 7.2 (4.45–7.9) | 0.76 | 0.05 | 13/13 |
| F0 | blocked alternate | 4.9 (1.6–5.8) | 4.6 (1.45–5.55) | 0.95 | 0.03 | 13/13 |
| F0 | blocked primary | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 | None | 0/0 |
| F0 | factual primary | 9.9 (9.25–15.35) | 9.55 (8.75–15.1) | 0.96 | -0.03 | 13/13 |
| F0 | factual alternate | 5.5 (3.95–5.95) | 5.25 (3.75–5.8) | 0.96 | 0.0 | 13/13 |
| A4 | blocked alternate | 4.9 (1.6–5.8) | 5.8 (0.0–7.65) | 0.76 | 0.3 | 10/13 |
| A4 | blocked primary | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 | None | 0/0 |
| A4 | factual primary | 9.9 (9.25–15.35) | 13.15 (0.0–20.0) | 0.73 | -0.03 | 11/13 |
| A4 | factual alternate | 5.5 (3.95–5.95) | 7.25 (0.0–8.05) | 0.75 | 0.05 | 10/13 |
| A12 | blocked alternate | 4.9 (1.6–5.8) | 5.1 (1.45–7.25) | 0.86 | 0.1 | 13/13 |
| A12 | blocked primary | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 | None | 0/0 |
| A12 | factual primary | 9.9 (9.25–15.35) | 12.35 (11.35–19.3) | 0.8 | -0.27 | 13/13 |
| A12 | factual alternate | 5.5 (3.95–5.95) | 6.75 (4.55–7.3) | 0.82 | -0.05 | 13/13 |

## 2. Pre-registered verdicts

- **A8 (main verdict)**
  - Claim A (median window of the blocked alternate ball 5.7°) → **holds: rigid-body physics still needs aiming precision of a few degrees**
  - Claim B (families where the alternate's window is narrower than the original's in factual 13/13) → **holds**
  - Claim C (families where the blocked alternate succeeds with one of 8 directions 0/13) → **holds**
  - Claim D (families where some push of the blocked original ball hits the red ball first 0/13) → **holds**
- **F0 (pipeline check)**
  - Claim A (median window of the blocked alternate ball 4.6°) → **holds: rigid-body physics still needs aiming precision of a few degrees**
  - Claim B (families where the alternate's window is narrower than the original's in factual 13/13) → **holds**
  - Claim C (families where the blocked alternate succeeds with one of 8 directions 0/13) → **holds**
  - Claim D (families where some push of the blocked original ball hits the red ball first 0/13) → **holds**
  - Pipeline check: median |Bullet − geometry| 0.2°, geometric centre succeeds under Bullet 39/39 → **passed**
- **A4 (speed sensitivity)**
  - Claim A (median window of the blocked alternate ball 5.8°) → **holds: rigid-body physics still needs aiming precision of a few degrees**
  - Claim B (families where the alternate's window is narrower than the original's in factual 11/13) → **holds**
  - Claim C (families where the blocked alternate succeeds with one of 8 directions 0/13) → **holds**
  - Claim D (families where some push of the blocked original ball hits the red ball first 0/13) → **holds**
- **A12 (speed sensitivity)**
  - Claim A (median window of the blocked alternate ball 5.1°) → **holds: rigid-body physics still needs aiming precision of a few degrees**
  - Claim B (families where the alternate's window is narrower than the original's in factual 13/13) → **holds**
  - Claim C (families where the blocked alternate succeeds with one of 8 directions 0/13) → **holds**
  - Claim D (families where some push of the blocked original ball hits the red ball first 0/13) → **holds**

## 3. Collision-induced throw: difference in the red ball's direction between Bullet and the geometric model for the same push (pushes that hit the red ball first in both)

| Arm | Pushes | Median | 90th percentile | Max |
|---|---|---|---|---|
| A8 | 9888 | 8.23° | 15.83° | 18.45° |
| F0 | 9934 | 0.98° | 3.15° | 11.19° |
| A4 | 7939 | 9.63° | 16.70° | 17.74° |
| A12 | 9920 | 5.93° | 14.04° | 18.15° |

## 4. Blocked alternate ball, per family (A8; T = 30°)

| Family | Goal direction | Geometric window | Bullet window | Geometric width | Bullet width | IoU | Centre shift | Geometric centre succeeds | Width with dir_050 only |
|---|---|---|---|---|---|---|---|---|---|
| scene_01 | 0° | 13.50–18.80° | 12.35–18.60° | 5.35 | 6.3 | 0.792 | -0.68 | yes | 6.3 |
| scene_02 | 0° | 340.60–345.50° | 340.75–346.40° | 4.95 | 5.7 | 0.821 | 0.53 | yes | 5.7 |
| scene_03 | 0° | 15.10–20.85° | 14.10–21.75° | 5.8 | 7.7 | 0.753 | -0.05 | yes | 7.65 |
| scene_04 | 0° | 12.05–17.20° | 10.95–17.00° | 5.2 | 6.1 | 0.794 | -0.65 | yes | 6.05 |
| scene_05 | 0° | 337.45–342.90° | 336.70–343.95° | 5.5 | 7.3 | 0.753 | 0.15 | yes | 7.3 |
| scene_06 | 180° | 160.65–166.25° | 160.65–167.25° | 5.65 | 6.65 | 0.85 | 0.5 | yes | 6.6 |
| scene_07 | 180° | 162.55–167.40° | 162.75–168.40° | 4.9 | 5.7 | 0.797 | 0.6 | yes | 5.7 |
| scene_08 | 0° | 327.80–329.35° | 327.95–329.30° | 1.6 | 1.4 | 0.875 | 0.05 | yes | 1.4 |
| scene_08_ball | 0° | 327.80–329.35° | 327.95–329.95° | 1.6 | 2.05 | 0.659 | 0.38 | yes | 2.0 |
| scene_09 | 180° | 158.25–160.25° | 158.35–160.45° | 2.05 | 2.15 | 0.867 | 0.15 | yes | 2.15 |
| scene_09_ball | 180° | 158.25–160.25° | 158.35–160.90° | 2.05 | 2.6 | 0.722 | 0.38 | yes | 2.55 |
| scene_10 | 90° | 126.95–130.30° | 127.15–130.15° | 3.4 | 3.05 | 0.897 | 0.03 | yes | 3.05 |
| scene_10_ball | 90° | 126.95–130.30° | 127.65–130.10° | 3.4 | 2.5 | 0.735 | 0.25 | yes | 2.55 |

## 5. The planners' actual pushes executed under Bullet (T = 30°)

| Arm | Source | Variant | Pushes | Geometry succeeds | Bullet succeeds | Geometry succeeds, Bullet fails | Reverse | McNemar p |
|---|---|---|---|---|---|---|---|---|
| A8 | modular_0.8b | blocked | 13 | 12 | 12 | 0 | 0 | 1 |
| A8 | modular_0.8b | factual | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | modular_0.8b | irrelevant_blocker | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | modular_0.8b | visual_change | 13 | 12 | 12 | 0 | 0 | 1 |
| A8 | modular_4b | blocked | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | modular_4b | factual | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | modular_4b | irrelevant_blocker | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | modular_4b | visual_change | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | oracle_scan | blocked | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | oracle_scan | factual | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | oracle_scan | irrelevant_blocker | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | oracle_scan | visual_change | 13 | 13 | 13 | 0 | 0 | 1 |
| A8 | s12_direct | blocked | 13 | 0 | 0 | 0 | 0 | 1 |
| A8 | s12_direct | irrelevant_blocker | 13 | 2 | 2 | 0 | 0 | 1 |
| A8 | s12_nothink | blocked | 3 | 0 | 0 | 0 | 0 | 1 |
| A8 | s12_nothink | irrelevant_blocker | 7 | 2 | 2 | 0 | 0 | 1 |
| A8 | s12_thinking | blocked | 13 | 2 | 2 | 0 | 0 | 1 |
| A8 | s12_thinking | irrelevant_blocker | 13 | 4 | 4 | 0 | 0 | 1 |
| F0 | modular_0.8b | blocked | 13 | 12 | 12 | 0 | 0 | 1 |
| F0 | modular_0.8b | factual | 13 | 13 | 12 | 1 | 0 | 1 |
| F0 | modular_0.8b | irrelevant_blocker | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | modular_0.8b | visual_change | 13 | 12 | 11 | 1 | 0 | 1 |
| F0 | modular_4b | blocked | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | modular_4b | factual | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | modular_4b | irrelevant_blocker | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | modular_4b | visual_change | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | oracle_scan | blocked | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | oracle_scan | factual | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | oracle_scan | irrelevant_blocker | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | oracle_scan | visual_change | 13 | 13 | 13 | 0 | 0 | 1 |
| F0 | s12_direct | blocked | 13 | 0 | 0 | 0 | 0 | 1 |
| F0 | s12_direct | irrelevant_blocker | 13 | 2 | 2 | 0 | 0 | 1 |
| F0 | s12_nothink | blocked | 3 | 0 | 0 | 0 | 0 | 1 |
| F0 | s12_nothink | irrelevant_blocker | 7 | 2 | 2 | 0 | 0 | 1 |
| F0 | s12_thinking | blocked | 13 | 2 | 2 | 0 | 0 | 1 |
| F0 | s12_thinking | irrelevant_blocker | 13 | 4 | 3 | 1 | 0 | 1 |

## 6. Files

- `bullet_windows.csv`: windows per arm × family × candidate (T = 20°, 30°, 45°).
- `bullet_compass.csv`: the 8 directions.
- `bullet_plans.csv`: the planners' pushes.
