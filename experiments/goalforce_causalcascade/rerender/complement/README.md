# Complement: action counterfactuals for `straight_domino_line` (group C)

CausalCascade's counterfactuals (delete / move / scale / mass, in `../inputs_P1`) change the
**scene** and keep the push. The variants here keep the scene and change only the **push**
(which domino, which direction). The first frame is exactly the factual one (`../frames/`,
copied, not re-rendered), so in Goal Force's input the force channel is the only difference.

| variant | push | must fall | must stay up | in Goal Force's training distribution |
|---|---|---|---|---|
| `C1_push_middle` | Wood2, forward | Wood2, Purple ×2 | Teal, Wood1 | yes |
| `C2_push_first_backward` | Teal, away from the line | Teal | the other 4 | no (no-target push) |
| `C3_push_first_sideways` | Teal, toward the camera | Teal | the other 4 | no (angle beyond ±30°) |
| `C4_push_last_backward` | last purple, back along the line | all 5, in reverse | — | yes |

"Training distribution" refers to Goal Force's `dominos_3k` (832×480): straight, nearly horizontal
lines of 3–10 dominoes; the push is within ±30° of horizontal, can start mid-line and run in either
direction, and always topples a downstream target.

Each variant pairs with the factual scene (push Teal forward, all five fall), which is included
in both input folders.

## Files

| File | What it is |
|---|---|
| `complement_c.py` | Builds everything below from `../blend/straight_domino_line__factual.blend`. |
| `stability.json` | Physics check per variant: no force → nothing moves; with the push → exactly the expected dominoes move (> 5 cm or > 5°), vases never move, last domino falls by 2.0 s. 4 / 4 OK. |
| `frames/` | First frames (= factual frame). |
| `objects_2d.json` | Per variant: 2D centre and box of every object (Goal Force CSV coordinates, y from the bottom) and the push with its image-space angle. |
| `inputs_P1/`, `inputs_P2/` | Goal Force CSVs, 5 each (factual + 4), with `manifest.csv` and `all_csvs.txt`. |
| `rollouts/<tag>/trajectory.json` | Ground-truth trajectories, same format as `../rollouts/` (81 frames, 15 fps, per-frame 3D pose and 2D box, `summary` with `moved` / `onset_s`). |

## Goal Force inputs

* Force 30, as in `../inputs_P1`. Projectile = centre of the pushed domino; angle = push
  direction projected into the image at that centre (C1 2.8°, C2 182.8°, C3 287.1°, C4 182.8°).
* **Caption.** P1 is Goal Force's training caption, *"A domino collides with another domino,
  causing a chain reaction."* For C2 / C3 it states an outcome the physics contradicts. P2
  describes the scene only. Run both, with the **same seeds** for each variant and the factual
  scene, so every comparison is a paired counterfactual.

```bash
cd goal-force
LIST=../experiments/goalforce_causalcascade/rerender/complement/inputs_P1/all_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
LIST=../experiments/goalforce_causalcascade/rerender/complement/inputs_P2/all_csvs.txt \
  bash ../experiments/goalforce_causalcascade/run_inference.sh
```

## Reproduce

```bash
# Python 3.11 with bpy==5.0.1 (see ../README.md)
cd experiments/goalforce_causalcascade/rerender/complement
python complement_c.py simulate             # seconds, writes stability.json
python complement_c.py frames               # copies the factual frame, writes objects_2d.json
python complement_c.py inputs
python complement_c.py rollout --no-render  # trajectory.json only
python complement_c.py rollout --device OPTIX --samples 128   # 81-frame GT videos
```

## Caveats

* Ground-truth push (7° tilt over 2 frames; C3: 26° over 4 frames) is not calibrated to
  force 30. Compare which dominoes fall and in what order, not exact timing.
* Robustness: over a sweep of push strengths (6/7/10/15° over 1/2/4 frames; C3 26/30/40°),
  the expected outcome held in C1 11/12, C2 12/12, C3 9/9, C4 11/12 settings. The one failure
  is the gentlest push (6° over 1 frame), where the factual scene also fails to topple the
  second domino.
* GT videos are not rendered yet (only trajectories).
