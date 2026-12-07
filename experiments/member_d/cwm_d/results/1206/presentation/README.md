# CWM GIFs for the presentation (2026-12-06)

Code: `cwm_d/code/make_presentation_gifs.py` (only reads the saved CWM inputs and predictions; does not rerun the model). How the examples were chosen, and the corrections made after generation, are in `SELECTION.md`; the readout for each cell is in `readouts.md`.

| File | Content | Suggested place |
|---|---|---|
| `cwm_depth.gif` (and `_t0.png`, `_t150ms.png`) | depth2d round 2: A and B 4 px apart in the image, B at five depths, plus a control 56 px apart; A is pushed away from B | Presentation page 3 |
| `cwm_radius.gif` (same) | B 1.5 m behind A, image distance 4–56 px | Page 3 backup |
| `cwm_causalcascade.gif` (same) | CausalCascade re-rendered first frames: l_turn and straight, forward and reverse push; the yellow boxes mark objects that touch in the image but are 4.0–5.3 m away in 3D | Presentation page 2 |

- Each GIF alternates between the "input first frame (t = 0)" and the "CWM prediction (t = +150 ms)", 1.1 s per frame, no interpolation.
- The readouts are taken directly from `depth2d/results/1203/r2/cwm/r2_rows.json` and `depth2d/results/1203/phase0_table.md`. Coupling > 1.5 is labelled "smear", the same convention as Fig. A of the paper.
- Talking points are in `D_PRESENTATION.md` at the repository root.
