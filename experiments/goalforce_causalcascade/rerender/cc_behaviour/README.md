# Behaviour on the CausalCascade subset (P0, P1 and the simulator)

Counts of what Goal Force does with the push and with the edits, on the 35 generations of
the 21 CausalCascade pairs (seed 5), for both input versions, plus the same counts from the
physics rollouts of the P1 scenes. These are the numbers in the report's behaviour table (§4.1).

- **P0**: the benchmark's first frames and prompts.
- **P1**: the re-rendered first frames in `../inputs_P1/` (objects at rest, Goal Force-style captions).

## Files

| File | What it is |
|---|---|
| `cc_behaviour.py` | Computes every measure below from the per-object labels; `--sim` adds the simulator column. |
| `sim_outcomes.csv` | Simulator outcome per object and P1 variant (moved, displacement, rotation, onset), 81 frames at 15 fps. <!-- TODO: name the script and command that wrote it --> |
| `results/cc_behaviour_P0.csv`, `results/cc_behaviour_P0_pairs.csv` | P0: the measures, and one row per pair (outcome changed, curve difference). |
| `results/cc_behaviour_P1.csv`, `results/cc_behaviour_P1_pairs.csv` | The same for P1. |

## Inputs

The labels are C's, from `experiments/probing/make_labels.py` on the `part-c-probing`
branch (that branch is read only for us):

- P0: `experiments/probing/results/labels/object_frames.csv` on `part-c-probing` (not on this branch)
- P1: `experiments/probing/results_rr/labels/object_frames.csv`, also copied onto this branch

Force angles come from the Goal Force CSVs: `../../inputs/` (P0) and `../inputs_P1/` (P1).

## Run

```bash
python cc_behaviour.py --labels <P0 object_frames.csv> --inputs-dir ../../inputs \
    --out results/cc_behaviour_P0.csv
python cc_behaviour.py --labels <P1 object_frames.csv> --inputs-dir ../inputs_P1 \
    --out results/cc_behaviour_P1.csv --sim sim_outcomes.csv
```

## Measures

Pixel rule (same as `make_labels.py` and `../../object_timing.py`): an object has moved by
latent frame k once at least 10% of its first-frame box differs from frame 0 by more than
0.08 in grey level, after removing the global median change; `will_move` = moved at some
latent frame.

| Measure | Definition |
|---|---|
| Pushed object moves (cos) | `will_move` of the pushed object; median cosine between its mean Farneback flow (latent frames where it has moved) and the force direction |
| Next-stage objects move | `will_move` of the event-graph stage right after the pushed object, in the factual-role videos (plain factual and mass-edit factuals) |
| Edits change the outcome | a pair changes if any unpushed event-graph object present in both videos differs in `will_move` |
| Identical pairs | within a scene, every pair among the plain factual and the mass-edit factuals: same first frame and force, the unchanged mass written differently into the control |
| Curve difference | mean absolute difference of `motion_frac` over common objects and the 21 latent frames; median per pair kind |

## Results

| Measure | P0 | P1 | Simulator (P1) |
|---|---|---|---|
| Pushed object moves (cos) | 32/35 (0.93) | 35/35 (0.98) | – |
| Next-stage objects move | 17/58 | 58/58 | 55/58 |
| Geometry edits change outcome | 1/11 | 2/11 | 8/11 |
| Mass edits change outcome | 8/10 | 1/10 | 9/10 |
| Identical pairs change outcome | 11/19 | 4/19 | 0/19 |
| Curve difference, mass / identical | 0.098 / 0.099 | 0.021 / 0.016 | – |

## Notes

- **Bystanders are left out** of the outcome counts (e.g. the vases in the straight line,
  whose boxes light up when a domino falls in front of them; checked by eye: they do not
  move), as in `object_timing.py`.
- **No CWM crop.** The CWM comparison (D's `cross_model.py`, `part-d-cwm`) counts only
  objects inside CWM's crop, which leaves out the straight line's two purple dominoes. With
  that restriction P0 gives 0/11, 6/10, 6/19 (cosine 0.92 with D's flow method); the report
  keeps that version in the appendix, where Fig. 13 and Tables 13, 14 and 18 use it.
- **The straight line's last domino** (`Domino_Purple.001`) sits at the 10% threshold on
  P1. It accounts for all 4 identical changes, the 1 mass change and 1 of the 2 geometry
  changes; by eye it never falls, which gives 0/19, 0/10 and 1/11.
- The direction cosine differs slightly from D's (0.93 vs 0.92 on P0) because the flow is
  averaged differently; P0 and P1 here use the same method.
- Checked: on P0 this script reproduces the pushed-object, next-stage and curve-difference
  rows of the crop version exactly. The P1 labels were recomputed from the 35 videos with the
  same rule and agree on 270 of 271 objects (the one difference is the last domino above).
