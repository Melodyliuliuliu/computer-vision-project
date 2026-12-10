# Pair patching and steering at hi.L36: results (seed 5, Dec 9, 2026)

Runs: `../patch_run.py` (record 8 generations, patch 32 runs, no `--self-check`) and
`../../probing/steer_run.py --gen-ids factual --alphas 0,1,2,4 --directions readout,random0`
(28 runs), on AutoDL, 2 x A800 80GB. Measured with `measure_patch.py` / `measure_steer.py`;
the tables below and the `*_clean.png` figures come from `../analyze_pair_results.py`
(`analysis_tables.md`).

## Main finding

At hi.L36, steps 10-20, object speed is linearly readable (probe R² 0.80) and both
interventions write the probe's value exactly, yet the generated motion barely follows.
Writing the **whole object token** at the same site does move the motion; in the
straight chain the model then fabricates a non-physical cause for it (section 2).
Swapping the **cause** instead (Wood2 and the contact region, Purple untouched) leaves
Purple's outcome unchanged in both directions (`../results_contact_seed5/ANALYSIS.md`).

**Speed is decodable along U but not causally used through U; the site does carry
motion-relevant state, in directions other than U.**

| | T_probe (representation) | T_video (motion) |
|---|---|---|
| pair patch, speed (U only), n = 6 | 1.00 | 0.09 ± 0.12 |
| pair patch, random direction, n = 12 | 0.00 | 0.08 ± 0.11 |
| pair patch, full token, n = 6 | 1.00 | **0.57 ± 0.24** |
| steering along U, alpha = 4 SD, 4 scenes | probe shift = 4.00 SD | 0.00-0.18 SD (at most 4.5% of intended) |

Figures: `figures/pair_patch_probe_vs_video_clean.png` (main figure),
`figures/straight_cf_full_patch_frames26-41.png` (the fabricated cause, section 2),
`figures/straight_factual_full_patch_frames14-44.png` (the duplicate, section 2),
`figures/straight_*_full_patch_sheet.png` (whole videos, every 5 frames) and `videos/`,
`figures/pair_patch_transfer_clean.png`, `../../probing/results_steer_dose/steer_dose_shared_axis.png`.
The uncleaned outputs of the measure scripts are kept next to them.

## 1. Data check: ball_drop generations are not reproducible

The record stage re-ran probing's generations with the same seed. Straight (max deviation
0.01) and l_turn (≤ 0.08) reproduce; ball_drop does not (up to 0.22): the stack collapse is
chaotic, and small numerical differences change which blocks fall. In the ball_drop mass
pair (edit_010) the patched block's contrast **changed sign** (probing 0.33 → 0.48, record
0.50 → 0.40), so that pair is excluded from everything below. The ball_drop move pair kept
its sign (0.34 → 0.26) and is kept, but ball_drop runs are noisy: even random-direction
patches change the other blocks (others_T 0.3-0.5).

No self-check run was made. The random-direction runs in the straight pair, which change
nothing (T_video 0.00, -0.01, 0.00, 0.00), show that the hook itself does not perturb
generation.

## 2. Pair patching (3 pairs x 2 directions)

| pair, direction | speed | rand0 | rand1 | full |
|---|---|---|---|---|
| straight move 012, factual → cf (make Purple move) | **0.00** | 0.00 | 0.00 | **0.74** |
| straight move 012, cf → factual (make Purple stop) | 0.02 | 0.00 | -0.01 | 0.28 |
| l_turn mass 007, factual → cf | 0.28 | 0.20 | 0.09 | 0.92 |
| l_turn mass 007, cf → factual | -0.05 | -0.07 | -0.02 | 0.41 |
| ball_drop move 004, factual → cf | 0.14 | 0.15 | 0.13 | 0.44 |
| ball_drop move 004, cf → factual | 0.17 | 0.28 | 0.21 | 0.63 |

- **speed ≈ random**: writing the probe's direction is no more effective than a random one.
- **full ≫ speed at the same site and steps**: the 10-20 window is not too late for the
  site to matter; the information that sets the motion is in the token, not along U.
- **Straight is the cleanest case** (reproducible generations, largest contrast, a
  moves / does-not-move difference): U alone 0.00, full token 0.74.

**What the full patch does in the video (straight, factual → cf; frames 26-41 in
`figures/straight_cf_full_patch_frames26-41.png`).** In the counterfactual, Wood2 is moved
off the line, so nothing can reach Purple. With Purple's whole token taken from the factual,
the model does not make Purple start on its own: Wood1 deforms as it falls (f26-30), a piece
of wood that does not exist in the scene splits off it and flies across the gap (f31-33),
hits Purple, which bends like a soft object (f34-35) and falls back toward the side it was
hit from (f36-40), opposite to the chain direction. Purple.001 stays standing throughout.

The model writes in the outcome taken from the factual (Purple falls) and then fabricates
a contact event to produce it: object splitting, a flying fragment, a non-rigid domino, a
fall in the wrong direction. The outcome comes first and the causal process is invented to
fit it, the pattern CausalCascade (arXiv:2610.15562) calls a causal shortcut, here produced
by an internal intervention rather than observed in ordinary generations.

**The reverse direction (straight, cf → factual; frames 14-44 in
`figures/straight_factual_full_patch_frames14-44.png`).** The chain is intact and Purple's
whole token is taken from the cf, where Purple stands. The chain runs normally and Wood2
falls against Purple. Purple stays standing, as its token says, and a purple piece splits
off it and ends lying flat on the floor, forming a U with the two standing purples; the vase
between them disappears. The model keeps both: Purple standing (its token) and something
purple falling (the scene around it). The two directions are symmetric: the patched object
follows its own token, and the scene is made to fit by inventing a cause or a duplicate.

**Correction (measurement artifact).** `patch_objects.csv` gives Purple.001 T_video 0.83 in
this run, which an earlier version of this file read as motion carried to the next domino.
The video shows Purple.001 never moves: the label is mean optical flow inside an object's
first-frame box, and the fallen Purple lies across Purple.001's box. Box-based speed labels
count a neighbour falling into the box as the object's own motion; per-object values of
objects other than the patched one (others_T) need a look at the video before they are read
as propagation. The same holds for the reverse direction: Wood2's T 1.04 there read as
"Wood2 slowed", but the video shows Wood2 falling normally, and Purple's own T 0.28
understates the effect, since Purple stands and the fallen duplicate lies in its box.

## 3. Steering (factual of each scene, trigger object)

The probe shift is exactly alpha x 0.486 at every alpha, so the value is written as
intended. The steered object's speed changes by, at alpha = 4 SD:

| scene, steered object | readout | random0 |
|---|---|---|
| straight, Domino_Teal | +0.005 SD | +0.003 SD |
| ball_drop, Ball | +0.016 SD | -0.009 SD |
| simple_platform, Heavy_Top_Block | +0.057 SD | -0.002 SD |
| l_turn, Domino_1 | +0.181 SD (onset 2 frames earlier) | -0.072 SD |

The readout direction is positive in all four scenes and the random one is not, but the
realized change is at most 4.5% of the intended 4 SD. Other participants show no consistent
change with alpha (ball_drop's blocks move in every condition, the same instability as above).
Steering gives the same picture as patching: U reads speed but does not set it.

## Relation to prior work

Kneifl et al. 2026 (arXiv:2610.03154) found on Wan 2.1 that pooled probe directions did not
steer motion while per-token directions did. U here is trained on object-pooled features,
which is a likely reason; the full-token result says the motion-setting information is
present at this site in a form a single pooled direction does not capture.

## Limits

- One seed; 3 usable pairs; contrasts of 0.10-0.26 in log(1+speed) (0.2-0.5 label SD).
- ball_drop generations are not reproducible across runs; its pair is noisy.
- No self-check run (see section 1 for the indirect check).
- Sufficiency only: writing a cached source into the target, not removing information.
- The full patch also carries appearance and position, so it shows that the site matters,
  not which variable inside the token matters.
- Speed labels are optical flow in first-frame boxes: a neighbour moving into a box counts
  as that object's motion (section 2), so values for unpatched objects need the video.

## Next steps

1. Multi-dimensional subspaces (top-k directions of the probe's PCA, or per-token
   directions) on the straight pair: how T_video grows with dimension, between U (0.00) and
   the full token (0.74).
2. Look at the other full-patch videos (l_turn, ball_drop) for the same fabricated-cause
   and duplicate pattern, and count how often the patched outcome comes with a
   non-physical process. (Both straight directions are done; contact-region patching is in
   `../results_contact_seed5/`.)
3. One self-check run (about 22 minutes).
