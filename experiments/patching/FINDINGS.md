# Patching and steering findings (Goal Force, seed 5, Dec 10, 2026)

Question: does Goal Force (Wan2.2-I2V-A14B + force ControlNet) causally use physical state
when it generates a collision chain? All interventions are at the site where probing reads
speed: the high-noise expert's block 36 input (hi.L36), denoising steps 10-20 of 50, cond
pass, seed 5. Details: `results_pair_seed5/ANALYSIS.md` (pair patching, steering),
`results_contact_seed5/ANALYSIS.md` (contact-region patching).

## Findings

**1. Speed is readable, and the interventions write it.** Probing reads object speed at
hi.L36 with held-out R² 0.80. Speed patching moves the probe readout fully to the source's
value (T_probe 1.00); steering moves it by exactly alpha SD.

**2. Writing speed along the probe direction U does not move the motion.** Speed patching
changes the video by 0.09 ± 0.12 (n = 6), the same as random directions (0.08 ± 0.11,
n = 12). Steering by 4 SD changes the steered object's speed by at most 0.18 SD (4.5% of
intended). Speed is decodable along U but not used through U.

**3. The object's whole representation at the same site does set its motion.** Swapping
the whole token changes the video by 0.57 ± 0.24 (all 6 above speed and random);
straight: 0.00 with U alone, 0.74 with the whole token.

**4. The patched object follows its token, and the scene is rewritten to fit.**
Straight, Purple's whole token swapped:
- into the cf (nothing can reach Purple): Purple falls, after a wood fragment splits off
  Wood1 and flies across the gap; Purple bends and falls the wrong way
  (`results_pair_seed5/figures/straight_cf_full_patch_*.png`);
- into the factual (Wood2 hits Purple): Purple stands and a purple duplicate falls in its
  place (`results_pair_seed5/figures/straight_factual_full_patch_*.png`);
- the vase between the purples disappears in both.

**5. Swapping the cause leaves the effect.** Swapping Wood2 and the gap to Purple
(Purple's tokens untouched), with self-check and same-size control both matching the
records (`results_contact_seed5/figures/contact_key_frames.png`):
- collision inserted into the cf: Purple stands; the incoming domino cracks or comes to
  rest at Purple's foot;
- collision removed from the factual: Purple still falls on time, with nothing touching it.

**6. The collision reaches Purple's representation only partly, and it does not decide
the outcome.** Inserted, Purple's probe readout rises during the contact window to about
30% of the factual's, and Purple does not fall; removed, the readout does not change.

**Together:**

| swapped at hi.L36, steps 10-20 | Purple's outcome | how the scene is made consistent |
|---|---|---|
| Purple's own representation | follows the swap | a fabricated cause, or a duplicate |
| the cause (Wood2, contact region) | unchanged | the cause is bent (cracks, lands short), or absent and Purple falls anyway |

The model represents speed but does not generate the chain from it: each object's outcome
is carried by its own representation, and the causal process is produced to agree with it.

## Measurement corrections

Speed labels are mean optical flow in an object's first-frame box, which counts a
neighbour falling into the box. Read against the videos:
- Purple.001 T 0.83 (cf ← factual, full): Purple.001 never moves; the fallen Purple lies
  in its box.
- Wood2 T 1.04 (factual ← cf, full): Wood2 falls normally; Purple's T 0.28 there
  understates the effect (Purple stands; the duplicate lies in its box).
- Purple T 0.67 (contact, inserted): Purple stands; the incoming domino lies in its box.

## Limits

- One seed; pair patching on 3 pairs, video-level evidence and contact patching on the
  straight pair only.
- One site and one step window; steps 0-9 and the input frame are the target's, so the
  outcome may be fixed earlier, from the first-frame layout.
- U is fit on object-pooled features (pooled directions are known not to steer well).
- No self-check in the pair patching (the contact patching has one).

## Figures and videos

| file | shows |
|---|---|
| `results_pair_seed5/figures/pair_patch_probe_vs_video_clean.png` | findings 1-3: probe vs video transfer per mode |
| `results_pair_seed5/figures/pair_patch_transfer_clean.png` | transfer per pair and mode |
| `../probing/results_steer_dose/steer_dose_shared_axis.png` | finding 2: steering dose-response |
| `results_pair_seed5/figures/straight_cf_full_patch_sheet.png`, `..._frames26-41.png` | finding 4: fabricated cause |
| `results_pair_seed5/figures/straight_factual_full_patch_sheet.png`, `..._frames14-44.png` | finding 4: duplicate |
| `results_pair_seed5/videos/` | the two straight full-patch videos |
| `results_contact_seed5/figures/contact_key_frames.png` | finding 5 |
| `results_contact_seed5/figures/contact_readout.png`, `contact_purple.png` | finding 6 |
| `results_contact_seed5/strips/` | every contact run, video frames 20-52 |
