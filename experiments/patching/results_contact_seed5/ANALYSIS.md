# Contact-region patching: swap the cause, not the effect (seed 5, Dec 10, 2026)

Runs: `../contact_run.py` (2 records + 7 patches, `--self-check`), `../measure_contact.py`,
`../plot_contact.py`, on AutoDL, 2 x A800 80GB (about 29 min per generation).
Scene: straight_domino_line, factual vs move edit_012 cf (Wood2 moved off the line).
Site as the pair patching: hi.L36, denoising steps 10-20 of 50, cond pass, whole tokens.
Numbers below are read off the measure output and the figures; the frame strips
(`strips/`) are the ground truth for whether Purple falls.

## Question

Pair patching wrote Purple's own tokens and Purple followed them, with the scene rewritten
to fit (`../results_pair_seed5/ANALYSIS.md`, section 2). This asks the other question: if
the **cause** is swapped and Purple's tokens are left alone, does Purple follow the cause?

Patched region: the token rectangle from Wood2's factual box up to, not into, Purple's box
(rows 13-24, cols 26-33; Wood2 plus the gap it falls across). Purple's tokens are never
patched (checked against both generations' boxes).

| region | latent frames | role |
|---|---|---|
| contact | 7-10 (Wood2 onset .. Purple onset + 1, from probing's labels) | the collision only |
| cause | 1-20 | Wood2 and the gap over the whole video |
| control | 1-20, same-size rectangle with no object (cols 45-52) | does a swap this size disturb Purple? |

Directions: **insert** the collision (factual's region into the cf) and **remove** it (cf's
region into the factual).

## Checks

- Self-check (cf's region written back into the cf): the video matches the cf record.
- Control, both directions: the video matches the target's record (Purple T_video 0.00 and
  0.02, probe readout unchanged).

## Result: Purple's fate does not follow the cause

Key frames: `figures/contact_key_frames.png` (video frames 28-52; full strips in `strips/`).

| run | Purple in the video | what the model does with the swapped cause |
|---|---|---|
| record factual | falls (hit by Wood2) | |
| record cf | stands | |
| insert, cause 1-20 | **stands** | the inserted Wood2 falls and comes to rest at Purple's foot |
| insert, contact 7-10 | **stands** | the falling wood domino cracks in the middle and lies flat |
| remove, cause 1-20 | **falls**, on time | nothing reaches it: a clear gap between the wood dominoes and Purple, which tips over on its own |
| remove, contact 7-10 | **falls**, on time | blurred ghost shapes in the gap during the window; Purple bends as it falls; a wood domino reappears lying flat afterwards (frames 11-20 still carry the factual's Wood2) |

Changing the cause at this site changes the cause and leaves the effect. Inserting the
collision does not knock Purple over: the model bends the cause to fit Purple standing
(a cracked domino, one that lands just short). Removing the collision does not stop Purple:
it falls with nothing touching it.

### Probe readout (Purple, hi.L36@s15; `figures/contact_readout.png`)

| run | Purple readout around its onset (latent 8-11) | T_probe_win |
|---|---|---|
| insert, contact | rises during the window, peak about 0.45 (factual 1.8, cf about 0) | about 0.30 |
| insert, cause | peak about 0.57 | about 0.28 |
| remove, contact / cause | stays on the factual curve (peak 1.6-1.75) | about -0.01 / -0.02 |
| control (both) | on the target's curve | 0.00 |

The inserted collision does reach Purple's internal speed representation, at the right
time, but only about 30% of the way, and Purple still does not fall. Removing the
collision leaves the representation where it was.

### Video measure (`figures/contact_purple.png`, `figures/contact_objects.png`)

Purple's box-flow T_video is 0.67 for both insert runs and 0.16 / 0.20 for the remove runs,
with onset at latent 9 in insert-cause. The strips show Purple standing in both insert
runs: the falling wood domino lies in Purple's first-frame box, the same artifact as in the
pair patching. Wood2's values (up to 2.2) are not meaningful: Wood2 is inside the patched
region and its two records differ little, so the ratio's denominator is small. Wood1 is
blank for the same reason (no contrast between the records).

## Together with the pair patching

| what is swapped (hi.L36, steps 10-20) | Purple's fate | how the scene is made to fit |
|---|---|---|
| Purple's own tokens (pair patching, full) | **follows the swap** | a fabricated cause (a fragment flying across the gap) or a duplicate that falls in Purple's place |
| the cause: Wood2 and the contact region | **unchanged** | the cause is bent to fit (cracks, lands short), or absent and Purple falls anyway |

At this site the downstream object's outcome is carried by its own representation, not
derived from the upstream collision. The chain in the generated video is not "Wood2 hits
Purple, so Purple falls"; Purple is set to fall or not, and the cause is made consistent
with it. The collision leaves a partial trace in Purple's representation (about 30% of the
factual readout) that is not enough to change the outcome.

## Limits

- One seed, one pair (straight). Wood2 is only shifted in the cf, so the cf's region still
  holds part of Wood2.
- Steps 0-9, steps 21-49, other layers and the input frame are the target's. Purple's fate
  may already be fixed before step 10 from the first-frame layout (the layout-shortcut
  hypothesis); this run cannot say when it is fixed, only that the cause at this site does
  not set it.
- Probe readout is pooled over Purple's first-frame box; a rise can include motion next to
  Purple mixed into its tokens, not only Purple's own state.
- Box-flow labels miscount neighbours falling into a box; Purple's outcome is read from the
  strips.

## Next steps

1. The same contact patch at earlier steps (for example 2-12): if inserting or removing the
   collision there does change Purple, the fate is set early from the layout and then held.
2. The remove-cause run is the clearest single picture (effect without cause); repeat it on
   2-3 seeds to show it is not a one-off.
