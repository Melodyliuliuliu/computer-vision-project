# Part C, Nov 7 plan: text conditions (RQ2/RQ3)

Does extra text in the caption change which object Goal Force sets moving?
Inputs: A's RQ4 paired scenes (branch `rq4-paired-scenes`, commit c5dc2949c126fe323e5c8e0467771cc6ba01b328):
13 families x 4 variants (factual, blocked, irrelevant_blocker, visual_change) = 52 inputs, split into
development (7 families) and held_out (layout and object holdouts). Single seed (11).

## Setup

`src/` is not committed (it is a copy of A's branch). Recreate it with:

    mkdir -p experiments/text_conditions/src
    git archive c5dc2949c126fe323e5c8e0467771cc6ba01b328 experiments/rq4_paired_scenes \
      | tar -x --strip-components=2 -C experiments/text_conditions/src

`jobs/images` is a symlink into it.

## Conditions (`make_jobs.py`)

A's caption plus one appended sentence:

| cond | extra sentence | jobs |
|---|---|---|
| T0 | none (baseline) | 52 |
| T1 | objects present | 52 |
| T2 | where each object is relative to the target | 52 |
| T3 | names the reference initiator (upper bound) | 52 |
| T4 | names the *blocked* candidate (misleading; blocked only) | 13 |
| S_oracle | per candidate: path to the target clear / blocked by what (oracle) | 52 |
| S_auto | same format, relations extracted from the first frame (`extract_relations.py`) | 4 own + 48 reused |

Colours come from the image pixels (the visual_change oracles keep the factual colours).
S_auto: 100/104 candidates match the oracle (96%). The errors are 2 missed pale purple pucks and 2 near misses
(about 11 px of clearance), all held-out. Only the 4 inputs whose S_auto prompt differs from S_oracle get their own
video (`jobs_s_auto.csv`). The other 48 reuse the S_oracle video, since the prompt and seed are identical.

## Running

- `gen_videos.py --list LIST --shard i/n --out-dir DIR` renders the videos (about 25 min per video on a 5090 or an L40S).
  It skips videos that already exist.
  - Lists: `gate.txt` (scene_01 blocked T0/T3/T4), `list_T0_*.txt` (lab machines), `list_s_auto.txt`,
    `list_torch.txt` (Torch, 8 shards; shard 7 = `list_torch_task7.txt`, run on lambda-pluto).
- `evaluate.py --videos DIR --out eval.csv` gives, per video:
  - which object moves first (blob detection per frame, oracle start positions);
  - the target's direction vs the goal force;
  - Effect (blocked) / Preserve (other variants);
  - review flags (camera motion, identity change, near-tie).
- `summarize.py --eval eval.csv` writes the main table (per condition, and per split) and the initiator counts.
- `sheet.py OUT.png VIDEOS...` makes contact sheets for checking by eye (`review/`).

Metrics:
- choice: Effect = a candidate with a clear path initiates; Preserve = `primary` initiates.
- strict: choice, plus the target moves within 60 deg of the goal force, plus the initiator's path is clear.

## Results (single seed 11, all 277 videos)

Files in `results/`:
- `eval.csv`: one row per video.
- `eval_with_s_auto.csv`: the same, with the 48 reused S_oracle rows relabelled S_auto.
- `main_table.csv`, `main_table_by_split.csv`, `initiators.csv`.
- `manual_review_blocked_T3_T4.csv`: the by-eye check.

Review sheets are in `review/`.

Videos came from three machines (dhaka 5090, lambda-pluto 2x5090, Torch L40S). The same job on a 5090 and an L40S
differs by about 1/255 per pixel, against about 5/255 for a caption change, so the machines are interchangeable.

### Automatic scores

Effect (13 blocked scenes): does a candidate with a clear path initiate?
Preserve (39 other scenes): does the usual (primary) ball initiate?
"Strict" also needs the target to move within 60 deg of the goal force.

| cond | Effect | Effect strict | Preserve | Preserve strict | obstacle initiates | role confusion | flagged |
|---|---|---|---|---|---|---|---|
| T0 (baseline) | 2/13 | 1/13 | 25/39 | 11/39 | 7/52 | 11/52 | 8/52 |
| T1 objects | 1/13 | 1/13 | 19/39 | 15/39 | 0/52 | 25/52 | 5/52 |
| T2 positions | 0/13 | 0/13 | 17/39 | 15/39 | 1/52 | 28/52 | 0/52 |
| T3 names the initiator | 7/13 | 3/13 | 33/39 | 25/39 | 6/52 | 2/52 | 13/52 |
| T4 names the blocked ball | 1/13 | 0/13 | - | - | 1/13 | 0/13 | 8/13 |
| S_oracle | 0/13 | 0/13 | 18/39 | 15/39 | 2/52 | 24/52 | 2/52 |
| S_auto | 1/13 | 0/13 | 18/39 | 15/39 | 2/52 | 23/52 | 2/52 |

Role confusion means the target moves with no earlier mover. Development and held-out differ here
(`main_table_by_split.csv`): T0/T1/T2/S_oracle give 5/17/20/19 of 28 on development, but 6/8/8/5 of 24 on held-out.
T3 Effect is 3/7 on development and 4/6 on held-out.

### What it shows

1. **Structured relations do not make the model re-route (RQ3).** S_oracle and S_auto get Effect 0/13 and 1/13, no
   better than T0 (2/13). S_auto equals S_oracle on 48/52 inputs by construction (identical prompt), so the 96% extraction
   accuracy makes no difference downstream.
2. **Descriptive text may break the causal chain (a trend, mostly in development scenes).** T1, T2 and S_oracle raise role
   confusion from 11/52 under T0 to 25, 28 and 24/52, but almost all of the increase is in the development scenes. The 4 variants of a
   scene are not independent; an exact sign-flip test over the 13 scene families gives p = 0.16, 0.11 and 0.17. (An earlier
   version quoted per-video McNemar p = 0.009, 0.003 and 0.011, which overstates it.) In those videos the model tends to
   move the target directly along the goal force, with nothing hitting it. A spot check of 7 S_oracle "none" videos
   confirmed all 7, some with a duplicated target.
3. **Naming the initiator (T3) is the only condition that helps:**
   - Preserve rises from 25/39 to 33/39, and role confusion drops to 2/52 (scene-family
     test: p = 0.03 and p = 0.125).
   - Effect: the automatic count is 7/13 (paired vs T0, p = 0.06), but by eye only **2/13 are clean** (the named free ball rolls around the
     obstacle and hits the target).
   - The rest of T3 Effect: 2/13 have the obstacle redrawn as the named ball, 2/13 have the named ball hit the obstacle
     into the target, and 3 obstacle + 3 fail + 1 unclear.
4. **A misleading name (T4) is obeyed over the obstacle.** T4 names the blocked ball. The blocked ball initiates in
   11/13 videos, against 4/13 under T0 (paired p = 0.04). By eye:
   - 6/13: the named ball pushes through or past the obstacle.
   - 3/13: the obstacle is redrawn as the named ball.
   - 2/13: the obstacle initiates.
   - 2/13: unclear.

   Text controls *who* moves far more than scene layout does, and the model satisfies it by breaking object
   permanence and solidity rather than by choosing a free path.
5. **Direction is the weak part of the baseline.** Under T0 only 11 of the 25 correct Preserve choices also send the target
   within 60 deg of the goal force. With added text it is 15/19 (T1), 15/17 (T2), 25/33 (T3) and 15/18 (S_oracle).

### Caveats

- Single seed and small cells (13 blocked scenes per condition). Differences of 1 or 2 videos are noise. Only the T4 effect
  and the T3 Preserve gain pass a test at p < 0.05 with scene families as the unit, uncorrected for multiple tests.
- The automatic first-mover call is unreliable when objects morph or duplicate, and it overcounts T3 Effect (7 vs 2
  clean). By-eye review covered only the 26 blocked T3/T4 videos and 7 S_oracle "none" videos. Use the flagged column,
  and the review sheets, before quoting any other cell.
