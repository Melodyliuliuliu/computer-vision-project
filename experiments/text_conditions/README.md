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

## Status (2026-12-08)

Generation is still running (Torch 192 + lab 85 videos). Gate (scene_01 blocked, `review/gate_all.png`):
- T0 and T3: the grey obstacle hits the target.
- T4: the obstacle is redrawn as the named cyan ball.

So text has leverage, but partly through identity changes.

Partial T0 baseline (52 videos, not yet reviewed by eye):
- Effect choice 2/13 (strict 1/13). The obstacle initiates in 5/13 blocked videos.
- Preserve choice 25/39 (strict 11/39).
- Role confusion 11/52.

Final tables go in `results/` once all videos are in.
