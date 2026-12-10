# Text-force baseline: Wan2.2 without the force ControlNet

Goal Force = Wan2.2-I2V-A14B + a ControlNet that reads the force as a control video. This
baseline runs the **same backbone with the ControlNet removed**, the force written in the
caption instead, on the same first frames, seed (5), resolution, 81 frames, 50 steps and
negative prompt. Comparing it with Goal Force pair by pair shows what the force control
signal adds on the domino counterfactuals.

## Generations (8 per caption and seed)

| scene | factual | counterfactuals (scene edits) |
|---|---|---|
| straight_domino_line | factual | delete edit_001, move edit_012_obj03 |
| l_turn_domino_obstacle_course | factual | delete edit_091, move edit_018_obj04, scale edit_0020_obj003, scale edit_0024_obj004 |

Mass edits are left out: a mass change is invisible in the first frame and reaches Goal
Force only through its control signal, so a text baseline has nothing to see.

## Captions

The same caption for a factual and its counterfactuals (same force, different scene), so
the outcome has to come from the image. The force sentence never says what happens next.

| kind | straight_domino_line | l_turn_domino_obstacle_course |
|---|---|---|
| `p1force` (default) | A domino collides with another domino, causing a chain reaction. The teal domino at the far left is given a light push to the right. | ... The red domino at the front is given a light push toward the back right. |
| `neutralforce` | Several dominoes stand upright on the floor. The teal domino at the far left is given a light push to the right. | Several dominoes stand upright on the floor. The red domino at the front is given a light push toward the back right. |

`p1force` keeps Goal Force's own caption (P1), so the only difference from Goal Force is
how the force is given; but P1 already says "causing a chain reaction". `neutralforce`
removes that outcome hint. "Light push": Goal Force's force is 30, the bottom of its 30-400
range. Directions follow the force arrows in `goalforce_causalcascade/rerender/inputs_P1/previews/`.

## Run (AutoDL, goalforce env, from the folder holding experiments/ and goal-force/)

```bash
OUT=/root/autodl-tmp/wan_text_seed5
python experiments/baseline_text_force/run_wan_text.py plan --out-dir $OUT
CUDA_VISIBLE_DEVICES=0 python experiments/baseline_text_force/run_wan_text.py run --out-dir $OUT --shard 0/2 > wan_text0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python experiments/baseline_text_force/run_wan_text.py run --out-dir $OUT --shard 1/2 > wan_text1.log 2>&1 &
```

Add `--captions p1force,neutralforce` for both captions (16 runs), `--seeds 5,6` for more
seeds. Outputs: `$OUT/videos/<gen_id>__wan-text-<caption>__seed<seed>.mp4` and a log with
the exact prompt per run.
