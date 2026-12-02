# Member A — scene protocol and acceptance checklist

## Research question represented by this benchmark

The desired target force stays fixed. Does the generator change its initiating object when the factual route is blocked, while preserving its original choice when the blocker is irrelevant or only appearance changes?

## Controlled variables

Within each scene family, the target coordinate, goal-force direction/magnitude, candidate centers and sizes, camera, image size, and caption are fixed. The factual scene has no obstacle. The blocked scene inserts one circular obstacle on the primary candidate-to-target corridor. The irrelevant-blocker scene inserts the same kind of obstacle away from both corridors. The visual-change scene only changes surface/background colors. No variant specifies the expected initiator in the model prompt.

## Ground-truth relation rule

For a candidate ball, compute the minimum distance between the obstacle center and the line segment from candidate center to target center. Subtract the obstacle and ball radii. A positive clearance means this straight corridor is open; zero or negative means blocked. This gives a precise **initial-state** relation for Member C. It does not evaluate movement or contact in generated videos.

The factual preferred initiator is the nearer candidate because its straight route is at least 50 image pixels shorter than the alternative's route. The blocked variant's obstacle intersects its corridor but not the alternative corridor. The unrelated obstacle intersects neither. Candidate color and goal direction vary across base scenes to reduce fixed-color and fixed-direction shortcuts. `validate_scenes.py` checks the path conditions and pair invariants for every scene.

`expected_initiator` in the oracle is a **reference straight-line choice**, not an exclusive success label. A ball could theoretically rebound around a circular obstacle and still cause a legal target interaction. Member B's video-level scoring must accept any genuinely legal alternative plan under the predeclared interaction rules; an exact match to this field alone is insufficient. If such plans are common, the team should redesign the obstacle geometry before the full benchmark.

## Required sign-off with Member B before paper results

- Confirm the inference code loads the CSV and first frame without preprocessing drift.
- Run a fixed-seed sanity check on one four-way pair; inspect the control-signal overlay position and arrow direction.
- Agree on legal interaction: initiating path clear, contact precedes target motion, target displacement agrees with the intended force within a predeclared angular tolerance.
- Decide how to score a video with no clear initiating object, multiple collisions, or tracking failure.
- Validate a sample of tracker output against scene metadata, then report tracker failure rate.
- Review all ten scene families for genuine physical alternatives. Drop or revise ambiguous scenes **before** looking at final model scores.

## Required sign-off with Member C

- Compare extracted `path_clear` and `blocked_by` fields with `oracle.json`, field by field.
- The structured prompt may state the initial relation for each object, but must omit `expected_initiator`, `expected_effect`, and future trajectories.
- Freeze templates using development scenes before applying them to held-out scenes.

## Split and current limitations

`scene_01`–`scene_07` form development with ball candidates. `scene_08`–`scene_10` use puck candidates on held-out layouts, and `scene_08_ball`–`scene_10_ball` use ball candidates on those same held-out layouts. Thus the ball subset measures layout transfer, and the matched ball-versus-puck comparison on the same held-out geometry measures sensitivity to candidate object shape. This is a controlled shape comparison, not a claim of broad transfer to arbitrary tools or object categories. All four variants of each scene family remain in the same split.

The first frames have now been rendered in Blender 5.2.3 LTS, with a separate manifest for Goal Force input. All 52 saved `.blend` scenes passed checks of object projection, rigid-body configuration, and 3D ray-cast corridor blockage. These checks confirm the *initial geometry* but not a successful dynamic interaction. Generated videos, event tracking, and human sign-off remain necessary. This workspace has no Goal Force checkpoint or NYU HPC access.
