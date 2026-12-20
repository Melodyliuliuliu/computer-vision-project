# Appendix: Agent Log (activation patching and steering)

This log covers the activation-patching and steering part of the project
(`experiments/patching/`, `experiments/probing/steer_run.py`, `measure_steer.py`,
`experiments/baseline_text_force/`).

## 1. Tooling and division of work

**Tooling.** Claude (Anthropic, Claude Opus model) in the claude.ai app, working in a
cloud Linux sandbox with a clone of our repository. The sandbox had no GPU and no access
to our GPU machine. From it the agent could read and write code, run CPU tests and dry
runs, commit and push to our branch (`steering-activation-patching`), search the web for
related work, and edit our Google Slides deck through a connector. All generation ran on
our own GPU machine with 2 × A100 80 GB, which only we operated.

**What we did.**
- Designed the research topic and questions.
- Designed the experiments.
- Ran the experiments: every GPU job, including the environment and runs on our GPU
  machine.
- Designed the follow-up experiments from each round of results.
- Analysed the results: we watched the generated videos, checked the numbers against
  them, and decided which claims went into the analysis.

**What the agent did.**
- Implemented our designs as code:
  - patching: plan / record / patch stages, activation recorder and patcher hooks,
    token-region helpers;
  - measurement and plotting scripts;
  - the steering dose-response sweep;
  - contact-region patching;
  - the text-force baseline.
- Wrote the CPU self-tests for that code.
- Suggested design options when we asked, searched related work, and drafted write-ups
  of the results we sent back.
- Wrote the run commands for us to execute.

The agent never saw a GPU result except through what we uploaded (CSVs, figures, frame
strips, videos), so every result passed through us before it was interpreted.

## 2. Where it failed

### Bugs it introduced

| bug | how it showed | caught by |
|---|---|---|
| In the plan stage, the pair-deduplication key used `g.object.iloc[0] and ...` (a truthiness test, not a key) | wrong deduplication of mirrored pairs | before the GPU runs; fixed to use the scene id |
| The full-token cache was always stored in bf16, whatever the stream's dtype | a full patch of a run onto itself did not reproduce the run exactly | its CPU self-test (written before any GPU run); cache now keeps the stream's dtype |
| Measurement self-test used a synthetic motion faster than the box | measured speed was not monotone in true speed | the measurement self-test; the test itself was wrong, not the measure |
| Moving old scripts into `archive_gt_end/` broke their relative paths | path errors | before the GPU runs; paths fixed |
| `measure_steer.py` assumed every scene has a pushed ground-truth rollout | `KeyError: 'rebuilt_pushed'` on our GPU machine after the GPU runs had finished (ball_drop and simple_platform have none) | us, on the real data; the CPU tests had only scenes with a rollout |
| Contact patching assumed bare scene ids; the real ids are `Domino_Series/straight_domino_line` | plan stage crashed | dry run on the real input files |
| An automated text edit while refactoring `measure_contact.py` spliced code into the wrong function | broken file | syntax check; file rewritten and re-tested |

The pattern: bugs in the core intervention code were caught by tests written before the
GPU runs. The bugs that reached the GPU stage were assumptions about the data (which
scenes have a ground-truth rollout, how scene ids are spelled), which the synthetic tests
did not cover.

### Approaches it got wrong

- **The first patching design answered a different question.** The agent's first design
  wrote ground-truth (re-rendered) activations into Goal Force's failed generations, to
  "repair" the last domino in the chain. We stopped this: it was not tied to the probing
  result and had drifted from the counterfactual question. The redesign (factual vs
  counterfactual pairs from Goal Force's own generations, at the probe's site) came from
  us.
- **The outcome label was chosen without checking what it counts.** The video speed label
  (mean optical flow in an object's first-frame box) was reused from probing as the
  patching outcome. It counts any neighbour that falls into the box. This produced three
  false effects (next section). The agent did not flag the risk until the videos
  contradicted the numbers.
- **It proposed patching "latent frame 0".** That frame is the input image, which the
  patch never touches. It corrected this when we asked what the frames meant.
- **It did not anticipate run-to-run nondeterminism.** Regenerating the ball_drop mass
  pair flipped which video was faster (0.33 → 0.48 vs 0.50 → 0.40), so the pair had to be
  dropped after the runs.

### Things it confidently asserted that were false

1. **"The full patch propagated downstream: Purple.001 moved too (T = 0.83)."** This was
   written into `ANALYSIS.md` and pushed. One of us watched the video and said that,
   physically, Purple.001 should not move. Frame by frame, Purple.001 never moves: the
   fallen Purple lies inside its first-frame box. The claim was retracted. The video
   showed something else instead (a fragment flying across the gap), which became
   finding 4.
2. **"Wood2 slowed in the reverse direction (T = 1.04)."** In the video, Wood2 falls
   normally. Same artifact.
3. **"In the insert-cause contact run Purple probably really fell (onset at latent 9, as
   in the factual)."** The frame strips show Purple standing throughout; the onset came
   from the incoming domino entering Purple's box. The agent had to retract this one turn
   later.

The false claims share one cause: a number was interpreted before the video it measures
was watched. Every one was caught by a person looking at frames.

## 3. What we diagnosed or built by hand, and how we verified the result

**Diagnosed by hand.**
- **Reading the videos.** We watched the full-patch, contact and record videos frame by
  frame. This is how the three false propagation claims were found, and how the
  qualitative findings (fabricated fragment, duplicate domino, Purple falling with
  nothing touching it) were established. For whether an object falls, the frames are the
  ground truth and override the box-flow number.
- **The research direction.** We redirected the first design, chose contact-region
  patching (swap the cause, leave the effect) after asking why the effect object rather
  than the contact region was being patched, and cut scope where time was short (one
  caption for the baseline, early-frame patching deferred).
- **Questioning the interpretation.** We asked:
  - whether a full patch working means the model "uses speed" (it does not: only the
    whole token works);
  - what exactly is replaced, at which steps and frames.
  Each question changed what the report claims.
- **Running the infrastructure.** We ran conda setup, sharding the runs over two GPUs,
  background jobs that survive disconnects and monitoring logs. When GitHub was blocked,
  we moved code by heredoc or by uploading archives.

**How we established that the system works.**
- **CPU tests before any GPU run.** The pair patcher was tested with a stand-in model and
  the real flow-matching scheduler (21 checks):
  - the hook changes only the chosen tokens, only on the chosen steps, and only on the
    conditional pass;
  - the speed mode changes only the component along U;
  - a full patch of a run onto itself is exact.

  The measurement was tested on synthetic videos with known speeds (8 checks). The
  contact-region code was tested on the real scene boxes and synthetic videos (17
  checks):
  - the region contains no token of Purple or any other object;
  - the control region overlaps nothing;
  - a region patch leaves every other token untouched.
- **Dry runs on the real inputs before each GPU stage.**
- **Evidence that the write lands.** The probe readout moves fully to the source's value
  under the speed patch (T_probe = 1.00). The null effect on the video is therefore not a
  failed write.
- **Negative controls.**
  - Random directions under the same patch and steering: T ≈ 0.08, and the probe readout
    does not move.
  - A same-size control region in the contact runs: the video matches the unpatched run.
- **Positive control.** The full-token patch changes the video (T = 0.57). The hook is
  therefore live, and an effect is detectable at this site.
- **Self-check on the GPU.** Writing the cf's own region back into the cf reproduces the
  cf record video.
- **Reproducibility check.** Every record run was compared with the probing generation it
  should reproduce. The pair whose contrast flipped was excluded.
- **Claims tied to frames.** Every statement about an object falling is backed by a frame
  strip in the repository. Values contradicted by the frames are listed as corrections.

**What we did not establish.**
- The results are one seed, and the frame-level evidence comes from one scene pair.
- The intervention is at one layer and one step window, so the report does not claim
  when the outcome is decided or that speed is unused everywhere in the model.

**What we learned about where the agent breaks.**
- It was reliable at turning a precise design into tested code.
- It was unreliable at the step between a number and a claim. It interpreted metrics
  fluently and with confidence, including metrics that did not measure what it said they
  did.
- Errors were not caught by asking it to re-check its reasoning. They were caught by:
  - looking at the raw output (the videos);
  - controls built into the design (random directions, control region, self-check);
  - questions about what exactly an operation does.
