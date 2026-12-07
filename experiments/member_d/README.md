# Member D: CWM supplementary experiments and VLM planners

Member D owns two parts, each on its own branch:

| Branch | Folder | Part |
|---|---|---|
| `part-d-cwm` | `cwm_d/` | CWM supplementary experiments (the 10-29 plan's D) |
| `part-d-vlm` | `vlm_qa/` | VLM planners (VQA) |

This README and the four `D_*.md` documents are kept identical on both branches, so the two branches can be merged in either order without conflicts. The documents cover both parts: a path under the other part's folder is on the other branch.

- **CWM supplementary experiments**:
  - displacement prompts for a counterfactual world model (CWM);
  - motion completion in unprompted regions;
  - small controls;
  - a cross-model comparison with Goal Force;
  - presentation material.
- **VLM planners (VQA)**: small open vision-language models choose which ball to push in A's blocked-path scenes. Also: how precisely the push must be aimed, and a "detect, then compute" reference pipeline.

Each experiment's hypotheses and decision rules were written down before it ran (`cwm_d/depth2d/DESIGN.md`, `vlm_qa/DESIGN.md`). Exploratory and post hoc analyses are marked as such.

**Language.** D's working copies are in Chinese. Everything on these branches (documents, result files, code comments and output strings) is an English translation made on 2026-12-06 (the additions of 2026-12-07 were translated on 2026-12-07). Translated code differs from the original only in strings and comments, and every translated document was checked to contain the same numbers as the original. The pre-registrations were written in Chinese before the experiments ran; if a translated DESIGN.md and the Chinese original ever disagree, the Chinese original is binding (available from D).

## Start here
| File | What it is |
|---|---|
| `D_PAPER_SECTION.md` | English draft of the supplementary section: X.1 CWM vs Goal Force, X.2 CWM 2D vs 3D, X.3–X.4 VLM planners, X.5 implications; Tables X and Y, figure captions, limitations |
| `D_CONCLUSIONS.md` | Synthesis: every conclusion with its evidence, status and source file |
| `D_PRESENTATION.md` | Five-slide outline with the visuals to use |
| `D_AGENT_LOG.md` | Agent Log entries for the appendix |

## Layout
All paths in the docs are relative to this folder.

```
cwm_d/                      branch part-d-cwm
  README.md                 setup and how to run
  code/                     CWM on the 35 CausalCascade inputs, cross-model comparison, presentation GIFs
  depth2d/                  controlled study: 2D adjacency vs 3D contact
    DESIGN.md               pre-registration (rounds 1 and 2)
    code/  results/
  results/1203/             CausalCascade runs, cross-model comparison (FINDINGS.md has the 12-06 corrections)
  results/1206/             post hoc check of Goal Force edit effects; presentation GIFs
vlm_qa/                     branch part-d-vlm
  README.md                 setup and how to run
  DESIGN.md                 pre-registrations §1–§23
  FINDINGS.md               results and interpretation
  code/  items/  results/1204/  results/1205/  results/1207/
  results/smoke_1207_gemma/ Gemma smoke test (the box convention used by DESIGN §21)
  handoff_1204_fp/          optional input CSVs for running Goal Force on the VLM-chosen actions
```

## Not included (size or source)
- **CWM**: the official code (neuroailab/cwm_dynamics @ c3a4d6a) and weights. `cwm_d/README.md` says where they go.
- **Rendered frames, CWM predictions and optical flow**: about 2.5 GB locally; the scripts regenerate them.
- **Team inputs and labels**:
  - copies of the team's Goal Force inputs: `experiments/goalforce_causalcascade/inputs` on main @ d6a4156;
  - C's per-object labels: `object_frames.csv` on part-c-probing @ ce6f4c0.
  - The cross-model code expects the labels at `cwm_d/data/causalcascade_inputs_main/object_frames_c.csv`.
- **VLM weights**: `vlm_qa/code/download_models.py`; versions in `vlm_qa/models/MODELS.md`.
- **Bullet job lists, raw outputs and run logs** (`vlm_qa/results/1207/bullet/jobs_*.jsonl`, `out_*.jsonl`, `run_*.log`; 4–8 MB each): `bullet_windows.py jobs` regenerates the job lists, and `run_bullet.sh` reruns the pushes in about 30 minutes on a CPU. The summary tables (`bullet_*.csv`, `RESULTS_BULLET.md`) are included.
- **Item images**: A's first frames from A's scene package, and the depth2d renders.
- **Human-baseline images and answer key**: ask D. The answer key must not reach the raters.

This is a sanitised copy of D's working folder: local absolute paths were made relative, and teammates are referred to by role letter.
