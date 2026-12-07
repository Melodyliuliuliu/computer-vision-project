# Ground-truth videos for patching

Put the physics ground-truth rollout here as

    straight_domino_line__factual.mp4

(`patch_run.py` and `measure_patch.py` look for `<gen-id without __rr>.mp4`; any other path
can be given with `--gt-video`.)

Requirements (see `../README.md`, "GT video requirements"):

* 81 frames, 832 × 480, covering the same time span as a Goal Force generation (81 frames at 15 fps);
* frame 0 = the conditioning image `rerender/inputs_P1/straight_domino_line__factual__rr.png`
  (`patch_run.py check-gt` reports the difference);
* the same push as the generation (`straight_domino_line__factual__rr.csv`: force on Domino_Teal),
  all five dominoes falling (`rerender/stability.json`, `rebuilt_pushed`).
