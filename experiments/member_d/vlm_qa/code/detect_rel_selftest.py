"""Negative controls for the §17 label-free relation extractor (code check, not an experiment; written 2026-12-05).

The extractor (detect_rel.extract + score_relations) should depend only on the detected boxes. On the real outputs of
one model x prompt cell, three versions are scored against A's oracle relations:
  original      the boxes as the model gave them;
  shifted       every box moved +60 units (about 50 px) to the right: the target is then > 20 px from the goal-force
                coordinate, so every row should become no_target;
  no_obstacle   every box whose centre lies within 20 px of a true obstacle is removed: no blocked row may stay right
                (the right ones become missed_block; rows that already failed, e.g. no_target, keep their error) and
                clear rows should not change.
If the extractor read the oracle anywhere, the controls would not move.

Usage (from force-physics-research):
  python -I vlm_qa/code/detect_rel_selftest.py [--model 4b --arm o4]
"""
import argparse, collections, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_neutral import MAXD, centre_radius, parse_dets14  # noqa: E402
from detect_plan import load_scene  # noqa: E402
from detect_rel import extract, load_common, load_runs, score_relations, target_xy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results4b", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--results08", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-0.8b"))
    ap.add_argument("--model", default="4b")
    ap.add_argument("--arm", default="o4")
    args = ap.parse_args()
    man, _, _ = load_common(args)
    runs = load_runs(args)
    tally = {k: collections.Counter() for k in ("original", "shifted", "no_obstacle")}
    for (m, a, b, v), (it, text) in sorted(runs.items()):
        if m != args.model or a != args.arm:
            continue
        orc, _ = load_scene(args.a_package, man, it)
        tgt = target_xy(args.a_package, man, b, v)
        dets = parse_dets14(text)
        obst = [o["center_px"] for o in orc["obstacles"]]
        versions = {
            "original": dets,
            "shifted": [(lab, [box[0] + 60, box[1], box[2] + 60, box[3]]) for lab, box in dets],
            "no_obstacle": [(lab, box) for lab, box in dets
                            if not any(math.dist(centre_radius(box)[0], c) <= MAXD for c in obst)],
        }
        for name, d in versions.items():
            for r in score_relations(extract(d, tgt), orc):
                row_kind = "blocked" if not r["oracle_clear"] else "clear"
                tally[name][(row_kind, r["error"])] += 1
    print(f"model {args.model}, prompt {args.arm}: rows by (oracle row kind, extractor outcome)")
    for name, t in tally.items():
        print(f"  {name:12s} " + ", ".join(f"{k[0]}/{k[1]} {n}" for k, n in sorted(t.items())))
    n_blk = sum(n for k, n in tally["original"].items() if k[0] == "blocked")
    n_clr = sum(n for k, n in tally["original"].items() if k[0] == "clear")
    shift_ok = tally["shifted"] == collections.Counter({("blocked", "no_target"): n_blk, ("clear", "no_target"): n_clr})
    # every blocked row the original boxes got right must turn into missed_block, and none may stay right
    blk_ok = (tally["no_obstacle"][("blocked", "ok")] == 0
              and tally["no_obstacle"][("blocked", "missed_block")] >= tally["original"][("blocked", "ok")])
    clr_keys = {k for t in (tally["original"], tally["no_obstacle"]) for k in t if k[0] == "clear"}
    clr_ok = all(tally["no_obstacle"][k] == tally["original"][k] for k in clr_keys)
    print(f"shifted -> all no_target: {shift_ok}; obstacle removed -> no blocked row still right, the right ones "
          f"become missed_block: {blk_ok}; clear rows unchanged: {clr_ok}")


if __name__ == "__main__":
    main()
