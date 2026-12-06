"""Items for the thinking verification run (DESIGN.md §11): the study 1 I-act items of the blocked and
irrelevant_blocker variants (13 + 13), unchanged, interleaved by family (blocked first) so that a run cut short still
leaves complete pairs.

Usage (from force-physics-research):
  python -I vlm_qa/code/make_think_items.py --items vlm_qa/items
"""
import argparse, json
from pathlib import Path

VARIANTS = ("blocked", "irrelevant_blocker")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    args = ap.parse_args()
    act = [json.loads(l) for l in open(args.items / "s1_items.jsonl")]
    act = [it for it in act if it["cond"] == "I-act" and it["variant"] in VARIANTS]
    fams = list(dict.fromkeys(it["base_id"] for it in act))
    by = {(it["base_id"], it["variant"]): it for it in act}
    out = [by[(f, v)] for f in fams for v in VARIANTS]
    with open(args.items / "think_items.jsonl", "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(out)} items ({len(fams)} families x {len(VARIANTS)} variants) to {args.items / 'think_items.jsonl'}")


if __name__ == "__main__":
    main()
