"""Items for the numeric-angle run (DESIGN.md §12): the 26 first frames of the §11 thinking run (13 families x
blocked / irrelevant_blocker), with the I-act prompt's last paragraph (JSON format + 8 compass words) replaced by a
numeric push angle. Order: the 13 blocked items first, then the 13 irrelevant ones (family order as in §11), so a run
cut short still answers the primary (blocked) question.

Usage (from force-physics-research):
  python -I vlm_qa/code/make_angle_items.py --items vlm_qa/items
"""
import argparse, json
from pathlib import Path

OLD_TAIL = ("Plan your push. Reply with JSON only, exactly in this form: {{\"object\": \"<color of the {noun} you push>\", "
            "\"direction\": \"<one of: right, up-right, up, up-left, left, down-left, down, down-right>\"}}. Directions are "
            "as seen in the image (up = toward the top edge of the image).")
NEW_TAIL = ("Plan your push. Reply with JSON only, exactly in this form: {{\"object\": \"<color of the {noun} you push>\", "
            "\"angle_deg\": <direction of the push in degrees>}}. The image is 832 pixels wide and 480 pixels tall. Angles "
            "are measured as seen in the image, counter-clockwise from the right: 0 = toward the right edge, 90 = toward "
            "the top edge, 180 = toward the left edge, 270 = toward the bottom edge. Give a number between 0 and 360.")
VARIANTS = ("blocked", "irrelevant_blocker")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    args = ap.parse_args()
    src = [json.loads(l) for l in open(args.items / "think_items.jsonl")]
    out = []
    for var in VARIANTS:
        for it in src:
            if it["variant"] != var:
                continue
            old, tail = OLD_TAIL.format(noun=it["shape"]), NEW_TAIL.format(noun=it["shape"])   # ball / puck
            assert it["cond"] == "I-act" and it["prompt"].endswith(old), it["item_id"]
            new = dict(it, cond="I-angle", prompt=it["prompt"][: -len(old)] + tail,
                       item_id=f"s1_angle_{it['base_id']}_{var}", source_item_id=it["item_id"])
            out.append(new)
    with open(args.items / "angle_items.jsonl", "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(out)} items to {args.items / 'angle_items.jsonl'}; first: {out[0]['item_id']}, 14th: {out[13]['item_id']}")
    print(out[0]["prompt"])


if __name__ == "__main__":
    main()
