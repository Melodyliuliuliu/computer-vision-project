"""Object boxes for B's re-rendered first frames, in the format of C's object_frames.csv (k = 0 rows only),
so that cwm_all35.py can run on them unchanged.

Boxes come from objects_2d.json (projected with the scene camera; x right, y from the BOTTOM) and are converted to
C's normalised, y-down centre/size. Object set, participant and trigger flag are taken from C's labels for the
same generation (objects C did not label, i.e. static decorations, are left out, as in the earlier runs).

Usage (from cwm_d):
  python -I code/make_rr_labels.py
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, H = 832, 480


def main():
    o2d = json.loads((ROOT / "depth2d" / "data" / "objects_2d_rerender.json").read_text())
    labels_c = {}
    for r in csv.DictReader(open(ROOT / "data" / "causalcascade_inputs_main" / "object_frames_c.csv")):
        if int(float(r["k"])) == 0:
            labels_c[(r["gen_id"], r["object"])] = r
    out = ROOT / "data" / "causalcascade_inputs_rerender" / "object_frames_rr.csv"
    cols = ["gen_id", "scene_id", "object", "participant", "is_trigger", "k", "box_cx", "box_cy", "box_w", "box_h"]
    n, missing = 0, []
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for gen, fr in o2d.items():
            names = [k[1] for k in labels_c if k[0] == gen]
            for name in names:
                o = fr["objects"].get(name)
                if o is None:
                    missing.append((gen, name))
                    continue
                x0, yb0, x1, yb1 = o["bbox_xyxy"]
                b = labels_c[(gen, name)]
                w.writerow(dict(gen_id=f"{gen}__rr", scene_id=fr["scene_id"], object=name, participant=b["participant"],
                                is_trigger=b["is_trigger"], k=0, box_cx=(x0 + x1) / 2 / W, box_cy=(H - (yb0 + yb1) / 2) / H,
                                box_w=(x1 - x0) / W, box_h=(yb1 - yb0) / H))
                n += 1
    print(f"wrote {n} rows to {out}; objects labelled by C but absent from the re-render: {missing}")


if __name__ == "__main__":
    main()
