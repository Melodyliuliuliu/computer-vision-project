"""Synthetic checks of evaluate_colour on the first frames of the blocked scenes, both cameras:
still clip -> nobody moves; one object removed at frame 5 -> only it leaves, at frame 5; one
object darkened at frame 5 -> nobody moves; obstacle darkened at 5 and another object removed at
12 -> only that object leaves, at 12."""
import json, sys
from multiprocessing import Pool
import cv2
import numpy as np
import pandas as pd
import evaluate as E

T = 16


def blocked_inputs(src):
    m = pd.read_csv(src / "gf_inputs" / "manifest.csv")
    for _, r in m[m.variant == "blocked"].iterrows():
        img = cv2.imread(str(next((src / "gf_inputs" / "images").glob(r["name"] + ".*"))))
        yield r["name"], json.loads((src / r["oracle_json"]).read_text()), \
            cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (832, 480), interpolation=cv2.INTER_AREA).astype(np.float32)


def onsets(clip, o):
    E.read = lambda p: clip
    r = E.evaluate_colour(None, o)
    on = json.loads(r["onsets"]) if isinstance(r["onsets"], str) else r["onsets"]
    return {k: x for k, x in on.items() if x is not None}


def recolour(im, m, f=0.25):
    out = im.copy(); out[m] = im[m] * f + np.array([0, 4, 10]); return out


def remove(im, c, r):
    """Paint the object over with the background around it (its shadow outside the disc stays)."""
    h, w = im.shape[:2]
    ring = E.disc(h, w, c, 5 * r) & ~E.disc(h, w, c, 1.5 * r)
    grey = im[ring]; bright = grey.mean(1) > np.median(grey.mean(1)) - 5
    out = im.copy(); out[E.disc(h, w, c, 1.25 * r)] = np.median(grey[bright], 0); return out


def check(job):
    src, name, o, img = job
    H, W = img.shape[:2]
    sx = W / o["image_size_px"][0]
    objs = {k: (np.array(x["center_px"]) * sx, x["radius_px"] * sx) for k, x in o["objects"].items()}
    objs.update({x["id"]: (np.array(x["center_px"]) * sx, x["radius_px"] * sx) for x in o["obstacles"]})
    still = np.stack([img] * T)
    cases = [("still", still, {})]
    for k, (c, r) in objs.items():
        a = still.copy(); a[5:] = remove(img, c, r); cases.append((f"remove {k}", a, {k: 5}))
        b = still.copy(); b[5:] = recolour(img, E.disc(H, W, c, r)); cases.append((f"darken {k}", b, {}))
    dark = recolour(img, E.disc(H, W, *objs["obstacle_1"]))
    for k in ("primary", "alternate"):
        a = still.copy(); a[5:] = dark; a[12:] = remove(dark, *objs[k])
        cases.append((f"darken obstacle, remove {k}", a, {k: 12}))
    out = []
    for label, clip, want in cases:
        got = onsets(clip, o); out.append(got == want)
        if got != want:
            print("FAIL", src, name, label, "want", want, "got", got, flush=True)
    return out


if __name__ == "__main__":
    jobs = [(s, *x) for s in sys.argv[1:] or ["src", "src_oblique"] for x in blocked_inputs(E.HERE / s)]
    with Pool(13) as p:
        res = [x for r in p.imap_unordered(check, jobs) for x in r]
    print(f"{sum(res)}/{len(res)} passed"); sys.exit(not all(res))
