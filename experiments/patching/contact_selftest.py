"""
CPU test of contact-region patching (contact_run.py, measure_contact.py). No GPU.

Checks
  1. regions on the real straight_domino_line boxes: the contact region covers Wood2 and
     the gap, touches no token of Purple or of any other object (factual and cf boxes);
     the control region overlaps no object; contact window from the labels = 7-10;
     no region contains latent frame 0
  2. the record cache (union of region tokens) covers every region; CachedPatcher in full
     mode on a region writes the source's tokens there, leaves every other token alone,
     only on window steps and the cond pass
  3. measure_contact on synthetic videos: a downstream object that copies the source's
     motion gets T_video ~ 1 and the source's onset; one that stays gets T ~ 0, onset NaN;
     self run: pixel MAD 0; probe-readout transfer from the logs (T_probe, T_probe_win)

Run:  python experiments/patching/contact_selftest.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probing"))
import contact_run as cr  # noqa: E402
import measure_contact as mc  # noqa: E402
import measure_selftest as ms  # noqa: E402
from common import load_jobs  # noqa: E402
from patcher import CachedPatcher  # noqa: E402
from regions import LAT_F, TOK_H, TOK_W, object_slices, rect_mask  # noqa: E402

FAILS = []


def check(ok, msg):
    print(("[ok] " if ok else "[FAIL] ") + msg)
    if not ok:
        FAILS.append(msg)


def test_regions():
    a = cr.parse_args(["plan", "--out-dir", tempfile.mkdtemp()])
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    regions, runs = cr.build(a, jobs)
    rect, fr = regions["contact"]
    m = rect_mask(rect, [1])[1]
    sf, sc = object_slices(jobs[a.factual]["boxes"]), object_slices(jobs[a.cf]["boxes"])
    check((rect_mask(sf["Domino_Wood2"], [1])[1] & ~m).sum() == 0, "1a contact region contains Wood2's factual box")
    touch = sorted({o for g in (sf, sc) for o, s in g.items() if o != "Domino_Wood2" and (rect_mask(s, [1])[1] & m).any()})
    check(touch == [], f"1b contact region touches no other object {touch}")
    cm = rect_mask(regions["control"][0], [1])[1]
    touch_c = sorted({o for g in (sf, sc) for o, s in g.items() if (rect_mask(s, [1])[1] & cm).any()})
    check(touch_c == [], f"1c control region touches no object {touch_c}")
    check(cm.sum() == m.sum(), "1d control region has the contact region's size")
    check((fr[0], fr[-1]) == (7, 10), f"1e contact window from the labels = 7-10 (got {fr[0]}-{fr[-1]})")
    check(all(0 not in f for _, f in regions.values()), "1f no region contains latent frame 0")
    dirs = {(r["source"], r["target"]) for r in runs}
    check(dirs == {(a.factual, a.cf), (a.cf, a.factual)} and len(runs) == 6, "1g both directions x 3 regions")
    return regions


class Site(nn.Module):
    def forward(self, x):
        return x


def test_patcher(regions):
    full_idx = np.unique(np.concatenate([cr.region_idx(regions, n) for n in regions]))
    check(all(np.isin(cr.region_idx(regions, n), full_idx).all() for n in regions), "2a record cache covers every region")
    N, D = LAT_F * TOK_H * TOK_W, 6
    torch.manual_seed(0)
    src_stream = torch.randn(1, N, D)
    cache = {"full": {"3_0": src_stream[0, torch.as_tensor(full_idx)].clone()}, "full_idx": full_idx,
             "proj": {"3_0": torch.zeros(N, 3)}, "basis": np.eye(D, 3, dtype=np.float32)}
    blocks = nn.ModuleList([Site(), Site()])
    idx = cr.region_idx(regions, "contact")
    p = CachedPatcher(torch, blocks, 1, [3], idx, cache, "full", ["speed", "rand0", "rand1"], "cond")
    tgt = torch.randn(1, N, D)
    outs = {}
    for step, call in ((2, 0), (3, 0), (3, 1)):
        p.counter.step, p.counter.call = step, call
        outs[(step, call)] = _run(blocks, tgt)
    o = outs[(3, 0)][0]
    check(torch.equal(o[torch.as_tensor(idx)], src_stream[0, torch.as_tensor(idx)]), "2b region tokens = source's")
    rest = np.setdiff1d(np.arange(N), idx)
    check(torch.equal(o[torch.as_tensor(rest)], tgt[0, torch.as_tensor(rest)]), "2c all other tokens untouched")
    check(torch.equal(outs[(2, 0)], tgt) and torch.equal(outs[(3, 1)], tgt), "2d no change off the window or on the uncond pass")
    p.remove()


def _run(blocks, x):
    seen = {}
    h = blocks[1].register_forward_hook(lambda m, i, out: seen.setdefault("x", i[0]))
    blocks[1](x.clone())
    h.remove()
    return seen["x"]


def test_measure():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        (out / "videos").mkdir()
        (out / "logs").mkdir()
        base_job = {"scene_id": "S", "role": "factual", "edit_type": "none", "trigger": "Other", "boxes": ms.BOX,
                    "participant": {"Obj": "purple", "Other": "wood"}, "cond": {"force_x": 0.65, "force_y_top": 0.55}}
        F, C = "scene__factual__rr", "scene__move__x__cf__rr"
        jobs = {g: {**base_job, "gen_id": g} for g in (F, C)}
        vids = {"rec_F": (1.0, 1.0), "rec_C": (0.0, 1.0), "ins": (1.0, 1.0), "none": (0.0, 1.0)}
        for k, (a_, b_) in vids.items():
            ms.write_video(out / "videos" / f"{k}.mp4", a_, b_)
        def ro(obj):                                   # probe readout: Obj's level, flat over frames
            return {"pred_log_speed": {"Obj": [obj] * 21, "Other": [0.3] * 21}}
        for g, k, r in ((F, "rec_F", 0.8), (C, "rec_C", 0.0)):
            (out / "logs" / f"record__{g}.json").write_text(json.dumps(
                {"kind": "record", "gen_id": g, "video": str(out / "videos" / f"{k}.mp4"), "probe_readout": ro(r)}))
        for stem, src, tgt, vid, r in (("ins", F, C, "ins", 0.4), ("none", F, C, "none", 0.0),
                                       ("self", C, C, "rec_C", 0.0)):
            (out / "logs" / f"{stem}.json").write_text(json.dumps(
                {"kind": "patch", "stem": stem, "source": src, "target": tgt, "self": src == tgt,
                 "region": "contact", "region_frames": [7, 10], "video": str(out / "videos" / f"{vid}.mp4"),
                 "probe_readout": ro(r)}))
        df = mc.measure(out, jobs, list(range(1, 21)), 0.03, strips=True)
        g = df.set_index(["stem", "object"])
        check(abs(g.loc[("ins", "Obj"), "T_video"] - 1) < 0.1, f"3a copied motion: T {g.loc[('ins', 'Obj'), 'T_video']:.2f} ~ 1")
        check(g.loc[("ins", "Obj"), "onset_patched"] == g.loc[("ins", "Obj"), "onset_S"], "3b copied motion: onset = source's")
        check(abs(g.loc[("none", "Obj"), "T_video"]) < 0.1 and pd.isna(g.loc[("none", "Obj"), "onset_patched"]),
              "3c no motion: T ~ 0, onset NaN")
        check(g.loc[("self", "Obj"), "self_pixel_mad"] == 0, "3d self run: pixel MAD 0")
        check(g.loc[("ins", "Obj"), "direction"] == "factual -> cf", "3e direction label")
        check((out / "strips" / "ins.png").exists(), "3f strip written")
        check(abs(g.loc[("ins", "Obj"), "T_probe"] - 0.5) < 1e-6 and abs(g.loc[("ins", "Obj"), "T_probe_win"] - 0.5) < 1e-6,
              "3g probe readout transfer: 0.5 for a readout halfway between target and source")
        check(abs(g.loc[("none", "Obj"), "T_probe"]) < 1e-6, "3h unchanged readout: T_probe 0")
        mc.report(df)


def main():
    regions = test_regions()
    test_patcher(regions)
    test_measure()
    print(f"\n{'ALL OK' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
