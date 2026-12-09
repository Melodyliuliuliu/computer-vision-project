"""
CPU test of measure_patch.py / plot_patch.py on synthetic videos (no GPU, no Goal Force).

Two "generations" of one scene: in the target T the object `Obj` stands still and `Other`
moves; in the source S `Obj` slides right at 1 px/frame (it stays inside its first-frame box,
where the label is measured). Patched runs:
  half    Obj at 0.5 px/frame      -> T_video strictly between 0 and 1
  same    Obj = source              -> T_video ~ 1
  none    identical to T            -> T_video ~ 0
  self    identical to T, source=T  -> self-check passes
Probe readouts are written into the logs by hand (T_probe = 0.5 / 1 / 0).

Run:  python experiments/patching/measure_selftest.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_patch as mp  # noqa: E402
import plot_patch as pp  # noqa: E402

W, H, NF = 832, 480, 81
FAILS = []
BOX = {"Obj": [0.20, 0.30, 0.40, 0.70], "Other": [0.60, 0.70, 0.40, 0.70]}


def check(ok, msg):
    print(("[ok] " if ok else "[FAIL] ") + msg)
    if not ok:
        FAILS.append(msg)


def texture(h, w, seed):
    r = np.random.RandomState(seed)
    t = cv2.resize(r.randint(0, 255, (h // 6, w // 6)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(t, (5, 5), 0)


def write_video(path, v_obj, v_other):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    tex = {o: texture(int((b[3] - b[2]) * H), int((b[1] - b[0]) * W), i) for i, (o, b) in enumerate(BOX.items())}
    for f in range(NF):
        img = np.full((H, W), 200, np.uint8)
        for o, v in (("Obj", v_obj), ("Other", v_other)):
            b = BOX[o]
            x0 = int(b[0] * W + v * f)
            y0 = int(b[2] * H)
            t = tex[o]
            x1 = min(W, x0 + t.shape[1])
            img[y0:y0 + t.shape[0], x0:x1] = t[:, :x1 - x0]
        vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    vw.release()


def readout(obj, other):
    return {"site": "hi.L36@s15", "pred_log_speed": {"Obj": [obj] * 21, "Other": [other] * 21}}


def main():
    job = {"gen_id": None, "scene_id": "S", "role": "factual", "edit_type": "none", "trigger": "Other",
           "boxes": BOX, "participant": {"Obj": "a", "Other": "b"}, "cond": {"force_x": 0.65, "force_y_top": 0.55}}
    jobs = {g: {**job, "gen_id": g} for g in ("scene__factual__rr", "scene__move__x__cf__rr")}
    T, S = "scene__factual__rr", "scene__move__x__cf__rr"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        (out / "videos").mkdir()
        (out / "logs").mkdir()
        vids = {"T": (0.0, 1.0), "S": (1.0, 1.0), "half": (0.5, 1.0), "same": (1.0, 1.0), "none": (0.0, 1.0)}
        for k, (a, b) in vids.items():
            write_video(out / "videos" / f"{k}.mp4", a, b)
        for g, k, r in ((T, "T", 0.2), (S, "S", 1.2)):
            (out / "logs" / f"record__{g}.json").write_text(json.dumps(
                {"kind": "record", "gen_id": g, "video": str(out / "videos" / f"{k}.mp4"), "probe_readout": readout(r, 0.5)}))
        runs = [("half", S, "speed", 0.7), ("same", S, "full", 1.2), ("none", S, "rand0", 0.2), ("none", T, "speed", 0.2)]
        for k, src, mode, r in runs:
            stem = f"{k}_{mode}_{'self' if src == T else 'pair'}"
            (out / "logs" / f"{stem}.json").write_text(json.dumps(
                {"kind": "patch", "stem": stem, "pair_id": "rq2/move_type/S/x", "edit_type": "move", "source": src,
                 "target": T, "objects": ["Obj"], "mode": mode, "self": src == T,
                 "video": str(out / "videos" / f"{k}.mp4"), "probe_readout": readout(r, 0.5)}))
        rec, objs, res = mp.measure(out, jobs, list(range(1, 21)), 0.03)
        mT = rec.set_index(["gen_id", "object"]).m
        check(mT[(S, "Obj")] - mT[(T, "Obj")] > 0.2, f"source Obj faster than target Obj (d = {mT[(S, 'Obj')] - mT[(T, 'Obj')]:.2f})")
        g = res.set_index("stem")
        check(0.2 < g.loc["half_speed_pair", "T_video"] < 0.9, f"half speed: 0 < T_video < 1 ({g.loc['half_speed_pair', 'T_video']:.2f})")
        check(abs(g.loc["same_full_pair", "T_video"] - 1) < 0.05, f"source copy: T_video ~ 1 ({g.loc['same_full_pair', 'T_video']:.2f})")
        check(abs(g.loc["none_rand0_pair", "T_video"]) < 0.05, f"no change: T_video ~ 0 ({g.loc['none_rand0_pair', 'T_video']:.2f})")
        check(np.allclose(g.loc[["half_speed_pair", "same_full_pair", "none_rand0_pair"], "T_probe"], [0.5, 1, 0]),
              "T_probe from the logged readouts = 0.5 / 1 / 0")
        check(np.isnan(g.loc["half_speed_pair", "others_T"]) and g.loc["half_speed_pair", "others_absd"] < 0.02,
              "Other: same speed in S and T -> others_T NaN, |d| ~ 0")
        check(bool(g.loc["none_speed_self", "self"]) and g.loc["none_speed_self", "self_max_absd"] < 1e-6
              and g.loc["none_speed_self", "self_pixel_mad"] < 1e-6, "self-check: identical video -> 0")
        mp.report(rec, res)
        figs = pp.plot(res, out / "figures")
        check(all(p.exists() for p in figs), f"plot_patch draws {[p.name for p in figs]}")
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
