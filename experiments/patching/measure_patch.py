"""
Measure pair patching with probing's own quantities.

For each generation of the record stage and each patched run, per participant object
(make_labels.labels_for: Farneback flow in the first-frame box, the label the probe was
trained on):
  m   mean log(1+speed) over latent frames 1-20 (--frames) in the VIDEO
  r   mean probe prediction over the same frames at hi.L36@s15 during the run

Transfer of a patched run (source S, target T, patched objects O):
  T_video = (m_patched - m_T) / (m_S - m_T)   on the patched object(s)    0 = target, 1 = source
  T_probe = (r_patched - r_T) / (r_S - r_T)   same, for the probe readout (the patch writes
                                              exactly what the probe reads, so ~1 for speed /
                                              full; ~0 for rand: checks the mechanism)
  others_T     mean T_video over the participants NOT patched whose own source-target
               difference is >= --eps (does the change propagate to other objects?)
  others_absd  mean |m_patched - m_T| over the participants not patched
m_S, m_T, r_S, r_T come from the record-stage videos and logs (same seed, same pipeline).
Objects with |m_S - m_T| < --eps get NaN.

Self-check runs (source = target): max |m_patched - m_T| over objects and the mean pixel
difference to the record video, both should be ~0.

Reading:
  speed T_video >> rand T_video ~ 0     the model uses the probe's direction for speed
  speed close to full                   the speed of that object is carried by U
  T_probe ~ 1 but T_video ~ 0           the readout changed, the generated motion did not
  others_T > 0                          the change reaches objects that were not patched

Usage:
    python experiments/patching/measure_patch.py --out-dir $OUT
writes <out>/record_summary.csv, patch_objects.csv, patch_summary.csv and prints tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probing"))
from common import GF_EXP, load_jobs  # noqa: E402
import make_labels as ml  # noqa: E402
from patcher import parse_range  # noqa: E402

LABELS = HERE.parent / "probing" / "results_rr" / "labels" / "object_frames.csv"


def transfer(x, src, tgt, eps):
    den = src - tgt
    return float((x - tgt) / den) if abs(den) >= eps else float("nan")


def video_measure(job, video, frames):
    """{object: mean log(1+speed) over frames} for the participants."""
    rows, _, _ = ml.labels_for(job, video)
    df = pd.DataFrame(rows)
    df = df[df.k.isin(frames) & (df.participant != "bystander")]
    return df.assign(ls=np.log1p(df.speed)).groupby("object").ls.mean().to_dict()


def readout_measure(log, frames):
    pr = (log.get("probe_readout") or {}).get("pred_log_speed") or {}
    return {o: float(np.mean([v[k] for k in frames if k < len(v)])) for o, v in pr.items()}


def find_video(path, out_dir):
    p = Path(path)
    return p if p.exists() else out_dir / "videos" / p.name


def pixel_mad(a, b):
    va, vb = ml.read_video(a).astype(np.float32), ml.read_video(b).astype(np.float32)
    n = min(len(va), len(vb))
    return float(np.abs(va[:n] - vb[:n]).mean())


def measure(out_dir, jobs, frames, eps, labels=None):
    logs = [json.loads(p.read_text()) for p in sorted((out_dir / "logs").glob("*.json"))]
    recs = {lg["gen_id"]: lg for lg in logs if lg.get("kind") == "record"}
    patches = [lg for lg in logs if lg.get("kind") == "patch"]
    base = {}
    rec_rows = []
    for g, lg in recs.items():
        v = find_video(lg["video"], out_dir)
        m = video_measure(jobs[g], v, frames)
        r = readout_measure(lg, frames)
        base[g] = {"m": m, "r": r, "video": v}
        for o in m:
            rec_rows.append({"gen_id": g, "object": o, "m": m[o], "r": r.get(o, np.nan)})
    rec_df = pd.DataFrame(rec_rows)
    if labels is not None and not rec_df.empty:
        lab = labels[labels.k.isin(frames)]
        pl = lab.assign(ls=np.log1p(lab.speed)).groupby(["gen_id", "object"]).ls.mean().rename("m_probing")
        rec_df = rec_df.merge(pl.reset_index(), on=["gen_id", "object"], how="left")
        rec_df["m_vs_probing"] = rec_df.m - rec_df.m_probing

    obj_rows, run_rows = [], []
    for lg in patches:
        s, t = lg["source"], lg["target"]
        if t not in base or s not in base:
            print(f"skip {lg['stem']}: record of {t if t not in base else s} missing")
            continue
        v = find_video(lg["video"], out_dir)
        if not v.exists():
            print(f"skip {lg['stem']}: video missing")
            continue
        m = video_measure(jobs[t], v, frames)
        r = readout_measure(lg, frames)
        bt, bs = base[t], base[s]
        O = set(lg["objects"])
        for o in m:
            mT, mS = bt["m"].get(o, np.nan), bs["m"].get(o, np.nan)
            rT, rS = bt["r"].get(o, np.nan), bs["r"].get(o, np.nan)
            obj_rows.append({"stem": lg["stem"], "pair_id": lg["pair_id"], "source": s, "target": t,
                             "mode": lg["mode"], "self": lg["self"], "object": o, "patched": o in O,
                             "is_trigger": o == jobs[t]["trigger"],
                             "m_T": mT, "m_S": mS, "m_patched": m[o], "d_video": m[o] - mT,
                             "T_video": transfer(m[o], mS, mT, eps),
                             "r_T": rT, "r_S": rS, "r_patched": r.get(o, np.nan),
                             "T_probe": transfer(r.get(o, np.nan), rS, rT, 1e-3)})
        od = pd.DataFrame([x for x in obj_rows if x["stem"] == lg["stem"]])
        pat, oth = od[od.patched], od[~od.patched]
        row = {"stem": lg["stem"], "pair_id": lg["pair_id"], "edit_type": lg.get("edit_type"),
               "direction": f"{s.split('__', 1)[1].removesuffix('__rr')} -> {t.split('__', 1)[1].removesuffix('__rr')}",
               "source": s, "target": t, "objects": "+".join(lg["objects"]), "mode": lg["mode"], "self": lg["self"],
               "m_T": pat.m_T.mean(), "m_S": pat.m_S.mean(), "m_patched": pat.m_patched.mean(),
               "T_video": pat.T_video.mean(), "T_probe": pat.T_probe.mean(),
               "others_T": oth.T_video.mean() if oth.T_video.notna().any() else np.nan,
               "others_absd": oth.d_video.abs().mean() if len(oth) else np.nan,
               "n_others_T": int(oth.T_video.notna().sum())}
        if lg["self"]:
            row["self_max_absd"] = float(od.d_video.abs().max())
            row["self_pixel_mad"] = pixel_mad(v, bt["video"])
        run_rows.append(row)
    return rec_df, pd.DataFrame(obj_rows), pd.DataFrame(run_rows)


def mode_group(m):
    return "rand" if str(m).startswith("rand") else m


def report(rec_df, runs):
    pd.set_option("display.width", 220)
    if not rec_df.empty and "m_vs_probing" in rec_df:
        dev = rec_df.m_vs_probing.abs().max()
        print(f"record videos vs probing's labels (same seed): max |m - m_probing| = {dev:.3f}"
              + ("   <- generations differ from probing's; check seed / pipeline" if dev > 0.02 else ""))
    if runs.empty:
        print("no patch runs measured")
        return
    sc = runs[runs["self"]]
    for _, r in sc.iterrows():
        ok = r.self_max_absd < 0.01 and r.self_pixel_mad < 1.0
        print(f"self-check {r['mode']:5s}: max |d m| {r.self_max_absd:.4f}, pixel MAD {r.self_pixel_mad:.3f}/255"
              f"  {'OK' if ok else '<- patch hook changes the run'}")
    pr = runs[~runs["self"]].copy()
    if pr.empty:
        return
    pr["dir"] = pr.pair_id.str.replace("rq2/", "") + "  " + pr.direction + "  @" + pr.objects
    print("\nT_video per run (0 = target, 1 = source):")
    print(pr.pivot_table(index="dir", columns="mode", values="T_video", aggfunc="first").round(2).to_string())
    print("\nT_probe per run (readout at the probe's site):")
    print(pr.pivot_table(index="dir", columns="mode", values="T_probe", aggfunc="first").round(2).to_string())
    pr["group"] = pr["mode"].map(mode_group)
    agg = pr.groupby("group").agg(n=("T_video", "size"), T_video=("T_video", "mean"), T_video_sd=("T_video", "std"),
                                  T_probe=("T_probe", "mean"), others_T=("others_T", "mean"),
                                  others_absd=("others_absd", "mean"))
    print("\nby mode (mean over runs):")
    print(agg.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--frames", default="1-20")
    ap.add_argument("--eps", type=float, default=0.03, help="min |m_S - m_T| for a transfer ratio")
    a = ap.parse_args()
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    labels = pd.read_csv(a.labels) if a.labels.exists() else None
    rec_df, objs, runs = measure(a.out_dir, jobs, parse_range(a.frames), a.eps, labels)
    rec_df.to_csv(a.out_dir / "record_summary.csv", index=False)
    objs.to_csv(a.out_dir / "patch_objects.csv", index=False)
    runs.to_csv(a.out_dir / "patch_summary.csv", index=False)
    report(rec_df, runs)
    print(f"\nwrote {a.out_dir / 'patch_summary.csv'}, patch_objects.csv, record_summary.csv")


if __name__ == "__main__":
    main()
