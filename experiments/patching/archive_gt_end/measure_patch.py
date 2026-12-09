"""
Measure what patching did. Three groups of metrics (formulas: README.md, "Metrics"):

  1. Recovery   how far the last domino falls, normalised between the failing baseline of
                the same seed (0) and the GT video (1):
                  R_speed  m = mean log(1+speed) of the flow in the end domino's zone
                  R_tilt   m = tilt of the end domino over the last --tail frames (deg)
                  R_pix    from the pixel error vs GT in the end zone over the last frames
  2. Validity   did it fall in causal order (transported) or on its own (copied)?
                  COA      fraction of the 4 neighbouring pairs that start moving in order
                  O_e      1 if the end starts moving after its upstream neighbour
                  lag_err  |(t_end - t_prev) - (same in GT)|, pixel frames
  3. Specificity  did the patch change only what had to change?
                  change map D_AB(x) = mean_t |g_A - g_B| ; Delta_p = D(patched, baseline) > th,
                  Delta* = D(GT, baseline) > th, P = outside dilate(Delta*)
                  IoU_eff, prec, rec (Delta_p vs Delta*) ; IoU_pres ((not Delta_p) vs P)
                  at --theta-delta, plus the mean over --theta-sweep (AUC-like)
  4. Probe vs video  (link to probing) the probe's readout recorded by patch_run.py at
                  hi.L36@s15 - predicted log(1+speed) per domino, mean over latent frames
                  1-20 - next to the same quantity measured from the video in the domino's
                  box (the probe's training label):
                  probe_end / video_end_box, probe_upstream / video_upstream_box,
                  R_probe = recovery of probe_end (baseline 0, probe on the GT path 1;
                  the GT-path readout comes from check-gt)

The end domino is measured in its LANDING ZONE Z_e = [x1, x1 + h] x [y0, y1] (right of its
first-frame box, one domino height wide), not in its box B_e: in a failure the upstream
domino falls onto the end domino and enters B_e while the end domino stays up; only an
end domino that falls reaches Z_e. --end-zone box restores B_e. The other dominoes are
measured in their boxes (an upstream domino entering the next box marks the contact, so
the onset order is unaffected).

Tilt: in R_e = [centre of B_e, x1 + h] x [y0, y1], pixels within --color-tol (RGB) of
the end domino's colour (median over the centre of B_e in the video's own frame 0); the
principal axis of their coordinates gives the angle from vertical. NaN when fewer than
--min-pixels match.

All analysis at 416x240 grayscale / RGB, frames as written (81).

Usage:
    python experiments/patching/measure_patch.py --out-dir /root/autodl-tmp/patch --baseline
    python experiments/patching/measure_patch.py --out-dir /root/autodl-tmp/patch
writes baseline_summary.csv / patch_summary.csv and prints tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "probing"))
from common import GF_EXP, latent_frame_windows, load_jobs  # noqa: E402
import make_labels as ml  # noqa: E402
from regions import chain_order  # noqa: E402

GT_DIR = HERE / "gt_videos"
W, H = ml.W, ml.H                       # 416 x 240
THETA_D, THETA_M = ml.DIFF_THR, ml.MOVE_THR


# ---------------------------------------------------------------- video analysis

def read_rgb(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release()
    if not out:
        raise RuntimeError(f"no frames in {path}")
    return np.stack(out)


def analyze(path):
    """rgb (T,H,W,3) uint8, gray (T,H,W) in [0,1], changed (T,H,W) bool, flow (T,H,W,2)."""
    rgb = read_rgb(path)
    gray8 = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb])
    g = gray8.astype(np.float32) / 255.0
    d = np.abs(g - g[0])
    changed = np.clip(d - np.median(d, axis=(1, 2), keepdims=True), 0, None) > THETA_D
    return {"path": str(path), "rgb": rgb, "gray": g, "changed": changed, "flow": ml.flow_seq(gray8)}


def px_rect(x0, x1, y0, y1):
    """Normalised (x0, x1, y0, y1), y from the top -> pixel slice bounds at W x H."""
    X0, X1 = max(0, int(np.floor(x0 * W))), min(W, int(np.ceil(x1 * W)))
    Y0, Y1 = max(0, int(np.floor(y0 * H))), min(H, int(np.ceil(y1 * H)))
    return (X0, X1, Y0, Y1) if X1 > X0 and Y1 > Y0 else None


def end_regions(box, kind="zone", width=1.0):
    """-> (measure region, tilt region) in pixels. Zone = right of the box, one domino
    height (times `width`) wide; the domino height in x units is h_px / 832."""
    x0, x1, y0, y1 = box
    h_px = (y1 - y0) * 480.0
    zw = width * h_px / 832.0
    zone = px_rect(x1, min(1.0, x1 + zw), y0, y1)
    tilt = px_rect((x0 + x1) / 2, min(1.0, x1 + zw), y0, y1)
    meas = px_rect(*box) if kind == "box" else zone
    return meas, tilt


def onset(changed, rect):
    """First pixel frame >= 1 whose changed fraction in rect reaches THETA_M (inf if none)."""
    X0, X1, Y0, Y1 = rect
    frac = changed[:, Y0:Y1, X0:X1].mean((1, 2))
    hit = np.flatnonzero(frac[1:] >= THETA_M)
    return float(hit[0] + 1) if hit.size else np.inf


def speed_metric(flow, rect):
    """mean over latent frames 1-20 of log(1 + |mean flow in rect|)."""
    X0, X1, Y0, Y1 = rect
    fv = flow[:, Y0:Y1, X0:X1].mean((1, 2))
    wins = latent_frame_windows(len(flow))
    s = [np.hypot(*fv[w].mean(0)) for w in wins[1:]]
    return float(np.mean(np.log1p(s)))


def tilt_series(rgb, box, rect, tol, min_px):
    """Angle from vertical (deg) of the end domino's colour mask in rect, per frame."""
    bx = px_rect(*box)
    X0, X1, Y0, Y1 = bx
    cx0, cx1 = X0 + (X1 - X0) // 4, X1 - (X1 - X0) // 4
    cy0, cy1 = Y0 + (Y1 - Y0) // 4, Y1 - (Y1 - Y0) // 4
    ref = np.median(rgb[0, cy0:cy1, cx0:cx1].reshape(-1, 3).astype(np.float32), axis=0)
    RX0, RX1, RY0, RY1 = rect
    ys, xs = np.mgrid[RY0:RY1, RX0:RX1]
    ang = np.full(len(rgb), np.nan)
    for t, fr in enumerate(rgb):
        patch = fr[RY0:RY1, RX0:RX1].astype(np.float32)
        m = np.linalg.norm(patch - ref, axis=-1) < tol
        if m.sum() < min_px:
            continue
        pts = np.stack([xs[m], ys[m]], 1).astype(np.float64)
        pts -= pts.mean(0)
        w, v = np.linalg.eigh(pts.T @ pts)
        ax = v[:, -1]                                  # principal axis (x, y)
        ang[t] = np.degrees(np.arccos(min(1.0, abs(ax[1]))))   # 0 = vertical, 90 = lying
    return ang, ref


def measure(st, job, chain, end, a, gt=None):
    """Per-video metrics. `gt` = analysed GT video (for pixel error), or None."""
    rec = {}
    T = len(st["gray"])
    tail = slice(max(1, T - a.tail), T)
    meas_e, tilt_e = end_regions(job["boxes"][end], a.end_zone, a.zone_width)
    on = {}
    for o in chain:
        r = meas_e if o == end else px_rect(*job["boxes"][o])
        on[o] = onset(st["changed"], r)
        rec[f"{o}__onset"] = on[o]
    rec["end_speed"] = speed_metric(st["flow"], meas_e)
    box_speed = {o: speed_metric(st["flow"], px_rect(*job["boxes"][o])) for o in chain}
    for o in chain:
        rec[f"{o}__speed_box"] = box_speed[o]
    rec["upstream_speed"] = float(np.mean([box_speed[o] for o in chain if o != end]))
    rec["video_end_box"] = box_speed[end]
    rec["video_upstream_box"] = rec["upstream_speed"]
    ang, ref = tilt_series(st["rgb"], job["boxes"][end], tilt_e, a.color_tol, a.min_pixels)
    a0 = ang[0] if np.isfinite(ang[0]) else 0.0
    rec["end_tilt"] = float(np.nanmean(np.abs(ang[tail] - a0))) if np.isfinite(ang[tail]).any() else np.nan
    rec["end_tilt_valid_frames"] = int(np.isfinite(ang).sum())
    rec["end_moves"] = bool(np.isfinite(on[end]))
    rec["end_onset"] = on[end]
    pairs = list(zip(chain[:-1], chain[1:]))
    rec["COA"] = float(np.mean([np.isfinite(on[b]) and on[a_] < on[b] for a_, b in pairs]))
    prev = chain[chain.index(end) - 1]
    rec["O_e"] = int(np.isfinite(on[end]) and on[prev] < on[end])
    rec["end_lag"] = on[end] - on[prev] if np.isfinite(on[end]) and np.isfinite(on[prev]) else np.nan
    if gt is not None:
        X0, X1, Y0, Y1 = meas_e
        n = min(T, len(gt["gray"]))
        tl = slice(max(1, n - a.tail), n)
        rec["end_pix_err"] = float(np.abs(st["gray"][tl, Y0:Y1, X0:X1] - gt["gray"][tl, Y0:Y1, X0:X1]).mean())
    return rec


# ---------------------------------------------------------------- change maps / IoU

def change_map(A, B):
    n = min(len(A["gray"]), len(B["gray"]))
    return np.abs(A["gray"][1:n] - B["gray"][1:n]).mean(0)


def iou_block(D_p, D_star, th, r):
    dp, ds = D_p > th, D_star > th
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    keep = ~cv2.dilate(ds.astype(np.uint8), k).astype(bool)           # P: should not change
    inter, union = (dp & ds).sum(), (dp | ds).sum()
    npres = ~dp
    return {
        "IoU_eff": float(inter / union) if union else np.nan,
        "prec": float(inter / dp.sum()) if dp.sum() else np.nan,
        "rec": float(inter / ds.sum()) if ds.sum() else np.nan,
        "IoU_pres": float((npres & keep).sum() / (npres | keep).sum()),
        "changed_px": int(dp.sum()), "expected_px": int(ds.sum()),
    }


# ---------------------------------------------------------------- probe readout

def probe_cols(readout, tag, chain, end):
    """Columns from a log's probe_readout: mean predicted log speed over latent frames 1-20."""
    if not readout or tag not in readout.get("by_tag", {}):
        return {}
    pr = readout["by_tag"][tag]
    m = {o: float(np.mean(v[1:])) for o, v in pr.items()}
    out = {f"{o}__probe": m[o] for o in chain if o in m}
    out["probe_end"] = m.get(end, np.nan)
    ups = [m[o] for o in chain if o != end and o in m]
    out["probe_upstream"] = float(np.mean(ups)) if ups else np.nan
    return out


# ---------------------------------------------------------------- main

def recovery(x, base, gt, eps):
    gap = gt - base
    return (x - base) / gap if np.isfinite(gap) and abs(gap) > eps else np.nan


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--gt-video", type=Path, default=None)
    ap.add_argument("--baseline", action="store_true", help="only summarise the baseline runs")
    ap.add_argument("--tail", type=int, default=20, help="last N pixel frames for tilt and pixel error")
    ap.add_argument("--end-zone", choices=["zone", "box"], default="zone")
    ap.add_argument("--zone-width", type=float, default=1.0, help="landing zone width in domino heights")
    ap.add_argument("--color-tol", type=float, default=40.0, help="RGB distance for the end domino's colour mask")
    ap.add_argument("--min-pixels", type=int, default=30)
    ap.add_argument("--theta-delta", type=float, default=0.05)
    ap.add_argument("--theta-sweep", default="0.02,0.04,0.06,0.08,0.10")
    ap.add_argument("--dilate", type=int, default=2, help="pixels (416x240) to dilate Delta* by for P")
    ap.add_argument("--eps", type=float, default=0.05, help="min |GT - baseline| for a recovery ratio")
    ap.add_argument("--r-min", type=float, default=0.5)
    ap.add_argument("--prec-min", type=float, default=0.5)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    sweep = [float(v) for v in a.theta_sweep.split(",")]
    logs = [json.loads(p.read_text()) for p in sorted((a.out_dir / "logs").glob("*.json")) if p.name != "check_gt.json"]
    if not logs:
        raise SystemExit(f"no logs in {a.out_dir}/logs")
    gen_id = logs[0]["gen_id"]
    job = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}[gen_id]
    chain = chain_order(job["boxes"])
    end = next((l["regions"]["end"] for l in logs if l.get("regions")), None) or chain[-1]
    pd.set_option("display.width", 240)

    def video_of(l):
        v = Path(l["video"])
        return v if v.exists() else a.out_dir / "videos" / v.name

    gt_probe = {}
    cg = a.out_dir / "logs" / "check_gt.json"
    if cg.exists():
        gt_probe = probe_cols(json.loads(cg.read_text()).get("probe_readout"), "gt", chain, end)

    gt_path = a.gt_video or GT_DIR / f"{gen_id.removesuffix('__rr')}.mp4"
    gt, gtm = None, None
    if Path(gt_path).exists():
        gt = analyze(gt_path)
        gtm = measure(gt, job, chain, end, a, gt)
        gtm.update(gt_probe)
        print(f"GT {Path(gt_path).name}: onsets " + ", ".join(f"{o.removeprefix('Domino_')} {gtm[f'{o}__onset']:g}" for o in chain)
              + f" | COA {gtm['COA']:.2f}, O_e {gtm['O_e']}, end speed {gtm['end_speed']:.3f}, tilt {gtm['end_tilt']:.1f} deg")
        if gtm["COA"] < 1 or not gtm["O_e"]:
            print("WARNING: the GT video itself is not in causal order under these thresholds; check boxes / zone")
    else:
        print(f"GT video not found ({gt_path}): recovery, pixel error and IoU need it")

    base_st, base = {}, {}
    for l in logs:
        if l["kind"] == "baseline" and video_of(l).exists():
            base_st[l["seed"]] = analyze(video_of(l))
            base[l["seed"]] = measure(base_st[l["seed"]], job, chain, end, a, gt)
            base[l["seed"]].update(probe_cols(l.get("probe_readout"), "gen", chain, end))
    if base:
        bdf = pd.DataFrame([{"seed": s, **r} for s, r in sorted(base.items())])
        bdf.to_csv(a.out_dir / "baseline_summary.csv", index=False)
        cols = [c for c in ["seed", "end_moves", "end_onset", "end_speed", "end_tilt", "COA", "O_e", "upstream_speed", "end_pix_err"] if c in bdf]
        print(f"\nbaseline (end = {end}, measured in its {a.end_zone}):")
        print(bdf[cols].round(3).to_string(index=False))
        if gtm is not None:
            print(f"GT for comparison: end_speed {gtm['end_speed']:.3f}, end_tilt {gtm['end_tilt']:.1f}, upstream_speed {gtm['upstream_speed']:.3f}")
        if "probe_end" in bdf:
            print("\nprobe (hi.L36@s15) vs video, mean log(1+speed) over latent frames 1-20, in each domino's box:")
            rows_pv = []
            for o in chain:
                r_ = {"object": o.removeprefix("Domino_")}
                for s_, b_ in sorted(base.items()):
                    r_[f"seed{s_} probe"] = b_.get(f"{o}__probe", np.nan)
                    r_[f"seed{s_} video"] = b_[f"{o}__speed_box"]
                if gtm is not None:
                    r_["GT probe"] = gtm.get(f"{o}__probe", np.nan)
                    r_["GT video"] = gtm[f"{o}__speed_box"]
                rows_pv.append(r_)
            print(pd.DataFrame(rows_pv).round(3).to_string(index=False))
            if not gt_probe:
                print("(GT probe readout: run the check-gt stage)")
        print(f"failing seeds (end does not move): {bdf[~bdf.end_moves].seed.tolist()}")
    if a.baseline:
        return

    rows = []
    for l in logs:
        if l["kind"] != "patch":
            continue
        v = video_of(l)
        if not v.exists():
            print(f"skip {l['stem']}: video not found")
            continue
        st = analyze(v)
        r = measure(st, job, chain, end, a, gt)
        r.update(probe_cols(l.get("probe_readout"), "gen", chain, end))
        c = l["condition"]
        row = {"stem": l["stem"], "seed": l["seed"], "spec": c["spec"], "source": c["source"],
               "layers": c["layers_spec"], "steps": c["steps_spec"], "region": c["region"],
               "mode": c.get("mode", "full"), **r}
        b, bs = base.get(l["seed"]), base_st.get(l["seed"])
        if b is not None:
            row["d_upstream_speed"] = r["upstream_speed"] - b["upstream_speed"]
            if "probe_end" in r and "probe_end" in b:
                row["d_probe_end"] = r["probe_end"] - b["probe_end"]
                row["d_video_end_box"] = r["video_end_box"] - b["video_end_box"]
                if "probe_end" in gt_probe:
                    row["R_probe"] = recovery(r["probe_end"], b["probe_end"], gt_probe["probe_end"], 1e-3)
        if b is not None and gtm is not None:
            row["R_speed"] = recovery(r["end_speed"], b["end_speed"], gtm["end_speed"], a.eps)
            row["R_tilt"] = recovery(r["end_tilt"], b["end_tilt"], gtm["end_tilt"], 1.0)
            row["R_pix"] = (b["end_pix_err"] - r["end_pix_err"]) / b["end_pix_err"] if b["end_pix_err"] > 0 else np.nan
            row["R_COA"] = recovery(r["COA"], b["COA"], gtm["COA"], 1e-6)
            row["lag_err"] = abs(r["end_lag"] - gtm["end_lag"]) if np.isfinite(r["end_lag"]) else np.nan
            D_p, D_s = change_map(st, bs), change_map(gt, bs)
            row.update(iou_block(D_p, D_s, a.theta_delta, a.dilate))
            sw = [iou_block(D_p, D_s, th, a.dilate) for th in sweep]
            row["IoU_eff_auc"] = float(np.nanmean([s["IoU_eff"] for s in sw]))
            row["IoU_pres_auc"] = float(np.nanmean([s["IoU_pres"] for s in sw]))
            row["valid"] = bool((row["R_speed"] >= a.r_min) and (row["R_pix"] >= a.r_min)
                                and row["O_e"] == 1 and (row["prec"] >= a.prec_min))
        rows.append(row)
    if not rows:
        raise SystemExit("no patched runs with videos")
    df = pd.DataFrame(rows)
    out = a.out_dir / "patch_summary.csv"
    df.to_csv(out, index=False)

    show = [c for c in ["seed", "spec", "end_onset", "R_speed", "R_tilt", "R_pix", "COA", "O_e", "lag_err",
                        "IoU_eff", "prec", "IoU_pres", "valid", "R_probe", "d_probe_end", "d_video_end_box"] if c in df]
    print("\nper run:")
    print(df[show].round(3).to_string(index=False))
    if "R_speed" in df:
        agg = df.groupby("spec", sort=False).agg(
            n=("seed", "size"), R_speed=("R_speed", "mean"), R_speed_sd=("R_speed", "std"),
            R_tilt=("R_tilt", "mean"), R_pix=("R_pix", "mean"), COA=("COA", "mean"), O_e=("O_e", "mean"),
            IoU_eff=("IoU_eff", "mean"), prec=("prec", "mean"), IoU_pres=("IoU_pres", "mean"),
            valid=("valid", "mean"),
            **({"R_probe": ("R_probe", "mean")} if "R_probe" in df else {}),
            **({"d_probe_end": ("d_probe_end", "mean")} if "d_probe_end" in df else {}))
        print(f"\nmean over seeds (IoU at theta {a.theta_delta}; valid = R_speed, R_pix >= {a.r_min}, O_e = 1, prec >= {a.prec_min}):")
        print(agg.round(3).to_string())
        ctl = df[df.source.str.startswith("seed")]
        if len(ctl):
            print(f"failure -> failure control: IoU_pres {ctl.IoU_pres.mean():.3f} (a valid patch should not fall below this)")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
