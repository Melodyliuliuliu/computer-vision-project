"""
End-to-end check of the probing pipeline on synthetic activations (no GPU, no weights).

Fake .pt activation files are written for the real 35 generations (same ids, scenes, objects).
Labels are random but structured, like make_labels.py output. A signal is planted:
  hi.L8@s5   activations = noise + linear embedding of the labels   -> probes must succeed
  hi.L0@s5, hi.ctrl@s5, lo.L8@s30  pure noise                     -> probes must be at chance
Shuffled-label controls must be at chance everywhere.

    python experiments/probing/tests/synthetic_e2e.py --work /tmp/probe_synth
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROBING = HERE.parent
sys.path.insert(0, str(PROBING))
from common import LAT_F, load_jobs  # noqa: E402

D, GH, GW = 192, 6, 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    acts, labels, res = args.work / "acts", args.work / "labels", args.work / "results"
    for p in (acts, labels, res):
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    E = rng.randn(8, D)                     # label -> activation embedding (planted)
    rows, grids = [], {}
    for j in load_jobs():
        objs = list(j["boxes"])
        n = len(objs)
        onset = np.where(rng.rand(n) < 0.6, rng.randint(1, LAT_F, n), -1)
        onset[objs.index(j["trigger"])] = 1 if j["trigger"] in objs else onset[0]
        obj_lab = np.zeros((n, LAT_F, 6))
        for i, o in enumerate(objs):
            for k in range(LAT_F):
                moving = onset[i] >= 0 and k >= onset[i]
                ang = rng.uniform(-np.pi, np.pi)
                sp = (abs(rng.randn()) * 3 + 1) * moving
                vx, vy = sp * np.cos(ang), -sp * np.sin(ang)
                obj_lab[i, k] = [moving, np.log1p(sp), vx, vy, np.cos(ang), np.sin(ang)]
                rows.append({"gen_id": j["gen_id"], "scene_id": j["scene_id"], "role": j["role"],
                             "edit_type": j["edit_type"], "object": o, "participant": "x",
                             "is_trigger": o == j["trigger"], "k": k, "motion_frac": float(moving),
                             "box_cx": 0.5, "box_cy": 0.5, "box_w": 0.1, "box_h": 0.1, "dist_force": 0.2,
                             "vx": vx, "vy": vy, "moved": int(moving), "speed": sp,
                             "dir_cos": np.cos(ang), "dir_sin": np.sin(ang), "dir_valid": int(sp > 0.5),
                             "will_move": int(onset[i] >= 0),
                             "onset_k": onset[i] if onset[i] >= 0 else np.nan,
                             "contact_k": int(onset[i] == k and o != j["trigger"] and k > 0)})
        # planted object features: moved, log_speed, vx, vy, dir*speed, will_move
        sig = np.concatenate([obj_lab[..., :4], obj_lab[..., 4:6] * (obj_lab[..., 1:2] > 0),
                              np.repeat((onset >= 0)[:, None, None], LAT_F, 1),
                              np.zeros((n, LAT_F, 1))], -1) @ E
        gl = rng.randn(LAT_F, GH, GW, 2) * (rng.rand(LAT_F, GH, GW, 1) < 0.3) * 3
        grids[j["gen_id"]] = gl.astype(np.float32)
        gsig = np.concatenate([gl, np.log1p(np.hypot(gl[..., :1], gl[..., 1:]))], -1) @ E[:3]
        noise = lambda *s: rng.randn(*s).astype(np.float32)
        f = lambda o, g: {"obj": torch.tensor(o).half(), "grid": torch.tensor(g).half(),
                          "global": torch.tensor(noise(LAT_F, D)).half()}
        feats = {"hi.L8@s5": f(sig + noise(n, LAT_F, D), gsig + noise(LAT_F, GH, GW, D)),
                 "hi.L0@s5": f(noise(n, LAT_F, D), noise(LAT_F, GH, GW, D)),
                 "hi.ctrl@s5": f(noise(n, LAT_F, D), noise(LAT_F, GH, GW, D)),
                 "lo.L8@s30": f(noise(n, LAT_F, D), noise(LAT_F, GH, GW, D))}
        meta = {k: j[k] for k in ("gen_id", "scene_id", "role", "pairs", "edit_type", "cond", "participant", "trigger")}
        meta.update(objects=objs, step_info={5: {"timestep": 950.0, "expert": "hi"},
                                             30: {"timestep": 400.0, "expert": "lo"}})
        torch.save({"meta": meta, "feats": feats}, acts / f"{j['gen_id']}.pt")
    pd.DataFrame(rows).to_csv(labels / "object_frames.csv", index=False)
    np.savez_compressed(labels / "grid_flow.npz", **grids)

    py = sys.executable
    run = lambda *a: subprocess.run([py, *map(str, a)], check=True)
    run(PROBING / "train_probes.py", "--acts-dir", acts, "--labels-dir", labels, "--out-dir", res,
        "--n-components", 64, "--n-shuffle", 2, "--jobs", 4)
    sw = pd.read_csv(res / "sweep.csv")
    sw["shuf"] = np.select([sw.task == "reg", sw.task == "clf", sw.task == "dir"],
                           [sw.shuffled_r2, sw.shuffled_auc, sw.shuffled_cos_sim])
    print(sw[["key", "var", "score", "shuf"]].to_string())
    planted = sw[sw.key == "hi.L8@s5"].set_index("var")
    noise = sw[sw.key != "hi.L8@s5"]
    fails = []
    for v, need in {"moved": 0.9, "speed": 0.5, "velocity": 0.4, "will_move": 0.9,
                    "grid_speed": 0.4, "grid_velocity": 0.4, "direction": 0.5}.items():
        if planted.loc[v, "score"] < need:
            fails.append(f"planted {v} {planted.loc[v, 'score']:.2f} < {need}")
    chance = np.where(noise.task == "clf", 0.5, 0.0)
    tol = np.maximum(0.12, 3 * noise.shuffled_fold_sd.fillna(0))    # small-n variables are noisier
    if (noise.score - chance - tol).max() > 0:
        fails.append("noise site above chance:\n" + noise[(noise.score - chance) > tol].to_string())
    shuf_chance = np.where(sw.task == "clf", 0.5, 0.0)
    if (sw.shuf - shuf_chance).max() > 0.12:
        fails.append("shuffled control above chance")
    run(PROBING / "plot_results.py", "--results", res)
    run(PROBING / "select_subspace.py", "--acts-dir", acts, "--labels-dir", labels,
        "--sweep", res / "sweep.csv", "--out-dir", res / "subspaces", "--vars", "moved", "velocity",
        "--n-components", 64)
    sel = json.loads((res / "subspaces" / "moved.json").read_text())
    if not json.loads((res / "subspaces" / "velocity.json").read_text()).get("recommended"):
        fails.append("planted velocity not recommended by the held-out pair check")
    if sel.get("key") != "hi.L8@s5" or not sel.get("validated"):
        fails.append(f"selection picked {sel.get('key')} validated={sel.get('validated')}")
    # gate: restricted to the pure-noise low-noise site, nothing may be validated
    run(PROBING / "select_subspace.py", "--acts-dir", acts, "--labels-dir", labels,
        "--sweep", res / "sweep.csv", "--out-dir", res / "subspaces_noise", "--vars", "moved", "speed",
        "--experts", "lo", "--n-components", 64)
    for v in ("moved", "speed"):
        if json.loads((res / "subspaces_noise" / f"{v}.json").read_text()).get("validated", True):
            fails.append(f"noise-only site validated for {v}")
    run(PROBING / "check_patch.py", "--selftest")
    run(PROBING / "check_patch.py", "--pair-demo", "--acts-dir", acts, "--labels-dir", labels,
        "--subspace", res / "subspaces" / "velocity.npz",
        "--out", res / "pairs.csv")
    pt = pd.read_csv(res / "pairs.csv")
    if not (abs(pt.U_frac.median() - 1) < 0.05 and abs(pt.rand_frac.median()) < 0.2):
        fails.append(f"pair demo: U_frac {pt.U_frac.median():.2f} rand_frac {pt.rand_frac.median():.2f}")
    if np.corrcoef(pt.d_label, pt.d_heldout)[0, 1] < 0.5:
        fails.append("pair demo: readout difference does not track label difference")
    print("\n".join(fails) if fails else "\nSYNTHETIC END-TO-END: ALL CHECKS PASSED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
