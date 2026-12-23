"""Behaviour measures on the CausalCascade subset from the per-object labels that
experiments/probing/make_labels.py writes (object_frames.csv), for P0 or P1.

Pixel rule (make_labels.py / object_timing.py): an object has moved by latent frame k
once >= 10% of its first-frame box differs from frame 0 by > 0.08 in grey level, after
removing the global median; will_move = moved at some latent frame.

  pushed object moves     will_move of the trigger; direction cosine between the trigger's
                          mean Farneback flow (latent frames where it has moved) and the force
  next-stage objects      will_move of the event-graph stage after the trigger, in the
                          factual-role videos (plain factual + mass-edit factuals)
  edits change outcome    a pair changes if any unpushed event-graph participant present in
                          both videos differs in will_move (bystanders, e.g. vases that light
                          up from occlusion, are left out, as in object_timing.py)
  identical pairs         within a scene, every pair among the plain factual and the
                          mass-edit factuals (same frame and force, mass written differently)
  curve difference        mean |motion_frac_a - motion_frac_b| over common objects and the
                          21 latent frames; median per pair kind
Optional --sim: simulator outcomes (sim_outcomes.csv, P1) for the simulator column.

Usage:
  python cc_behaviour.py --labels object_frames.csv --inputs-dir inputs_P1 --out cc_behaviour_P1.csv [--sim sim_outcomes.csv]
"""
import argparse, itertools, math
from pathlib import Path
import numpy as np, pandas as pd

NEXT = {"l_turn_domino_obstacle_course": ["first_leg"], "straight_domino_line": ["wood"],
        "simple_platform_collapse": ["green", "red"], "ball_drop_stack_collapse": ["stack"]}


def base_id(g):            # strip the P1 suffix so P0 and P1 ids share one naming
    return g[:-4] if g.endswith("__rr") else g


def pairs_of(gids):
    out = []
    scenes = sorted({g.split("__")[0] for g in gids})
    for sc in scenes:
        base = f"{sc}__factual"
        for g in sorted(x for x in gids if x.startswith(sc + "__") and x.endswith("__cf")):
            et = g.split("__")[1]
            out.append(("mass" if et == "mass" else "geometry", g.replace("__cf", "__factual") if et == "mass" else base, g))
        facts = [base] + sorted(x for x in gids if x.startswith(sc + "__mass") and x.endswith("__factual"))
        out += [("identical", a, b) for a, b in itertools.combinations(facts, 2)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--sim")
    a = ap.parse_args()

    of = pd.read_csv(a.labels)
    of["gid"] = of.gen_id.map(base_id)
    of["scene"] = of.gid.str.split("__").str[0]
    of["is_trigger"] = of.is_trigger.astype(str) == "True"
    obj = of[of.k == 0][["gid", "scene", "object", "participant", "is_trigger", "will_move"]]
    rows = []

    # 1. pushed object
    angles = {}
    for p in Path(a.inputs_dir).glob("*.csv"):
        d = pd.read_csv(p)
        if "projectile_force_angle" not in d.columns:
            continue
        angles[base_id(Path(d.image.iloc[0]).stem.replace("__P1", ""))] = float(d.projectile_force_angle.iloc[0])
    trig = obj[obj.is_trigger]
    cos = []
    for r in trig.itertuples():
        f = of[(of.gid == r.gid) & (of.object == r.object) & (of.moved == 1)]
        v = np.array([f.vx.mean(), -f.vy.mean()])          # image y flipped: 90 deg = up
        ang = math.radians(angles[r.gid])
        cos.append(float(v @ [math.cos(ang), math.sin(ang)] / np.linalg.norm(v)) if len(f) else np.nan)
    rows.append(("Pushed object moves", f"{int(trig.will_move.sum())}/{len(trig)}", f"median cos {np.nanmedian(cos):.2f}"))

    # 2. next-stage objects in factual-role videos
    fr = obj[obj.gid.str.endswith("__factual")]
    fr = fr[[p in NEXT[s] for s, p in zip(fr.scene, fr.participant)]]
    per = fr.groupby("scene").will_move.agg(["sum", "size"])
    order = ["l_turn_domino_obstacle_course", "straight_domino_line", "simple_platform_collapse", "ball_drop_stack_collapse"]
    rows.append(("Next-stage objects that eventually move", f"{int(fr.will_move.sum())}/{len(fr)}",
                 ", ".join(f"{int(per.loc[s,'sum'])}/{int(per.loc[s,'size'])}" for s in order)))

    # 3. pairs
    res = []
    for kind, x, y in pairs_of(set(obj.gid)):
        A = obj[obj.gid == x].set_index("object"); B = obj[obj.gid == y].set_index("object")
        com = A.index.intersection(B.index)
        unp = [o for o in com if not A.loc[o, "is_trigger"] and A.loc[o, "participant"] != "bystander"]
        ch = int((A.loc[unp, "will_move"] != B.loc[unp, "will_move"]).any())
        ca = of[(of.gid == x) & of.object.isin(com)].pivot(index="object", columns="k", values="motion_frac")
        cb = of[(of.gid == y) & of.object.isin(com)].pivot(index="object", columns="k", values="motion_frac").loc[ca.index]
        res.append(dict(kind=kind, factual=x, other=y, changed=ch, curve=float((ca - cb).abs().values.mean())))
    R = pd.DataFrame(res)
    for kind, label in [("geometry", "Geometry edits that change the outcome"), ("mass", "Mass edits that change the outcome"),
                        ("identical", "Identical pairs that change the outcome")]:
        d = R[R.kind == kind]
        rows.append((label, f"{int(d.changed.sum())}/{len(d)}", f"median curve diff {d.curve.median():.3f}"))

    # optional simulator column (same pairs, same outcome definition)
    if a.sim:
        s = pd.read_csv(a.sim); s["gid"] = s.gen_id.map(base_id)
        S = s.set_index(["gid", "object"]).moved
        sim_next = [S.get((r.gid, r.object)) for r in fr.itertuples()]
        print("simulator next-stage:", int(np.nansum(sim_next)), "/", len(sim_next))
        for kind in ["geometry", "mass", "identical"]:
            n = 0; ch = 0
            for r in R[R.kind == kind].itertuples():
                n += 1
                if kind == "identical":
                    continue
                A = s[s.gid == r.factual].set_index("object").moved; B = s[s.gid == r.other].set_index("object").moved
                trg = set(obj[(obj.gid == r.factual) & obj.is_trigger].object)
                byst = set(obj[(obj.gid == r.factual) & (obj.participant == "bystander")].object)
                com = [o for o in A.index.intersection(B.index) if o not in trg | byst]
                ch += int((A[com] != B[com]).any())
            print(f"simulator {kind}: {ch}/{n}")

    T = pd.DataFrame(rows, columns=["measure", "count", "detail"])
    print(T.to_string(index=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(a.out, index=False)
    R.to_csv(str(a.out).replace(".csv", "_pairs.csv"), index=False)


if __name__ == "__main__":
    main()
