"""
Goal Force CSVs for the re-rendered frames (rebuild_scenes.py), same conventions as
../make_goalforce_csvs.py: direct force on the event-graph trigger (e01), pointing at
the next participant (e02), angle computed on the factual frame and shared by the pair;
mass pairs encode only the direction of the change (1 <-> 4). Caption: P1 (Goal Force
training-caption style, shared by factual and counterfactual), from ../prompt_ablation.json.

Differences from ../inputs*/:
  * images are rendered at 832x480 directly, so coordinates need no stretching;
  * coordinates come from objects_2d.json (projected from the rebuilt scene);
  * mass pairs reuse the factual frame for the counterfactual (mass is invisible).

    python make_inputs.py                 # force 30  -> inputs_P1/
    python make_inputs.py --force 100     #           -> inputs_P1_f100/
Needs pandas + pyarrow only (no bpy).
"""
import argparse, json, math, shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CC = HERE.parents[2] / "CausalCascade"
MASS_LIGHT, MASS_HEAVY = 1.0, 4.0


def scene_roles(scene):
    g = json.load(open(CC / "annotations/event_graphs" / f"{scene}.json"))
    reg = {p["participant_id"]: p["metadata_keys"] for p in g["participant_registry"]}
    ev = {e["event_id"]: e for e in g["events"]}
    trig = ev["e01"]["participants"][0]
    nxt = [p for p in ev["e02"]["participants"] if p != trig]
    return reg[trig][0], [k for p in nxt for k in reg[p]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=float, default=30.0)
    a = ap.parse_args()
    suffix = "" if a.force == 30.0 else f"_f{a.force:g}"
    out = HERE / f"inputs_P1{suffix}"
    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)

    geo = json.loads((HERE / "objects_2d.json").read_text())
    captions = json.loads((EXP / "prompt_ablation.json").read_text())["P1"]
    pairs = pd.read_parquet(CC / "tables/rq2_pairs.parquet")
    scenes = sorted({g["scene_id"] for g in geo.values()})
    pairs = pairs[pairs.scene_id.isin(scenes)].sort_values("pair_id")

    def row(tag, caption, angle, trig, prj_mass, tgt_obj, tgt_mass):
        objs = geo[tag]["objects"]
        px, py = objs[trig]["center_xy"]
        tx, ty = objs[tgt_obj]["center_xy"] if tgt_obj else (0, 0)
        return {"image": "", "projectile_force_angle": round(angle, 1),
                "projectile_force_magnitude": a.force,
                "projectile_coordx": int(round(px)), "projectile_coordy": int(round(py)),
                "projectile_mass": prj_mass,
                "target_indirect_force_angle": -1.0, "target_indirect_force_magnitude": -1.0,
                "target_coordx": int(round(tx)), "target_coordy": int(round(ty)),
                "target_mass": tgt_mass, "width": 832, "height": 480, "caption": caption}

    def write(name, tag, r):
        name = f"{name}__rr{suffix}"
        shutil.copyfile(HERE / "frames" / geo[tag]["image"], out / "images" / f"{name}.png")
        pd.DataFrame([dict(r, image=f"{name}.png")]).to_csv(out / f"{name}.csv", index=False)
        return f"{name}.csv"

    manifest, done = [], {}
    for scene in scenes:
        sname = scene.split("/")[1]
        trig, nxt = scene_roles(scene)
        f_tag = f"{sname}__factual"
        fo = geo[f_tag]["objects"]
        nx = [fo[k]["center_xy"] for k in nxt if k in fo]
        c = (sum(p[0] for p in nx) / len(nx), sum(p[1] for p in nx) / len(nx))
        t = fo[trig]["center_xy"]
        ang = math.degrees(math.atan2(c[1] - t[1], c[0] - t[0])) % 360
        cap = captions[scene]
        print(f"{scene}: trigger={trig} -> {nxt}, angle={ang:.1f}")
        for _, p in pairs[pairs.scene_id == scene].iterrows():
            eid = p.variant_id.split("/")[-1]
            tag = f"{sname}__{p.edit_type}__{eid}"
            if p.edit_type == "mass":
                edit = json.load(open(CC / p.delta_json_path))
                obj = edit[0]["path"].split("/")[2]
                new_kg = float(edit[0]["value"])
                meta = json.load(open(CC / "annotations/scene_metadata" / f"{scene}.json"))
                old_kg = float(meta["objects"][obj]["rigid_body"]["mass"])
                m_f, m_c = (MASS_LIGHT, MASS_HEAVY) if new_kg > old_kg else (MASS_HEAVY, MASS_LIGHT)
                if obj == trig:
                    rf = row(f_tag, cap, ang, trig, m_f, None, -1)
                    rc = row(f_tag, cap, ang, trig, m_c, None, -1)
                else:
                    rf = row(f_tag, cap, ang, trig, -1, obj, m_f)
                    rc = row(f_tag, cap, ang, trig, -1, obj, m_c)
                f_csv = write(f"{tag}__factual", f_tag, rf)
                c_csv = write(f"{tag}__cf", f_tag, rc)
                extra = dict(mass_object=obj, mass_kg_factual=old_kg, mass_kg_cf=new_kg,
                             mass_gf_factual=m_f, mass_gf_cf=m_c)
            else:
                if scene not in done:
                    done[scene] = write(f_tag, f_tag, row(f_tag, cap, ang, trig, -1, None, -1))
                f_csv = done[scene]
                c_tag = f"{tag}__cf"
                c_csv = write(c_tag, c_tag, row(c_tag, cap, ang, trig, -1, None, -1))
                extra = {}
            manifest.append(dict(
                pair_id=p.pair_id, scene_id=scene, edit_type=p.edit_type, edit_id=eid,
                factual_csv=f_csv, counterfactual_csv=c_csv, trigger=trig,
                force_angle=round(ang, 1), force_magnitude=a.force, prompt_setting="P1",
                factual_reference_video=p.factual_reference_video_path,
                counterfactual_reference_video=p.counterfactual_reference_video_path, **extra))

    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    csvs = sorted({m["factual_csv"] for m in manifest} | {m["counterfactual_csv"] for m in manifest})
    rel = f"../experiments/goalforce_causalcascade/rerender/{out.name}"
    (out / "all_csvs.txt").write_text("".join(f"{rel}/{c}\n" for c in csvs))
    print(f"{len(manifest)} pairs, {len(csvs)} generations -> {out}")


if __name__ == "__main__":
    main()
