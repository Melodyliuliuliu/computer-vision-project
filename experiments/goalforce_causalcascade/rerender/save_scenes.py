"""
Save the rebuilt (Goal Force setting) domino scenes as standalone .blend files, so that
later steps (ground-truth rollouts) need only rerender/blend/, not CausalCascade/.

Each file is the scene behind frames/<tag>.png, at rest, before any push:
build() (CausalCascade .blend + RQ2 edit + upright starter / floor snapping / L-turn shift)
-> setup_render() -> add_key_light(), as in rebuild_scenes.py main(). The HDRI is already
packed in the source files; pack_all() makes sure nothing else is external.

add_bevels() is NOT applied here. It bakes each box's object scale into its mesh, and
Bullet treats a scaled box differently from an unscaled one of the same size: in the L-turn
factual the chain then stops at the corner for every push from 6 to 10 degrees, while the
validated scene (stability.json, simulated without bevels) passes it. So these files keep
the physics geometry that stability.json checked. A renderer must simulate first, then
call rebuild_scenes.add_bevels() and drive the objects from the recorded trajectory, so
that the frames look like frames/ and move like stability.json. The scene carries
gt_bevels_pending = True as a reminder.

Unlike `rebuild_scenes.py --save-blend`, this renders nothing and does not touch frames/,
objects_2d.json or scene_fixes.json. It checks instead that the scene-fix log and the 2D
object positions match the ones recorded when frames/ were rendered.

    python save_scenes.py                 # the 8 domino variants -> blend/<tag>.blend
    python save_scenes.py --only straight

Needs Blender 5.x as a Python module (pip install bpy==5.0.1, Python 3.11) and
CausalCascade/{source_scenes,tables/rq2_pairs.parquet,annotations/interventions}.
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rebuild_scenes as rb  # noqa: E402


def max_xy_diff(a, b):
    """Largest 2D centre difference (px) over objects present in both projections."""
    keys = set(a) & set(b)
    return max((max(abs(a[k]["center_xy"][i] - b[k]["center_xy"][i]) for i in (0, 1)) for k in keys),
               default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="domino", help="substring filter on variant tag")
    ap.add_argument("--out", default=str(HERE / "blend"))
    ap.add_argument("--samples", type=int, default=512, help="Cycles samples stored in the file")
    ap.add_argument("--key-strength", type=float, default=3.0)
    ap.add_argument("--key-angle", type=float, default=6.0)
    a = ap.parse_args()
    import bpy

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    geo_ref = json.loads((HERE / "objects_2d.json").read_text())
    fix_ref = json.loads((HERE / "scene_fixes.json").read_text())
    todo = [v for v in rb.variants() if a.only in v[1]]
    report = {}
    for scene_id, tag, edit, etype in todo:
        sc, log = rb.build(scene_id, edit)
        geo = rb.project_all()
        rb.setup_render(a.samples)
        if a.key_strength > 0:
            log.append(rb.add_key_light(a.key_strength, a.key_angle))
        sc["gt_bevels_pending"] = True
        sc["gt_source"] = f"CausalCascade {scene_id} + {etype or 'factual'} edit, rebuilt by rebuild_scenes.build()"
        bpy.ops.file.pack_all()
        path = out / f"{tag}.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
        same_log = json.dumps(log, sort_keys=True) == json.dumps(fix_ref.get(tag), sort_keys=True)
        dxy = max_xy_diff(geo, geo_ref[tag]["objects"]) if tag in geo_ref else None
        report[tag] = {"file": path.name, "scene_fixes_match": same_log, "max_center_diff_px": dxy}
        print(tag, json.dumps(report[tag]))
    bad = [t for t, r in report.items() if not r["scene_fixes_match"] or (r["max_center_diff_px"] or 0) > 0.5]
    if bad:
        print("MISMATCH vs recorded first frames:", bad)
        sys.exit(1)
    print(f"saved {len(report)} scenes to {out}")


if __name__ == "__main__":
    main()
