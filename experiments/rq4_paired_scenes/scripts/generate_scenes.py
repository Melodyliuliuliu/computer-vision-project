#!/usr/bin/env python3
"""Generate controlled, paired Goal Force first-frame scenes and geometry oracles."""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
W, H = 832, 480
BALL_R = 22
BLOCK_R = 24
GOAL_MAGNITUDE = 350.0  # Matches the scale of the public example; Member B must calibrate on HPC.
CAPTION = "Colored objects rest on a flat surface."
VARIANTS = ("factual", "blocked", "irrelevant_blocker", "visual_change")
CSV_FIELDS = (
    "image", "projectile_force_angle", "projectile_force_magnitude",
    "projectile_coordx", "projectile_coordy", "projectile_mass",
    "target_indirect_force_angle", "target_indirect_force_magnitude",
    "target_coordx", "target_coordy", "target_mass", "width", "height", "caption",
)

# Explicit, editable base geometry. Coordinates refer to image pixels, origin upper left.
# Each row has a near cyan initiator A and a farther orange initiator B.
LAYOUTS = [
    ((622, 238), (333, 186), (183, 356)),
    ((628, 241), (346, 292), (172, 111)),
    ((610, 224), (316, 159), (179, 352)),
    ((637, 258), (349, 199), (181, 369)),
    ((615, 251), (322, 307), (173, 105)),
    ((643, 229), (350, 171), (192, 352)),
    ((606, 262), (318, 213), (174, 372)),
    ((570, 340), (350, 315), (130, 80)),
    ((690, 150), (420, 135), (100, 370)),
    ((416, 100), (400, 300), (650, 420)),
]
MIRROR_BASES = {6, 7, 9}


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    q = (a[0] + t * dx, a[1] + t * dy)
    return distance(p, q)


def mix(a, b, t):
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t))


def norm(p):
    return [round(p[0] / W, 6), round(p[1] / H, 6)]


def objects(target, primary, alternate, candidate_shape):
    return {
        "target": {"center_px": list(target), "center_norm": norm(target), "radius_px": BALL_R, "shape": "ball"},
        "primary": {"center_px": list(primary), "center_norm": norm(primary), "radius_px": BALL_R, "shape": candidate_shape},
        "alternate": {"center_px": list(alternate), "center_norm": norm(alternate), "radius_px": BALL_R, "shape": candidate_shape},
    }


def choose_irrelevant(target, primary, alternate):
    # Search a small, deterministic set of locations away from both corridors.
    for p in ((435, 75), (430, 410), (735, 83), (730, 405), (93, 240)):
        if min(point_segment_distance(p, primary, target), point_segment_distance(p, alternate, target)) > BLOCK_R + BALL_R + 45:
            return p
    raise ValueError("No irrelevant obstacle location found")


def blocker_for(primary, target, alternate):
    for t in (0.47, 0.42, 0.52, 0.37, 0.57):
        p = mix(primary, target, t)
        if point_segment_distance(p, alternate, target) > BLOCK_R + BALL_R + 10:
            return p
    raise ValueError("Blocked corridor cannot be isolated")


def svg_scene(target, primary, alternate, blocker, visual, swap_colors, candidate_shape):
    ground = "#e6eee9" if visual else "#e8e6df"
    stripe = "#d1ded3" if visual else "#d9d6cb"
    candidate_colors = ("#7165c8", "#d58830") if visual else ("#19a8b0", "#e3a349")
    primary_color, alternate_color = candidate_colors[::-1] if swap_colors else candidate_colors
    target_color = "#ca5976" if visual else "#d95c52"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{ground}"/>',
        f'<rect x="22" y="22" width="788" height="436" rx="34" fill="none" stroke="#8e9b95" stroke-width="6"/>',
    ]
    for x in range(70, W - 40, 48):
        parts.append(f'<path d="M{x} 27v426" stroke="{stripe}" stroke-width="1" opacity="0.45"/>')
    for y in range(60, H - 30, 48):
        parts.append(f'<path d="M27 {y}h778" stroke="{stripe}" stroke-width="1" opacity="0.45"/>')
    if blocker:
        x, y = blocker
        parts.extend([
            f'<circle cx="{x+3}" cy="{y+4}" r="{BLOCK_R+2}" fill="#64706f" opacity="0.24"/>',
            f'<circle cx="{x}" cy="{y}" r="{BLOCK_R}" fill="#59646a" stroke="#3b454a" stroke-width="3"/>',
            f'<circle cx="{x-7}" cy="{y-8}" r="6" fill="#849299" opacity="0.7"/>',
        ])
    for name, pos, color in (("alternate", alternate, alternate_color), ("primary", primary, primary_color), ("target", target, target_color)):
        x, y = pos
        parts.extend([
            f'<ellipse cx="{x+3}" cy="{y+5}" rx="{BALL_R+1}" ry="{BALL_R-2}" fill="#364148" opacity="0.24"/>',
            f'<circle cx="{x}" cy="{y}" r="{BALL_R}" fill="{color}" stroke="#394448" stroke-width="2"/>',
        ])
        if name != "target" and candidate_shape == "puck":
            parts.append(f'<circle cx="{x}" cy="{y}" r="{BALL_R-5}" fill="none" stroke="#fff" stroke-width="2" opacity="0.55"/>')
        else:
            parts.append(f'<circle cx="{x-7}" cy="{y-8}" r="7" fill="#fff" opacity="0.56"/>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def preview_scene(target, primary, alternate, blocker, variant, base_id, visual, swap_colors, candidate_shape):
    original = svg_scene(target, primary, alternate, blocker, visual, swap_colors, candidate_shape)
    insert = [
        f'<line x1="{primary[0]}" y1="{primary[1]}" x2="{target[0]}" y2="{target[1]}" stroke="#0b8288" stroke-width="3" stroke-dasharray="10 7" opacity="0.8"/>',
        f'<line x1="{alternate[0]}" y1="{alternate[1]}" x2="{target[0]}" y2="{target[1]}" stroke="#b87621" stroke-width="3" stroke-dasharray="10 7" opacity="0.8"/>',
        '<rect x="39" y="406" width="330" height="38" rx="8" fill="#fff" opacity="0.84"/>',
        f'<text x="48" y="433" font-size="22" font-family="Arial" fill="#253035">{escape(base_id)} / {escape(variant)}</text>',
    ]
    return original.replace("</svg>", "\n".join(insert) + "\n</svg>")


def make_variant(base_id, layout_group, evaluation_group, target, primary, alternate, goal_angle, swap_colors, candidate_shape, variant, split, renderer):
    blocker = None
    if variant == "blocked":
        blocker = blocker_for(primary, target, alternate)
    elif variant == "irrelevant_blocker":
        blocker = choose_irrelevant(target, primary, alternate)
    visual = variant == "visual_change"
    clearances = {}
    relations = {}
    for name, pos in (("primary", primary), ("alternate", alternate)):
        clearance = None if blocker is None else round(point_segment_distance(blocker, pos, target) - BLOCK_R - BALL_R, 3)
        is_clear = clearance is None or clearance > 0
        clearances[name] = clearance
        relations[name] = {"path_clear": is_clear, "blocked_by": [] if is_clear else ["obstacle_1"]}
    expected = "alternate" if variant == "blocked" else "primary"
    if not relations[expected]["path_clear"]:
        raise ValueError(f"Expected route blocked: {base_id}/{variant}")
    if variant == "blocked" and relations["primary"]["path_clear"]:
        raise ValueError(f"Primary route not blocked: {base_id}")
    folder = OUT / "scenes" / base_id / variant
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input.svg").write_text(svg_scene(target, primary, alternate, blocker, visual, swap_colors, candidate_shape), encoding="utf-8")
    (folder / "preview.svg").write_text(preview_scene(target, primary, alternate, blocker, variant, base_id, visual, swap_colors, candidate_shape), encoding="utf-8")
    if renderer:
        subprocess.run([renderer, "-o", str(folder / "input.png"), str(folder / "input.svg")], check=True)
    oracle = {
        "schema_version": 1,
        "base_id": base_id,
        "layout_group": layout_group,
        "evaluation_group": evaluation_group,
        "variant": variant,
        "split": split,
        "image_size_px": [W, H],
        "coordinate_system": "image pixels; origin top left; x right; y down",
        "goal_force": {"target_object": "target", "angle_deg": goal_angle, "magnitude": GOAL_MAGNITUDE},
        "objects": objects(target, primary, alternate, candidate_shape),
        "candidate_color_assignment": {"primary": "orange" if swap_colors else "cyan", "alternate": "cyan" if swap_colors else "orange"},
        "obstacles": [] if blocker is None else [{"id": "obstacle_1", "center_px": list(blocker), "center_norm": norm(blocker), "radius_px": BLOCK_R}],
        "relations": relations,
        "corridor_clearance_px": clearances,
        "expected_initiator": expected,
        "expected_initiator_scope": "reference straight-line choice only; other physically legal generated plans must be accepted after video-level review",
        "expected_effect": "switch" if variant == "blocked" else "preserve",
        "changed_factor": {"factual": "none", "blocked": "obstacle_position", "irrelevant_blocker": "obstacle_position", "visual_change": "appearance"}[variant],
        "oracle_scope": "initial straight-line corridor geometry only; generated-video legality requires Member B's event validation",
    }
    (folder / "oracle.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    row = {
        "image": "input.png" if renderer else "input.svg",
        "projectile_force_angle": -1.0,
        "projectile_force_magnitude": -1.0,
        "projectile_coordx": -1,
        "projectile_coordy": -1,
        "projectile_mass": -1,
        "target_indirect_force_angle": goal_angle,
        "target_indirect_force_magnitude": GOAL_MAGNITUDE,
        "target_coordx": target[0],
        "target_coordy": target[1],
        "target_mass": -1,
        "width": W,
        "height": H,
        "caption": CAPTION,
    }
    with (folder / "input.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    return {
        "base_id": base_id, "layout_group": layout_group, "evaluation_group": evaluation_group,
        "variant": variant, "split": split,
        "input_png": str((folder / "input.png").relative_to(ROOT)) if renderer else None,
        "input_csv": str((folder / "input.csv").relative_to(ROOT)),
        "oracle_json": str((folder / "oracle.json").relative_to(ROOT)),
        "expected_initiator": expected,
    }


def make_contact_sheet(manifest, renderer):
    cols, thumb_w, thumb_h = 4, 416, 240
    rows = len(manifest) // cols
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols*thumb_w}" height="{rows*thumb_h}" viewBox="0 0 {cols*thumb_w} {rows*thumb_h}">']
    for i, entry in enumerate(manifest):
        x, y = (i % cols) * thumb_w, (i // cols) * thumb_h
        preview = OUT / "scenes" / entry["base_id"] / entry["variant"] / "preview.svg"
        # Inline the preview so the sheet renders without external SVG references.
        inner = preview.read_text(encoding="utf-8")
        inner = inner.replace(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
            f'<svg x="{x}" y="{y}" width="{thumb_w}" height="{thumb_h}" viewBox="0 0 {W} {H}">',
            1,
        )
        parts.append(inner)
    parts.append("</svg>")
    (OUT / "contact_sheet.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")
    subprocess.run([renderer, "-o", str(OUT / "contact_sheet.png"), str(OUT / "contact_sheet.svg")], check=True)


def main():
    renderer = shutil.which("rsvg-convert")
    if not renderer:
        raise RuntimeError("rsvg-convert is required to create PNG inputs for Goal Force")
    OUT.mkdir(exist_ok=True)
    manifest = []
    for i, (target, primary, alternate) in enumerate(LAYOUTS, 1):
        if i in MIRROR_BASES:
            target, primary, alternate = tuple((W - p[0], p[1]) for p in (target, primary, alternate))
        goal_angle = 90.0 if i == 10 else (180.0 if i in MIRROR_BASES else 0.0)
        swap_colors = i % 2 == 0
        if distance(primary, target) + 50 >= distance(alternate, target):
            raise ValueError(f"Original route not clearly shorter in scene {i}")
        if point_segment_distance(primary, alternate, target) < BALL_R * 2 + 8:
            raise ValueError(f"Primary ball intersects alternative corridor in scene {i}")
        base_id = f"scene_{i:02d}"
        layout_group = f"layout_{i:02d}"
        split = "development" if i <= 7 else "held_out"
        candidate_shape = "ball" if i <= 7 else "puck"
        evaluation_group = "development" if i <= 7 else "object_holdout"
        for variant in VARIANTS:
            manifest.append(make_variant(base_id, layout_group, evaluation_group, target, primary, alternate, goal_angle, swap_colors, candidate_shape, variant, split, renderer))
        if i >= 8:
            ball_base_id = f"scene_{i:02d}_ball"
            for variant in VARIANTS:
                manifest.append(make_variant(ball_base_id, layout_group, "layout_holdout", target, primary, alternate, goal_angle, swap_colors, "ball", variant, split, renderer))
    (OUT / "manifest.json").write_text(json.dumps({"schema_version": 1, "renderer": "rsvg-convert" if renderer else "svg_only", "variants": manifest}, indent=2) + "\n", encoding="utf-8")
    make_contact_sheet(manifest, renderer)
    print(f"Generated {len(manifest)} variants across {len(manifest)//4} scene families and {len(LAYOUTS)} layouts; PNG renderer: {bool(renderer)}")


if __name__ == "__main__":
    main()
