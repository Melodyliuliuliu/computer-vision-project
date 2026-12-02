#!/usr/bin/env python3
"""Validate the generated benchmark's paired geometry and Goal Force CSVs."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VARIANTS = {"factual", "blocked", "irrelevant_blocker", "visual_change"}
EXPECTED_HEADER = [
    "image", "projectile_force_angle", "projectile_force_magnitude",
    "projectile_coordx", "projectile_coordy", "projectile_mass",
    "target_indirect_force_angle", "target_indirect_force_magnitude",
    "target_coordx", "target_coordy", "target_mass", "width", "height", "caption",
]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    entries = manifest["variants"]
    check(len(entries) == 52, "Expected 52 variants")
    grouped = {}
    for entry in entries:
        base, variant = entry["base_id"], entry["variant"]
        grouped.setdefault(base, {})[variant] = entry
        path = ROOT / entry["oracle_json"]
        oracle = json.loads(path.read_text())
        image_path = ROOT / entry["input_png"] if entry["input_png"] else None
        check((path.parent / "input.svg").exists(), f"Missing SVG for {base}/{variant}")
        if image_path:
            check(image_path.exists(), f"Missing PNG for {base}/{variant}")
            check(image_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature")
        with (ROOT / entry["input_csv"]).open(newline="") as f:
            reader = csv.DictReader(f)
            check(reader.fieldnames == EXPECTED_HEADER, f"Wrong CSV columns: {base}/{variant}")
            rows = list(reader)
        check(len(rows) == 1, f"CSV must have one row: {base}/{variant}")
        row = rows[0]
        check((path.parent / row["image"]).exists(), f"CSV image missing: {base}/{variant}")
        check(float(row["projectile_force_angle"]) == -1, "Direct force must be inactive")
        check(float(row["projectile_force_magnitude"]) == -1, "Direct force must be inactive")
        check(int(row["target_coordx"]) == oracle["objects"]["target"]["center_px"][0], "Target x mismatch")
        check(int(row["target_coordy"]) == oracle["objects"]["target"]["center_px"][1], "Target y mismatch")
        check(float(row["target_indirect_force_angle"]) == oracle["goal_force"]["angle_deg"], "Goal direction mismatch")
        check(int(row["width"]) == 832 and int(row["height"]) == 480, "Image dimensions mismatch")
        rel = oracle["relations"]
        check(rel["alternate"]["path_clear"], f"Alternative corridor blocked: {base}/{variant}")
        check(oracle["expected_initiator"] == ("alternate" if variant == "blocked" else "primary"), "Expected initiator mismatch")
        check(rel["primary"]["path_clear"] == (variant != "blocked"), f"Primary clearance wrong: {base}/{variant}")
        for obj in oracle["objects"].values():
            x, y = obj["center_px"]
            check(50 <= x <= 782 and 50 <= y <= 430, "Ball too close to image edge")
        for obstacle in oracle["obstacles"]:
            x, y = obstacle["center_px"]
            for obj in oracle["objects"].values():
                ox, oy = obj["center_px"]
                check(math.hypot(x - ox, y - oy) > obstacle["radius_px"] + obj["radius_px"] + 8, f"Obstacle overlaps ball: {base}/{variant}")
    check(len(grouped) == 13, "Expected thirteen scene families")
    for base, variants in grouped.items():
        check(set(variants) == VARIANTS, f"Missing variants in {base}")
        oracles = {v: json.loads((ROOT / e["oracle_json"]).read_text()) for v, e in variants.items()}
        factual = oracles["factual"]
        for name, oracle in oracles.items():
            check(oracle["objects"] == factual["objects"], f"Object geometry changed in {base}/{name}")
            check(oracle["goal_force"] == factual["goal_force"], f"Goal force changed in {base}/{name}")
            check(oracle["split"] == factual["split"], f"Split changed in {base}/{name}")
        check(not factual["obstacles"] and not oracles["visual_change"]["obstacles"], f"Unexpected baseline obstacle: {base}")
        check(len(oracles["blocked"]["obstacles"]) == 1 and len(oracles["irrelevant_blocker"]["obstacles"]) == 1, f"Missing obstacle: {base}")
        factual_svg = (ROOT / variants["factual"]["oracle_json"]).parent / "input.svg"
        visual_svg = (ROOT / variants["visual_change"]["oracle_json"]).parent / "input.svg"
        check(factual_svg.read_text() != visual_svg.read_text(), f"Appearance did not change: {base}")
    dev = {base for base, vs in grouped.items() if next(iter(vs.values()))["split"] == "development"}
    held = set(grouped) - dev
    check(len(dev) == 7 and len(held) == 6, "Expected 7/6 scene-family split")
    factual_oracles = [json.loads((ROOT / grouped[base]["factual"]["oracle_json"]).read_text()) for base in sorted(grouped)]
    check({o["goal_force"]["angle_deg"] for o in factual_oracles} == {0.0, 90.0, 180.0}, "Goal directions not counterbalanced")
    check(abs(sum(o["candidate_color_assignment"]["primary"] == "cyan" for o in factual_oracles) - sum(o["candidate_color_assignment"]["primary"] == "orange" for o in factual_oracles)) <= 1, "Primary color not counterbalanced")
    check(all(o["objects"]["primary"]["shape"] == "ball" for o in factual_oracles if o["split"] == "development"), "Development candidate type changed")
    check(sum(o["objects"]["primary"]["shape"] == "puck" for o in factual_oracles if o["split"] == "held_out") == 3, "Puck holdout count wrong")
    check(sum(o["objects"]["primary"]["shape"] == "ball" for o in factual_oracles if o["split"] == "held_out") == 3, "Ball layout holdout count wrong")
    for i in range(8, 11):
        puck = json.loads((ROOT / grouped[f"scene_{i:02d}"]["factual"]["oracle_json"]).read_text())
        ball = json.loads((ROOT / grouped[f"scene_{i:02d}_ball"]["factual"]["oracle_json"]).read_text())
        check(puck["layout_group"] == ball["layout_group"], "Holdout layout pairing wrong")
        check(puck["goal_force"] == ball["goal_force"], "Holdout goal force changed")
        for name in ("target", "primary", "alternate"):
            check(puck["objects"][name]["center_px"] == ball["objects"][name]["center_px"], "Holdout geometry changed")
    print("PASS: 10 layouts, 13 scene families, 52 variants, paired conditions, geometry oracles, CSVs, images")


if __name__ == "__main__":
    main()
