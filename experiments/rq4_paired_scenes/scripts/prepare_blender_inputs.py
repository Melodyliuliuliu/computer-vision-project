#!/usr/bin/env python3
"""Copy verified Blender first frames beside Goal Force CSVs and make a manifest."""

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main():
    source = json.loads((DATA / "manifest.json").read_text())
    output_entries = []
    for entry in source["variants"]:
        base, variant = entry["base_id"], entry["variant"]
        rendered = DATA / "blender" / base / f"{variant}.png"
        blend = DATA / "blender" / base / f"{variant}.blend"
        if not rendered.exists() or not blend.exists():
            raise FileNotFoundError(f"Missing Blender output: {base}/{variant}")
        source_csv = ROOT / entry["input_csv"]
        folder = source_csv.parent
        target_image = folder / "input_blender.png"
        shutil.copyfile(rendered, target_image)
        with source_csv.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        if len(rows) != 1:
            raise ValueError(f"Expected one CSV row: {source_csv}")
        rows[0]["image"] = target_image.name
        target_csv = folder / "input_blender.csv"
        with target_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        output_entries.append({
            **entry,
            "input_png": str(target_image.relative_to(ROOT)),
            "input_csv": str(target_csv.relative_to(ROOT)),
            "blend": str(blend.relative_to(ROOT)),
        })
    out = DATA / "manifest_blender.json"
    out.write_text(json.dumps({"schema_version": 1, "renderer": "Blender 5.2.3 LTS", "variants": output_entries}, indent=2) + "\n")
    print(f"Prepared {len(output_entries)} Blender-rendered Goal Force inputs")


if __name__ == "__main__":
    main()
