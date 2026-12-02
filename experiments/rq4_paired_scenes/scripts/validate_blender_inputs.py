#!/usr/bin/env python3
"""Check the Blender PNG/CSV handoff for Member B without importing Blender."""

import csv
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main():
    manifest = json.loads((DATA / "manifest_blender.json").read_text())
    entries = manifest["variants"]
    assert len(entries) == 52
    for entry in entries:
        png = ROOT / entry["input_png"]
        blend = ROOT / entry["blend"]
        csv_path = ROOT / entry["input_csv"]
        assert png.exists() and blend.exists() and csv_path.exists(), entry
        header = png.read_bytes()[:24]
        assert header[:8] == b"\x89PNG\r\n\x1a\n", png
        assert struct.unpack(">II", header[16:24]) == (832, 480), png
        with csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1 and rows[0]["image"] == png.name, csv_path
        assert float(rows[0]["target_indirect_force_angle"]) in (0.0, 90.0, 180.0)
        assert float(rows[0]["projectile_force_angle"]) == -1.0
    print("PASS: 52 Blender PNG/CSV/.blend handoffs at 832x480")


if __name__ == "__main__":
    main()
