#!/usr/bin/env python3
"""Make a self-contained visual overview of the Blender first frames."""

import base64
import json
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main():
    entries = json.loads((DATA / "manifest_blender.json").read_text())["variants"]
    width, height = 416, 240
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width*4}" height="{height*(len(entries)//4)}">']
    for i, entry in enumerate(entries):
        x, y = (i % 4) * width, (i // 4) * height
        raw = (ROOT / entry["input_png"]).read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        parts.append(f'<image x="{x}" y="{y}" width="{width}" height="{height}" href="data:image/png;base64,{b64}"/>')
        label = escape(f'{entry["base_id"]} / {entry["variant"]}')
        parts.append(f'<rect x="{x+8}" y="{y+210}" width="260" height="24" rx="5" fill="#fff" opacity="0.82"/>')
        parts.append(f'<text x="{x+15}" y="{y+227}" font-size="15" font-family="Arial" fill="#273036">{label}</text>')
    parts.append("</svg>")
    svg = DATA / "blender_contact_sheet.svg"
    png = DATA / "blender_contact_sheet.png"
    svg.write_text("\n".join(parts), encoding="utf-8")
    subprocess.run(["rsvg-convert", "-o", str(png), str(svg)], check=True)
    print(png)


if __name__ == "__main__":
    main()
