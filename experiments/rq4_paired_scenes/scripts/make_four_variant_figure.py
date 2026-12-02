#!/usr/bin/env python3
"""Create a presentation-ready figure of four input conditions (not model output)."""

import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASE = "scene_01"
VARIANTS = [
    ("factual", "A  Factual: original route open"),
    ("blocked", "B  Blocked: original route closed"),
    ("irrelevant_blocker", "C  Irrelevant blocker: route still open"),
    ("visual_change", "D  Appearance change: same geometry"),
]


def main():
    panel_w, panel_h = 832, 528
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{panel_w*2}" height="{panel_h*2}" viewBox="0 0 {panel_w*2} {panel_h*2}">',
             '<rect width="100%" height="100%" fill="#f4f6f5"/>']
    for i, (variant, title) in enumerate(VARIANTS):
        x, y = (i % 2) * panel_w, (i // 2) * panel_h
        png = DATA / "scenes" / BASE / variant / "input_blender.png"
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        parts.append(f'<image x="{x}" y="{y+48}" width="832" height="480" href="data:image/png;base64,{b64}"/>')
        parts.append(f'<rect x="{x}" y="{y}" width="832" height="48" fill="#25343b"/>')
        parts.append(f'<text x="{x+20}" y="{y+32}" font-family="Arial" font-size="25" font-weight="bold" fill="#fff">{title}</text>')
    parts.append("</svg>")
    svg = DATA / "a_four_variant_inputs.svg"
    png = DATA / "a_four_variant_inputs.png"
    svg.write_text("\n".join(parts), encoding="utf-8")
    subprocess.run(["rsvg-convert", "-o", str(png), str(svg)], check=True)
    print(png)


if __name__ == "__main__":
    main()
