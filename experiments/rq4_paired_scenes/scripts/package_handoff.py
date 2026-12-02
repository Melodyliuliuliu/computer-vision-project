#!/usr/bin/env python3
"""Package Member A's reproducible Blender benchmark and handoff files for Member B and Member C."""

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output" / "A_scene_handoff.zip"


def main():
    manifest = json.loads((DATA / "manifest_blender.json").read_text())
    files = {
        ROOT / "README.md",
        ROOT / "data/manifest.json",
        ROOT / "data/manifest_blender.json",
        ROOT / "data/inference_jobs_for_B.csv",
        ROOT / "data/oracle_relations_for_C.csv",
        ROOT / "data/blender_contact_sheet.png",
        ROOT / "data/a_four_variant_inputs.png",
        *ROOT.glob("scripts/*.py"),
        *(path for path in ROOT.glob("docs/*.md") if path.name != "hpc_request_draft.md"),
    }
    for entry in manifest["variants"]:
        files.update({
            ROOT / entry["input_png"],
            ROOT / entry["input_csv"],
            ROOT / entry["oracle_json"],
            ROOT / entry["blend"],
        })
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    OUTPUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, arcname=path.relative_to(ROOT))
    with zipfile.ZipFile(OUTPUT) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt archive member: {bad}")
        assert len(archive.namelist()) == len(files)
    print(f"Packaged {len(files)} files: {OUTPUT} ({OUTPUT.stat().st_size / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    main()
