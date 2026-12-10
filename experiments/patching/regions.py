"""
Token regions for pair patching: one object's first-frame box on the DiT token grid.

The DiT sees a (F, TOK_H, TOK_W) = (21, 30, 52) token grid, flattened in that order.
An object's region = its first-frame box (rerender/objects_2d.json via
probing/common.load_jobs; the box the probe pools over) in latent frames --frames
(default 1-20; frame 0 is the conditioning frame, rewritten by the sampler), padded by
--pad tokens (default 0 = exactly the probe's pooling box).

A token box is shared by a pair when it is the same in the factual and the counterfactual
generation (no move / scale of that object); only shared objects are patched, so the source
token and the target token sit at the same place.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probing"))
from common import TOK_H, TOK_W, box_to_tokens  # noqa: E402

LAT_F = 21


def object_slices(boxes: dict):
    """{object: (r0, r1, c0, c1)} for every object with a non-empty token box."""
    out = {n: box_to_tokens(b) for n, b in boxes.items()}
    return {n: s for n, s in out.items() if s is not None}


def object_mask(tok, frames=range(1, LAT_F), pad=0, n_frames=LAT_F):
    r0, r1, c0, c1 = tok
    m2 = np.zeros((TOK_H, TOK_W), bool)
    m2[max(0, r0 - pad):min(TOK_H, r1 + pad), max(0, c0 - pad):min(TOK_W, c1 + pad)] = True
    fm = np.zeros(n_frames, bool)
    fm[list(frames)] = True
    return fm[:, None, None] & m2[None]


def union_mask(toks, frames=range(1, LAT_F), pad=0):
    m = np.zeros((LAT_F, TOK_H, TOK_W), bool)
    for t in toks:
        m |= object_mask(t, frames, pad)
    return m


def flat_index(mask3d):
    """(F, TOK_H, TOK_W) bool -> sorted flat token indices into the DiT sequence."""
    return np.flatnonzero(mask3d.reshape(-1))


def shared_objects(boxes_a: dict, boxes_b: dict):
    """Objects present in both generations with the same token box."""
    sa, sb = object_slices(boxes_a), object_slices(boxes_b)
    return sorted(n for n in sa if n in sb and sa[n] == sb[n])


def rect_mask(rect, frames=range(1, LAT_F)):
    """rect (r0, r1, c0, c1) on the token grid, in the given latent frames -> (F, H, W) mask."""
    return object_mask(rect, frames)


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def contact_rect(up, down):
    """Token rectangle from the upstream object's box up to (not into) the downstream one's:
    the upstream object plus the gap it crosses to reach the downstream object."""
    r0, r1 = min(up[0], down[0]), max(up[1], down[1])
    if up[2] < down[2]:                                  # upstream on the left
        c0, c1 = up[2], down[2]
    else:                                                # upstream on the right
        c0, c1 = down[3], up[3]
    if c1 <= c0:
        raise ValueError(f"no gap between upstream {up} and downstream {down}")
    return (r0, r1, c0, c1)


def free_rect(shape_rect, boxes):
    """A rectangle with the rows and width of shape_rect that overlaps none of boxes,
    as far right as possible (else left): a control region of the same size."""
    r0, r1, c0, c1 = shape_rect
    w = c1 - c0
    for start in list(range(TOK_W - w, -1, -1)):
        cand = (r0, r1, start, start + w)
        if not any(_overlap(cand, b) for b in boxes):
            return cand
    raise ValueError("no free region of that size")


def ascii_map(slices, frame_mask=None):
    """Text picture of the token grid: one letter per object (A, B, ...), '*' overlap."""
    grid = [["."] * TOK_W for _ in range(TOK_H)]
    legend = {}
    for i, (n, (r0, r1, c0, c1)) in enumerate(slices.items()):
        ch = chr(ord("A") + i % 26)
        legend[ch] = n
        for r in range(r0, r1):
            for c in range(c0, c1):
                grid[r][c] = ch if grid[r][c] == "." else "*"
    return "\n".join("".join(r) for r in grid), legend


if __name__ == "__main__":
    import argparse
    from common import GF_EXP, load_jobs

    ap = argparse.ArgumentParser(description="print the object token boxes of one generation")
    ap.add_argument("--gen-id", default="straight_domino_line__factual__rr")
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    a = ap.parse_args()
    job = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}[a.gen_id]
    sl = object_slices(job["boxes"])
    pic, legend = ascii_map(sl)
    print(pic)
    for ch, n in legend.items():
        r0, r1, c0, c1 = sl[n]
        print(f"{ch} {n}: rows {r0}-{r1}, cols {c0}-{c1}, {(r1 - r0) * (c1 - c0)} tokens/frame")
