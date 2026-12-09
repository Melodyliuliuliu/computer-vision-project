"""
Token regions for patching straight_domino_line.

The DiT sees a (F, TOK_H, TOK_W) token grid: F = 21 latent frames, 30 x 52 tokens
(832x480 / VAE 8 / patch 2). A region is a boolean mask over that grid. Boxes are the
first-frame object boxes (rerender/objects_2d.json via probing/common.load_jobs,
normalised (x0, x1, y0, y1), y from the top) - the same boxes probing pools over.

Regions
  upstream  the chain BEFORE the last domino: one rectangle from the left edge of the
            first domino to the right edge of the second-to-last one, over the rows of
            the chain, padded by --pad tokens, minus the end region. Covers the dominoes
            and the gaps between them (where contact happens) and the vases behind them.
  end       the last domino's box, padded by --pad tokens.
  all       every token (used by the sanity checks).
All regions are restricted to latent frames --frames (default 1-20; frame 0 is the
conditioning frame).

Chain = objects whose name starts with "Domino", left to right by box centre:
Domino_Teal (receives the force) -> Wood1 -> Wood2 -> Purple -> Purple.001 (end).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "probing"))
from common import TOK_H, TOK_W, box_to_tokens  # noqa: E402

LAT_F = 21
REGION_NAMES = ("upstream", "end", "all")


def chain_order(boxes: dict, prefix: str = "Domino"):
    """Chain dominoes, left to right by box centre."""
    names = [n for n in boxes if n.startswith(prefix)]
    return sorted(names, key=lambda n: (boxes[n][0] + boxes[n][1]) / 2)


def _rect(mask2d, r0, r1, c0, c1, pad):
    mask2d[max(0, r0 - pad):min(TOK_H, r1 + pad), max(0, c0 - pad):min(TOK_W, c1 + pad)] = True


def build_regions(boxes: dict, frames=range(1, LAT_F), pad: int = 1,
                  end_object: str | None = None, n_frames: int = LAT_F):
    """-> (regions {name: bool array (F, TOK_H, TOK_W)}, info dict)."""
    chain = chain_order(boxes)
    if len(chain) < 2:
        raise ValueError(f"need at least 2 dominoes, got {chain}")
    end = end_object or chain[-1]
    if end not in boxes:
        raise ValueError(f"end object {end} not in {sorted(boxes)}")
    ups = [n for n in chain if n != end]
    tok = {n: box_to_tokens(boxes[n]) for n in chain}

    end2d = np.zeros((TOK_H, TOK_W), bool)
    _rect(end2d, *tok[end], pad)
    r0, r1 = min(tok[n][0] for n in ups), max(tok[n][1] for n in ups)
    c0, c1 = min(tok[n][2] for n in ups), max(tok[n][3] for n in ups)
    up2d = np.zeros((TOK_H, TOK_W), bool)
    _rect(up2d, r0, r1, c0, c1, pad)
    up2d &= ~end2d

    fmask = np.zeros(n_frames, bool)
    fmask[list(frames)] = True
    lift = lambda m2d: fmask[:, None, None] & m2d[None]  # noqa: E731
    regions = {"upstream": lift(up2d), "end": lift(end2d), "all": lift(np.ones((TOK_H, TOK_W), bool))}
    info = {"chain": chain, "end": end, "upstream_objects": ups, "pad": pad,
            "frames": [int(f) for f in np.flatnonzero(fmask)],
            "n_tokens": {k: int(v.sum()) for k, v in regions.items()},
            "upstream_rect_tokens": [int(r0), int(r1), int(c0), int(c1)], "end_tokens": list(map(int, tok[end]))}
    return regions, info


def flat_index(mask3d):
    """(F, TOK_H, TOK_W) bool -> sorted flat token indices into the DiT sequence."""
    return np.flatnonzero(mask3d.reshape(-1))


def ascii_map(regions, frame=10):
    """Text picture of one latent frame: U upstream, E end, . rest."""
    rows = []
    for r in range(TOK_H):
        rows.append("".join("E" if regions["end"][frame, r, c] else "U" if regions["upstream"][frame, r, c] else "."
                            for c in range(TOK_W)))
    return "\n".join(rows)


if __name__ == "__main__":
    import argparse
    from common import GF_EXP, load_jobs

    ap = argparse.ArgumentParser(description="print the token regions of one generation")
    ap.add_argument("--gen-id", default="straight_domino_line__factual__rr")
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--pad", type=int, default=1)
    a = ap.parse_args()
    job = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}[a.gen_id]
    regs, info = build_regions(job["boxes"], pad=a.pad)
    print(info)
    print(ascii_map(regs))
