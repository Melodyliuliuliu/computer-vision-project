"""
Token regions for patching straight_domino_line (and other single-line domino scenes).

The DiT sees a (F, TOK_H, TOK_W) token grid: F = 21 latent frames, 30 x 52 tokens
(832x480 / VAE 8 / patch 2). A region is a boolean mask over that grid. Boxes are the
first-frame object boxes (rerender/objects_2d.json via probing/common.load_jobs,
normalised (x0, x1, y0, y1), y from the top).

Regions
  upstream    the chain BEFORE the last domino: one rectangle from the left edge of the
              first domino to the right edge of the second-to-last domino, over the rows
              of the chain's dominoes, padded by --pad tokens; the end region is removed
              from it. Covers the dominoes and the gaps between them (where contact
              happens), and also the vases standing behind the chain.
  end         the last domino's box, padded by --pad tokens.
  background  every token outside upstream and end, minus a --guard ring around both.
  all         every token.
  shuffled    as many tokens as `upstream`, drawn at random (fixed seed) from the tokens
              outside the end region (+ guard). Control: same amount of patched state,
              wrong place.
All regions are restricted to latent frames --frames (default 1-20; frame 0 is the
conditioning frame).

The chain is every object whose name starts with "Domino" (vases etc. are not chain
members), ordered left to right by box centre. The last domino is the rightmost one
unless --end-object is given. In straight_domino_line: Domino_Teal (starter, receives
the force) -> Wood1 -> Wood2 -> Purple -> Purple.001 (end).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probing"))
from common import TOK_H, TOK_W, box_to_tokens  # noqa: E402

LAT_F = 21
REGION_NAMES = ("upstream", "end", "background", "all", "shuffled")


def chain_order(boxes: dict, prefix: str = "Domino"):
    """Chain dominoes, left to right by box centre."""
    names = [n for n in boxes if n.startswith(prefix)]
    return sorted(names, key=lambda n: (boxes[n][0] + boxes[n][1]) / 2)


def _rect(mask2d, r0, r1, c0, c1, pad):
    mask2d[max(0, r0 - pad):min(TOK_H, r1 + pad), max(0, c0 - pad):min(TOK_W, c1 + pad)] = True


def _dilate(mask2d, k):
    if k <= 0:
        return mask2d.copy()
    out = mask2d.copy()
    rows, cols = np.nonzero(mask2d)
    for r, c in zip(rows, cols):
        out[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1] = True
    return out


def build_regions(boxes: dict, frames=range(1, LAT_F), pad: int = 1, guard: int = 1,
                  end_object: str | None = None, shuffle_seed: int = 0, n_frames: int = LAT_F):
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

    r0 = min(tok[n][0] for n in ups)
    r1 = max(tok[n][1] for n in ups)
    c0 = min(tok[n][2] for n in ups)
    c1 = max(tok[n][3] for n in ups)
    up2d = np.zeros((TOK_H, TOK_W), bool)
    _rect(up2d, r0, r1, c0, c1, pad)
    up2d &= ~end2d

    used = _dilate(up2d | end2d, guard)
    bg2d = ~used
    all2d = np.ones((TOK_H, TOK_W), bool)

    fmask = np.zeros(n_frames, bool)
    fmask[list(frames)] = True

    def lift(m2d):
        return fmask[:, None, None] & m2d[None]

    regions = {"upstream": lift(up2d), "end": lift(end2d), "background": lift(bg2d), "all": lift(all2d)}
    # shuffled: same count as upstream, outside end (+guard), sampled over the 3D grid
    allowed = lift(~_dilate(end2d, guard))
    idx = np.flatnonzero(allowed)
    n = int(regions["upstream"].sum())
    rng = np.random.default_rng(shuffle_seed)
    pick = rng.choice(idx, size=min(n, idx.size), replace=False)
    sh = np.zeros(allowed.size, bool)
    sh[pick] = True
    regions["shuffled"] = sh.reshape(allowed.shape)

    info = {"chain": chain, "end": end, "upstream_objects": ups, "pad": pad, "guard": guard,
            "frames": [int(f) for f in np.flatnonzero(fmask)],
            "n_tokens": {k: int(v.sum()) for k, v in regions.items()},
            "upstream_rect_tokens": [int(r0), int(r1), int(c0), int(c1)], "end_tokens": list(map(int, tok[end]))}
    return regions, info


def flat_index(mask3d):
    """(F, TOK_H, TOK_W) bool -> sorted flat token indices into the DiT sequence."""
    return np.flatnonzero(mask3d.reshape(-1))


def ascii_map(regions, frame=10):
    """Text picture of one latent frame: U upstream, E end, . background, space guard."""
    lines = []
    for r in range(TOK_H):
        row = ""
        for c in range(TOK_W):
            if regions["end"][frame, r, c]:
                row += "E"
            elif regions["upstream"][frame, r, c]:
                row += "U"
            elif regions["background"][frame, r, c]:
                row += "."
            else:
                row += " "
        lines.append(row)
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    from common import GF_EXP, load_jobs

    ap = argparse.ArgumentParser(description="print the token regions of one generation")
    ap.add_argument("--gen-id", default="straight_domino_line__factual__rr")
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--pad", type=int, default=1)
    ap.add_argument("--guard", type=int, default=1)
    a = ap.parse_args()
    job = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}[a.gen_id]
    regs, info = build_regions(job["boxes"], pad=a.pad, guard=a.guard)
    print(info)
    print(ascii_map(regs))
