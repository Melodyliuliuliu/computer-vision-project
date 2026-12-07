"""DESIGN §19: unit test of QwenThinkSampler after the 2026-12-07 temperature edit (run: python -I vlm_qa/code/test_sampler.py).
(1) the default (thinking) path equals the pre-edit formula; (2) the instruct preset = penalty -> /T -> top-k -> top-p."""
import sys
import torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import run_vlm as R  # noqa: E402

torch.manual_seed(0)
V, L0 = 500, 7
for trial in range(200):
    ids = torch.randint(0, V, (1, L0 + 12))
    scores = torch.randn(1, V) * 3
    # old formula (pre-edit code, copied)
    gen = ids[:, L0:]
    seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, gen, True)
    s_old = scores - 1.5 * seen.to(scores.dtype)
    kth = torch.topk(s_old, 20, dim=-1).values[:, -1:]
    s_old = s_old.masked_fill(s_old < kth, float("-inf"))
    srt, idx = torch.sort(s_old, dim=-1, descending=True)
    p = torch.softmax(srt, dim=-1)
    drop = (p.cumsum(-1) - p) > 0.95
    s_old = s_old.masked_fill(torch.zeros_like(drop).scatter(1, idx, drop), float("-inf"))
    s_new = R.QwenThinkSampler(L0)(ids, scores.clone())
    assert torch.equal(torch.isinf(s_old), torch.isinf(s_new)) and torch.allclose(
        s_old[~torch.isinf(s_old)], s_new[~torch.isinf(s_new)]), trial
    # instruct preset against a plain reference
    q = R.QwenThinkSampler(L0, **R.QWEN_INSTRUCT)(ids, scores.clone())
    ref = (scores - 1.5 * seen.to(scores.dtype)) / 0.7
    order = torch.argsort(ref[0], descending=True)
    keep = order[:20]
    pk = torch.softmax(ref[0, keep], -1)
    n_keep = int((torch.cumsum(pk, 0) - pk <= 0.8).sum())
    kept = set(keep[:n_keep].tolist())
    got = set(torch.nonzero(~torch.isinf(q[0])).flatten().tolist())
    assert kept == got, (trial, sorted(kept), sorted(got))
    pq = torch.softmax(q[0], -1)
    pr = torch.zeros(V)
    pr[list(kept)] = torch.softmax(ref[0, list(kept)], -1)
    assert torch.allclose(pq, pr, atol=1e-6), trial
print("ok: default path identical to the old formula; instruct preset = penalty, /0.7, top-20, top-p 0.8 (200 trials)")
print("QWEN_INSTRUCT =", R.QWEN_INSTRUCT)
