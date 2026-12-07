"""DESIGN §23 (D_DELIVERY_PLAN.md P2-2): §12's numeric-angle thinking run with the budget raised from 4096 to 8192
tokens, as a continuation of §12's own reasoning.

For each item (the 13 blocked items of §12 = the first 13 of items/angle_items.jsonl):
  - if §12's thinking ended by itself (not forced), a larger budget changes nothing: §12's record is copied with
    carried=True;
  - otherwise §12's thinking text up to the inserted stop text (its first 4096 tokens) is appended to the same prompt,
    and the same model continues with the same sampler (README thinking sampling; the presence penalty counts the
    carried-over tokens as generated, as in §12) for up to `budget` minus the prefix length more tokens, seeded with
    sha256(f"{seed}:{item_id}:cont"). If the budget runs out inside the thinking, Qwen's stop text is inserted and
    <= answer-budget tokens follow; if the thinking ended but the answer was cut off, the answer is continued
    (§12's --force-answer recipe).
Record fields as run_vlm.py (text = everything generated after the prompt: §12's prefix, the continuation, any
inserted stop text and the answer), plus prefix_tokens (length of the re-tokenised prefix), prefix_roundtrip (the
re-tokenised prefix decodes to the same text), n_cont (tokens generated in the continuation) and carried.

Usage (from force-physics-research):
  python -I vlm_qa/code/continue_think.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b \
      --prev vlm_qa/results/1204/qwen3.5-4b/raw_s1_angle_think4096.jsonl --items vlm_qa/items/angle_items.jsonl \
      --limit 13 --budget 8192 --out vlm_qa/results/1207 --tag s1_angle_think8192
Resumable: items already in the output are skipped. Weights local only (local_files_only, trust_remote_code=False).
"""
import argparse, hashlib, json, time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessorList

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_vlm import FORCE_TEXT, QwenThinkSampler, build_inputs, extend_inputs, parse_act  # noqa: E402

STOP_MARK = FORCE_TEXT.split("</think>")[0]          # "\n\nConsidering the limited time ... directly now.\n"


def prefix_text(r):
    """§12's thinking before its inserted stop text."""
    i = r["text"].find(STOP_MARK)
    assert i > 0, r["item_id"]
    return r["text"][:i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prev", type=Path, required=True, help="§12's raw output (budget 4096)")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=13)
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--answer-budget", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1204)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16", help="float32 for the CPU smoke test")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.items)][: args.limit]
    prev = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.prev)}
    odir = args.out / args.name
    odir.mkdir(parents=True, exist_ok=True)
    out_path = odir / f"raw_{args.tag}.jsonl"
    done = {json.loads(l)["item_id"] for l in open(out_path)} if out_path.exists() else set()
    proc = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, dtype=getattr(torch, args.dtype), local_files_only=True,
                                                        trust_remote_code=False).to(args.device).eval()
    end_id = tok.convert_tokens_to_ids("</think>")
    meta = dict(model_dir=str(args.model_dir), name=args.name, prev=str(args.prev), items=str(args.items), limit=args.limit,
                budget=args.budget, answer_budget=args.answer_budget, seed=args.seed, device=args.device, dtype=args.dtype,
                sampling="qwen-think (README thinking mode), presence penalty counts the carried-over prefix",
                force_text=FORCE_TEXT, torch=torch.__version__, transformers=transformers.__version__,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (odir / f"run_meta_{args.tag}.json").write_text(json.dumps(meta, indent=1))

    def sample_kw(L0):
        return dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                    logits_processor=LogitsProcessorList([QwenThinkSampler(L0)]))

    t_start, n_new = time.time(), 0
    with open(out_path, "a") as f:
        for it in items:
            if it["item_id"] in done:
                continue
            r12 = prev[it["item_id"]]
            ts = time.time()
            if not r12.get("hit_budget"):
                rec = dict(r12, carried=True)
            else:
                inputs, _ = build_inputs(proc, it, True)
                inputs = inputs.to(args.device)
                L0 = inputs["input_ids"].shape[1]
                pre = prefix_text(r12)
                pre_ids = tok.encode(pre, add_special_tokens=False)
                seq = torch.cat([inputs["input_ids"], torch.tensor([pre_ids], dtype=inputs["input_ids"].dtype, device=args.device)], 1)
                remaining = args.budget - len(pre_ids)
                seed = int(hashlib.sha256(f"{args.seed}:{it['item_id']}:cont".encode()).hexdigest()[:8], 16)
                torch.manual_seed(seed)
                with torch.no_grad():
                    gen = model.generate(**extend_inputs(inputs, seq), max_new_tokens=remaining, **sample_kw(L0))
                    n_cont = int(gen.shape[1] - seq.shape[1])
                    hit = n_cont >= remaining
                    forced = None
                    if hit:
                        seq2 = None
                        if not bool((gen[0, L0:] == end_id).any()):
                            forced = "insert_stop"
                            ins = torch.tensor([tok.encode(FORCE_TEXT, add_special_tokens=False)], dtype=gen.dtype, device=gen.device)
                            seq2 = torch.cat([gen, ins], 1)
                        elif parse_act(tok.decode(gen[0, L0:], skip_special_tokens=True)) is None:
                            forced = "continue"
                            seq2 = gen
                        if seq2 is not None:
                            gen = model.generate(**extend_inputs(inputs, seq2), max_new_tokens=args.answer_budget, **sample_kw(L0))
                pos = (gen[0, L0:] == end_id).nonzero()
                text = tok.decode(gen[0, L0:], skip_special_tokens=True)
                rec = dict(item_id=it["item_id"], model=args.name, n_tokens=L0, text=text, parsed=parse_act(text),
                           n_gen=int(gen.shape[1] - L0), seed=seed, prefix_tokens=len(pre_ids),
                           prefix_roundtrip=tok.decode(pre_ids, skip_special_tokens=True) == pre,
                           n_cont=n_cont, n_gen_phase1=len(pre_ids) + n_cont, hit_budget=hit, forced=forced,
                           n_think=int(pos[0, 0]) if len(pos) else None, carried=False)
            rec["sec"] = round(time.time() - ts, 2)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_new += 1
            print(f"[{args.name}] {it['item_id']}: carried={rec['carried']} n_gen={rec.get('n_gen')} forced={rec.get('forced')} "
                  f"parsed={rec.get('parsed')} {rec['sec']} s", flush=True)
    print(f"[{args.name}] {out_path.name}: done, {n_new} new items in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
