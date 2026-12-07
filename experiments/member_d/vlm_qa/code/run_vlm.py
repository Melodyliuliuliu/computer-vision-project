"""Run a local VLM (transformers, MPS, bf16) on the Q&A items (DESIGN.md §5).

Multiple-choice and yes/no items are read from the next-token distribution right after the assistant prompt (thinking
off): p(option) = sum of the probabilities of the option's token variants ("A", " A"; "Yes", " Yes", "yes", " yes"),
renormalised over the options; `mass` is the unnormalised total (validity check: the model answers in format).
Generation items (I-act) are greedy-decoded.

Weights are local only (`local_files_only=True`, `trust_remote_code=False`).
Usage (from force-physics-research):
  python -I vlm_qa/code/run_vlm.py --model-dir vlm_qa/models/Qwen3.5-0.8B --name qwen3.5-0.8b \
      --items vlm_qa/items/s1_items.jsonl vlm_qa/items/s2_items.jsonl --out vlm_qa/results/1204
Resumable: items already in the output file are skipped.

Thinking verification (DESIGN.md §11; the defaults keep the original behaviour):
  --thinking --think-budget 4096 --sampling qwen-think --force-answer --tag s1_think4096
  qwen-think = the Qwen3.5 README's thinking-mode / general-task sampling (temperature 1.0, top_p 0.95, top_k 20,
  min_p 0, presence_penalty 1.5), seeded per item. --force-answer = Qwen's thinking-budget recipe: if the budget runs
  out inside the thinking, insert FORCE_TEXT and generate the answer (<= --answer-budget tokens); if the thinking ended
  but the answer was cut off, continue it. --tag writes raw_<tag>.jsonl and run_meta_<tag>.json.

Sampling robustness (DESIGN §19, added 2026-12-07): --sampling qwen-instruct --seed S = the README's instruct-mode
sampling (temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5), seeded per item; thinking off.
"""
import argparse, hashlib, json, re, time
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor, LogitsProcessorList

VARIANTS = {"A": ["A", " A"], "B": ["B", " B"], "C": ["C", " C"],
            "Yes": ["Yes", " Yes", "yes", " yes", "YES"], "No": ["No", " No", "no", " no", "NO"]}


def option_ids(tok, label):
    ids = set()
    for s in VARIANTS[label]:
        t = tok.encode(s, add_special_tokens=False)
        if len(t) == 1:
            ids.add(t[0])
    if not ids:
        raise RuntimeError(f"no single-token variant for {label!r}")
    return sorted(ids)


def build_inputs(proc, item, thinking, prefill=""):
    content = []
    img = None
    if item.get("image"):
        img = Image.open(item["image"]).convert("RGB")
        content.append({"type": "image"})
    content.append({"type": "text", "text": item["prompt"]})
    msgs = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=thinking) + prefill
    kw = dict(text=[text], return_tensors="pt")
    if img is not None:
        kw["images"] = [img]
    return proc(**kw), text


def parse_act(s):
    s2 = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    if "</think>" in s2:          # thinking runs: the prompt already opened <think>, so keep only the final answer
        s2 = s2.rsplit("</think>", 1)[1]
    m = re.search(r"\{[^{}]*\}", s2)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    out = {"object": str(d.get("object", "")).strip().lower(), "direction": str(d.get("direction", "")).strip().lower()}
    if "angle_deg" in d:          # I-angle items (DESIGN §12); I-act answers have no such key, so their output is unchanged
        out["angle_raw"] = str(d["angle_deg"])
        num = re.search(r"-?\d+(?:\.\d+)?", out["angle_raw"])
        out["angle_deg"] = float(num.group(0)) % 360 if num else None
    return out


# Qwen's thinking-budget early-stopping text (Qwen3 quickstart "thinking budget"; Qwen3 Technical Report §4.3)
FORCE_TEXT = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly "
              "now.\n</think>\n\n")


class QwenThinkSampler(LogitsProcessor):
    """Qwen3.5 README, thinking mode / general tasks: temperature 1.0, top_p 0.95, top_k 20, min_p 0,
    presence_penalty 1.5. One processor so the order is fixed (penalty, then temperature, then top-k, then top-p, as in
    vLLM); generate()'s own warpers are switched off (temperature 1.0, top_k 0, top_p 1.0). The penalty counts every
    token after the prompt, including an inserted stop-thinking text. `temperature` (default 1.0, i.e. no scaling) was
    added on 2026-12-07 for the instruct-mode preset (DESIGN §19); the default path is unchanged."""

    def __init__(self, prompt_len, presence=1.5, top_k=20, top_p=0.95, temperature=1.0):
        self.n, self.presence, self.top_k, self.top_p, self.temperature = prompt_len, presence, top_k, top_p, temperature

    def __call__(self, input_ids, scores):
        gen = input_ids[:, self.n:]
        if gen.shape[1]:
            seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, gen, True)
            scores = scores - self.presence * seen.to(scores.dtype)
        if self.temperature != 1.0:
            scores = scores / self.temperature
        kth = torch.topk(scores, self.top_k, dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
        srt, idx = torch.sort(scores, dim=-1, descending=True)
        p = torch.softmax(srt, dim=-1)
        drop = (p.cumsum(-1) - p) > self.top_p          # keep the smallest top set whose mass reaches top_p
        return scores.masked_fill(torch.zeros_like(drop).scatter(1, idx, drop), float("-inf"))


# Qwen3.5 README, instruct (non-thinking) mode / general tasks (DESIGN §19): temperature 0.7, top_p 0.8, top_k 20,
# min_p 0, presence_penalty 1.5, repetition_penalty 1.0
QWEN_INSTRUCT = dict(presence=1.5, top_k=20, top_p=0.8, temperature=0.7)


def extend_inputs(inputs, seq):
    """Inputs for a second generate() call whose prompt is `seq` (the first prompt + generated/inserted tokens)."""
    L, out = inputs["input_ids"].shape[1], {}
    for k, v in inputs.items():
        if k == "input_ids":
            out[k] = seq
        elif torch.is_tensor(v) and v.dim() == 2 and tuple(v.shape) == (1, L):   # attention_mask, token-type ids
            fill = 1 if k == "attention_mask" else 0
            out[k] = torch.cat([v, torch.full((1, seq.shape[1] - L), fill, dtype=v.dtype, device=v.device)], 1)
        else:
            out[k] = v
    return out


def generate_act(model, tok, inputs, args, item_id):
    """I-act generation. With the defaults (greedy, no forcing) this is the original single generate() call."""
    L0 = inputs["input_ids"].shape[1]
    budget = args.think_budget if args.thinking else args.max_new_tokens

    def kw():
        if args.sampling == "qwen-think":
            return dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                        logits_processor=LogitsProcessorList([QwenThinkSampler(L0)]))
        if args.sampling == "qwen-instruct":
            return dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                        logits_processor=LogitsProcessorList([QwenThinkSampler(L0, **QWEN_INSTRUCT)]))
        return dict(do_sample=False)

    info = {}
    if args.sampling != "greedy":
        info["seed"] = int(hashlib.sha256(f"{args.seed}:{item_id}".encode()).hexdigest()[:8], 16)
        torch.manual_seed(info["seed"])
    gen = model.generate(**inputs, max_new_tokens=budget, **kw())
    end_id = tok.convert_tokens_to_ids("</think>")
    n1 = int(gen.shape[1] - L0)
    info.update(n_gen_phase1=n1, hit_budget=n1 >= budget, forced=None)
    if args.force_answer and n1 >= budget:
        seq = None
        if not bool((gen[0, L0:] == end_id).any()):
            info["forced"] = "insert_stop"
            ins = torch.tensor([tok.encode(FORCE_TEXT, add_special_tokens=False)], dtype=gen.dtype, device=gen.device)
            seq = torch.cat([gen, ins], 1)
        elif parse_act(tok.decode(gen[0, L0:], skip_special_tokens=True)) is None:
            info["forced"] = "continue"
            seq = gen
        if seq is not None:
            gen = model.generate(**extend_inputs(inputs, seq), max_new_tokens=args.answer_budget, **kw())
    pos = (gen[0, L0:] == end_id).nonzero()
    info["n_think"] = int(pos[0, 0]) if len(pos) else None
    return tok.decode(gen[0, L0:], skip_special_tokens=True), int(gen.shape[1] - L0), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conds", nargs="*", default=None, help="only these conditions")
    ap.add_argument("--limit", type=int, default=None, help="first N items per file (smoke test)")
    ap.add_argument("--per-cond", type=int, default=None, help="first N items per condition (smoke test)")
    ap.add_argument("--thinking", action="store_true", help="exploratory: thinking on (generation items only)")
    ap.add_argument("--max-new-tokens", type=int, default=60)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--show-template", action="store_true", help="print the templated text of the first item per condition")
    ap.add_argument("--prefill", default="", help="text appended after the generation prompt, e.g. Gemma 4's documented "
                    "thinking-off answer format '<|channel>thought\\n<channel|>' (backslash-n is unescaped)")
    ap.add_argument("--think-budget", type=int, default=1024, help="max new tokens with --thinking")
    ap.add_argument("--answer-budget", type=int, default=128, help="max new tokens of the forced answer (--force-answer)")
    ap.add_argument("--sampling", choices=["greedy", "qwen-think", "qwen-instruct"], default="greedy",
                    help="qwen-instruct = the README's instruct-mode sampling (QWEN_INSTRUCT; DESIGN §19)")
    ap.add_argument("--seed", type=int, default=1204, help="per-item seed = sha256(f'{seed}:{item_id}') (sampling only)")
    ap.add_argument("--force-answer", action="store_true", help="Qwen thinking-budget recipe when the budget runs out")
    ap.add_argument("--tag", default=None, help="write raw_<tag>.jsonl and run_meta_<tag>.json")
    ap.add_argument("--parse-prefill", action="store_true", help="parse the JSON from prefill + generated text (DESIGN §12 "
                    "direct-answer control, prefill '{\"object\": \"'); off by default")
    args = ap.parse_args()
    args.prefill = args.prefill.replace("\\n", "\n")

    proc = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, dtype=torch.bfloat16, local_files_only=True,
                                                        trust_remote_code=False).to(args.device).eval()
    print(f"loaded {args.name} in {time.time() - t0:.0f}s", flush=True)
    ids = {k: option_ids(tok, k) for k in VARIANTS}
    odir = args.out / args.name
    odir.mkdir(parents=True, exist_ok=True)
    meta = dict(model_dir=str(args.model_dir), name=args.name, thinking=args.thinking,
                max_new_tokens=args.max_new_tokens, device=args.device, prefill=args.prefill,
                torch=torch.__version__, option_token_ids=ids)
    if args.tag:
        meta.update(tag=args.tag, items=[str(p) for p in args.items], think_budget=args.think_budget,
                    answer_budget=args.answer_budget, sampling=args.sampling, seed=args.seed,
                    force_answer=args.force_answer, force_text=FORCE_TEXT, transformers=transformers.__version__,
                    parse_prefill=args.parse_prefill,
                    started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (odir / (f"run_meta_{args.tag}.json" if args.tag else "run_meta.json")).write_text(json.dumps(meta, indent=1))
    for items_path in args.items:
        items = [json.loads(l) for l in open(items_path)]
        if args.conds:
            items = [it for it in items if it["cond"] in args.conds]
        if args.thinking:
            items = [it for it in items if it["kind"] == "gen"]
        if args.per_cond:
            seen = {}
            keep = []
            for it in items:
                seen[it["cond"]] = seen.get(it["cond"], 0) + 1
                if seen[it["cond"]] <= args.per_cond:
                    keep.append(it)
            items = keep
        if args.limit:
            items = items[: args.limit]
        suffix = "_think" if args.thinking else ""
        out_path = odir / (f"raw_{args.tag}.jsonl" if args.tag else f"raw_{items_path.stem.split('_')[0]}{suffix}.jsonl")
        done = set()
        if out_path.exists():
            done = {json.loads(l)["item_id"] for l in open(out_path)}
        shown = set()
        n_new, t_start = 0, time.time()
        with open(out_path, "a") as f:
            for it in items:
                if it["item_id"] in done:
                    continue
                inputs, text = build_inputs(proc, it, args.thinking, args.prefill)
                if args.show_template and it["cond"] not in shown:
                    shown.add(it["cond"])
                    print(f"--- template [{it['cond']}] ({inputs['input_ids'].shape[1]} tokens)\n{text[-700:]}\n", flush=True)
                inputs = inputs.to(args.device)
                ts = time.time()
                rec = dict(item_id=it["item_id"], model=args.name, n_tokens=int(inputs["input_ids"].shape[1]))
                with torch.no_grad():
                    if it["kind"] in ("mc", "yn"):
                        logits = model(**inputs).logits[0, -1].float()
                        pr = torch.softmax(logits, -1)
                        labels = it["letters"] if it["kind"] == "mc" else ["Yes", "No"]
                        raw = {L: float(pr[ids[L]].sum()) for L in labels}
                        mass = sum(raw.values())
                        rec.update(probs={L: raw[L] / mass for L in labels} if mass > 0 else None, mass=mass,
                                   top=[tok.decode([i]) for i in torch.topk(pr, 5).indices.tolist()])
                    else:
                        s, n_gen, info = generate_act(model, tok, inputs, args, it["item_id"])
                        rec.update(text=s, parsed=parse_act(args.prefill + s if args.parse_prefill else s), n_gen=n_gen, **info)
                        if args.parse_prefill:
                            rec["prefill"] = args.prefill
                rec["sec"] = round(time.time() - ts, 2)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n_new += 1
                if n_new % 25 == 0:
                    el = time.time() - t_start
                    print(f"[{args.name}] {out_path.name}: {n_new} new items, {el / n_new:.2f} s/item", flush=True)
        print(f"[{args.name}] {out_path.name}: done, {n_new} new items in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
