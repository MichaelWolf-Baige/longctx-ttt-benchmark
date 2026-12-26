#!/usr/bin/env python3
"""
Track 2 Minimal Mechanistic Diagnostic (GPU 0, ~4 min) on Qwen2.5-1.5B-Instruct:
  Tests 3 core questions BEFORE running full-scale RULER/LongBench:
    Q1: Natural-text haystack (PG-19) vs Repetitive haystack on 8K S-NIAH (needle outside SWA-2048)
    Q2: Prefix-only update (0..L-2048) vs Full-context update (0..L)
    Q3: LR & step sweep (1e-4 / 2e-4 / 5e-4, steps=1/3) on both RULER S-NIAH and LongBench (>3000 tok),
        tracking Accuracy/F1 AND Format Compliance & Dist-4 (forgetting/degradation guard!)
"""
import collections
import gc
import json
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, "./src")
from bench_track2_ruler_longbench import make_chat_prompt, greedy_generate, score_longbench, HAYSTACK_SENTENCE


def dist4(text: str) -> float:
    toks = list(text.strip())
    if len(toks) < 4:
        return 1.0
    ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return len(set(ngrams)) / len(ngrams)


def build_diag_suite(tok, lb_dir: Path, pg19_pt: Path):
    rng = random.Random(42)
    # Grab a real PG-19 English passage for natural haystack
    docs = torch.load(pg19_pt, map_location="cpu", weights_only=False)
    en_docs = [d for d in docs if d["lang"] == "en"]
    # Decode with our v5 tokenizer? Better: load raw text from LongBench qasper/narrativeqa as natural English haystack!
    qasper_p = list(lb_dir.rglob("qasper.jsonl"))[0]
    nat_texts = [json.loads(l)["context"] for l in open(qasper_p, encoding="utf-8")]
    nat_blob = "\n\n".join(nat_texts[:8])
    nat_ids = tok.encode(nat_blob, add_special_tokens=False)

    rep_ids = tok.encode(HAYSTACK_SENTENCE * 600, add_special_tokens=False)
    keys = ["amber-wolf", "cobalt-hawk", "emerald-fox", "crimson-lynx", "ivory-crane"]

    ruler_diag = []
    for kind, pool_ids in [("rep", rep_ids), ("nat", nat_ids)]:
        for i in range(5):
            depth = 0.15 + 0.08 * i  # 15%..47% of 8192 -> strictly outside last 2048!
            L_ctx = 7900
            ins = int(L_ctx * depth)
            k = keys[i]
            v = str(rng.randint(100000, 999999))
            needle = f"\nOne of the special magic numbers for {k} is: {v}.\n"
            prefix = tok.decode(pool_ids[i * 500 : i * 500 + ins], skip_special_tokens=True)
            suffix = tok.decode(pool_ids[i * 500 + ins : i * 500 + L_ctx], skip_special_tokens=True)
            ctx = prefix + needle + suffix
            q = f"What is the special magic number for {k} mentioned in the text above? Reply with ONLY the 6-digit number."
            ruler_diag.append({"kind": kind, "context": ctx, "question": q, "gold": v})

    # 12 LongBench items (>3000 tokens, 3 per task)
    specs = [
        ("multifieldqa_zh", "zh", "f1_zh", "请根据上面的文档内容，简洁准确地回答问题：{q}"),
        ("dureader", "zh", "rouge_l_zh", "请根据以上多篇文档内容，简洁准确地回答问题：{q}"),
        ("qasper", "en", "f1_en", "Based on the paper above, answer the question concisely: {q}"),
        ("hotpotqa", "en", "f1_en", "Based on the passages above, answer the question concisely: {q}"),
    ]
    lb_diag = []
    for task, lang, metric, q_tmpl in specs:
        p = list(lb_dir.rglob(f"{task}.jsonl"))[0]
        cnt = 0
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if len(tok.encode(r["context"], add_special_tokens=False)) > 3000:
                lb_diag.append({
                    "task": task, "lang": lang, "metric": metric,
                    "context": r["context"], "question": q_tmpl.format(q=r["input"]), "answers": r["answers"],
                })
                cnt += 1
                if cnt >= 3:
                    break
    return ruler_diag, lb_diag


def run_one(model, tok, base_fast_cpu, target_layers, context, question, device,
            method, swa_window=2048, ttt_chunk=1024, ttt_lr=2e-4, ttt_steps=1, prefix_only=True, max_new=32):
    ctx_ids = tok.encode(context, add_special_tokens=False)[:24000]
    if method == "Full_Attn":
        inp = tok(make_chat_prompt(tok, tok.decode(ctx_ids, skip_special_tokens=True), question), return_tensors="pt").input_ids.to(device)
        return greedy_generate(model, tok, inp, max_new_tokens=max_new)
    if method == "SWA_2048":
        inp = tok(make_chat_prompt(tok, tok.decode(ctx_ids[-swa_window:], skip_special_tokens=True), question), return_tensors="pt").input_ids.to(device)
        return greedy_generate(model, tok, inp, max_new_tokens=max_new)

    fast_params = []
    for li in target_layers:
        p = model.model.layers[li].mlp.down_proj.weight
        p.data.copy_(base_fast_cpu[li].to(device))
        p.requires_grad_(True)
        fast_params.append(p)

    if len(ctx_ids) > swa_window:
        opt = torch.optim.AdamW(fast_params, lr=ttt_lr, betas=(0.9, 0.95), weight_decay=0.0)
        upd_ids = ctx_ids[:-swa_window] if prefix_only else ctx_ids
        x_upd = torch.tensor([upd_ids], dtype=torch.long, device=device)
        L = x_upd.size(1)
        for s0 in range(0, L, ttt_chunk):
            seg = x_upd[:, s0 : min(L, s0 + ttt_chunk)]
            if seg.size(1) < 16:
                continue
            for _ in range(ttt_steps):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=seg, use_cache=False).logits
                    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), seg[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
                opt.step()

    for p in fast_params:
        p.requires_grad_(False)

    inp = tok(make_chat_prompt(tok, tok.decode(ctx_ids[-swa_window:], skip_special_tokens=True), question), return_tensors="pt").input_ids.to(device)
    pred = greedy_generate(model, tok, inp, max_new_tokens=max_new)
    for li in target_layers:
        model.model.layers[li].mlp.down_proj.weight.data.copy_(base_fast_cpu[li].to(device))
    return pred


def main():
    device = torch.device("cuda:0")
    model_dir = "./models/Qwen2.5-1.5B-Instruct"
    lb_dir = Path("./data/LongBench")
    pg19_pt = Path("./data/longctx_eval_32k.pt")
    out_p = Path("./raw_data/track2_mini_diag.json")

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    target_layers = list(range(n_layers - 6, n_layers))
    base_fast_cpu = {li: model.model.layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in target_layers}

    ruler_diag, lb_diag = build_diag_suite(tok, lb_dir, pg19_pt)
    print(f"Diag suite ready: RULER={len(ruler_diag)} (5 rep + 5 nat), LongBench={len(lb_diag)}", flush=True)

    configs = [
        ("Full_Attn", dict(method="Full_Attn")),
        ("SWA_2048", dict(method="SWA_2048")),
        ("TTFT_pref_lr1e-4_s1", dict(method="TTFT", ttt_lr=1e-4, ttt_steps=1, prefix_only=True)),
        ("TTFT_pref_lr2e-4_s1", dict(method="TTFT", ttt_lr=2e-4, ttt_steps=1, prefix_only=True)),
        ("TTFT_pref_lr5e-4_s1", dict(method="TTFT", ttt_lr=5e-4, ttt_steps=1, prefix_only=True)),
        ("TTFT_pref_lr2e-4_s3", dict(method="TTFT", ttt_lr=2e-4, ttt_steps=3, prefix_only=True)),
        ("TTFT_full_lr2e-4_s1", dict(method="TTFT", ttt_lr=2e-4, ttt_steps=1, prefix_only=False)),
    ]

    out = {}
    for name, cfg in configs:
        t0 = time.time()
        r_hits = {"rep": [], "nat": []}
        fmt_ok = []
        for it in ruler_diag:
            pred = run_one(model, tok, base_fast_cpu, target_layers, it["context"], it["question"], device, max_new=20, **cfg)
            r_hits[it["kind"]].append(1.0 if it["gold"] in pred else 0.0)
            fmt_ok.append(1.0 if re.search(r"\d{6}", pred) else 0.0)

        lb_scs, lb_d4 = [], []
        for it in lb_diag:
            pred = run_one(model, tok, base_fast_cpu, target_layers, it["context"], it["question"], device, max_new=64, **cfg)
            lb_scs.append(score_longbench(pred, it["answers"], it["lang"], it["metric"]))
            lb_d4.append(dist4(pred))

        rec = {
            "ruler_rep_pct": round(100.0 * sum(r_hits["rep"]) / len(r_hits["rep"]), 1),
            "ruler_nat_pct": round(100.0 * sum(r_hits["nat"]) / len(r_hits["nat"]), 1),
            "ruler_fmt_pct": round(100.0 * sum(fmt_ok) / len(fmt_ok), 1),
            "lb_mean": round(100.0 * sum(lb_scs) / len(lb_scs), 2),
            "lb_dist4": round(sum(lb_d4) / len(lb_d4), 3),
            "sec": round(time.time() - t0, 1),
        }
        out[name] = rec
        print(
            f"[{name:22s}] ({rec['sec']:5.1f}s) | RULER rep={rec['ruler_rep_pct']:5.1f}% nat={rec['ruler_nat_pct']:5.1f}% "
            f"fmt={rec['ruler_fmt_pct']:5.1f}% | LB_12={rec['lb_mean']:5.2f} | Dist4={rec['lb_dist4']:.3f}",
            flush=True,
        )

    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
