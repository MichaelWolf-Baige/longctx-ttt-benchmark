#!/usr/bin/env python3
"""
Track 2 Formal Large-Sample Benchmark on Qwen2.5-1.5B-Instruct:
  - RULER (Natural-Text Haystack, 4K / 8K / 16K / 32K, S-NIAH + MK-NIAH, 30 items/length = 120 items)
  - LongBench (>3000 real tokens strictly filtered, 4 bilingual tasks x 30 items = 120 items)
  - Tracks Accuracy/F1/ROUGE-L AND Format Compliance + Dist-4 + Peak VRAM + Latency!
  - Supports `--methods` sharding for 2xRTX 3090 parallel execution.
"""
import argparse
import collections
import gc
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "./src")
from bench_track2_ruler_longbench import make_chat_prompt, greedy_generate, score_longbench


def dist4(text: str) -> float:
    toks = list(text.strip())
    if len(toks) < 4:
        return 1.0
    ng = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return len(set(ng)) / len(ng)


def build_formal_ruler(tok, lb_dir: Path, lengths=(4096, 8192, 16384, 32768), n_per_task=15, seed=42):
    rng = random.Random(seed)
    # Build large natural English haystack pool from qasper papers (no repetitive-sentence bias!)
    qasper_p = list(lb_dir.rglob("qasper.jsonl"))[0]
    nat_texts = [json.loads(l)["context"] for l in open(qasper_p, encoding="utf-8")]
    nat_ids = tok.encode("\n\n".join(nat_texts[:40]), add_special_tokens=False)
    pool_len = len(nat_ids)

    keys_pool = [
        "amber-wolf", "cobalt-hawk", "emerald-fox", "crimson-lynx", "ivory-crane",
        "silver-owl", "golden-deer", "violet-bear", "scarlet-seal", "indigo-crow",
        "bronze-hare", "jade-otter", "onyx-swan", "pearl-kite", "ruby-mink",
    ]

    items = []
    for L in lengths:
        ctx_budget = L - 160
        for idx in range(n_per_task):
            # Needle depth 10%..65% -> strictly outside SWA-2048 for all lengths >= 8K, and mostly outside for 4K!
            depth = 0.10 + 0.55 * (idx / max(1, n_per_task - 1))
            base_off = (idx * 3571 + L) % max(1, pool_len - ctx_budget - 500)

            # 1. S-NIAH (single key)
            k_t = keys_pool[idx % len(keys_pool)]
            v_t = str(rng.randint(100000, 999999))
            needle = f"\n[IMPORTANT RECORD] The special magic number for {k_t} is {v_t}.\n"
            ins = int(ctx_budget * depth)
            pre = tok.decode(nat_ids[base_off : base_off + ins], skip_special_tokens=True)
            suf = tok.decode(nat_ids[base_off + ins : base_off + ctx_budget], skip_special_tokens=True)
            items.append({
                "task": "S-NIAH", "length": L, "context": pre + needle + suf,
                "question": f"What is the special magic number for {k_t} mentioned in the text above? Reply with ONLY the 6-digit number.",
                "gold": v_t,
            })

            # 2. MK-NIAH (4 distractor keys, 1 target)
            ks = rng.sample(keys_pool, 4)
            vs = [str(rng.randint(100000, 999999)) for _ in range(4)]
            t_i = rng.randrange(4)
            pos_list = sorted([int(ctx_budget * d) for d in [0.12, 0.28, 0.45, 0.62]])
            parts = []
            prev = 0
            for p_i, kk, vv in zip(pos_list, ks, vs):
                parts.append(tok.decode(nat_ids[base_off + prev : base_off + p_i], skip_special_tokens=True))
                parts.append(f"\n[IMPORTANT RECORD] The special magic number for {kk} is {vv}.\n")
                prev = p_i
            parts.append(tok.decode(nat_ids[base_off + prev : base_off + ctx_budget], skip_special_tokens=True))
            items.append({
                "task": "MK-NIAH", "length": L, "context": "".join(parts),
                "question": f"What is the special magic number for {ks[t_i]} mentioned in the text above? Reply with ONLY the 6-digit number.",
                "gold": vs[t_i],
            })
    return items


def build_formal_longbench(tok, lb_dir: Path, n_per_task=30, min_tokens=3000):
    specs = [
        ("multifieldqa_zh", "zh", "f1_zh", "请根据上面的文档内容，简洁准确地回答问题：{q}"),
        ("dureader", "zh", "rouge_l_zh", "请根据以上多篇文档内容，简洁准确地回答问题：{q}"),
        ("qasper", "en", "f1_en", "Based on the paper above, answer the question concisely: {q}"),
        ("hotpotqa", "en", "f1_en", "Based on the passages above, answer the question concisely: {q}"),
    ]
    items = []
    for task, lang, metric, q_tmpl in specs:
        p = list(lb_dir.rglob(f"{task}.jsonl"))[0]
        cnt = 0
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if len(tok.encode(r["context"], add_special_tokens=False)) > min_tokens:
                items.append({
                    "task": task, "lang": lang, "metric": metric,
                    "context": r["context"], "question": q_tmpl.format(q=r["input"]), "answers": r["answers"],
                })
                cnt += 1
                if cnt >= n_per_task:
                    break
    return items


def run_item(model, tok, base_fast_cpu, context, question, device, max_new, cfg):
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    ctx_ids = tok.encode(context, add_special_tokens=False)[:32000]
    method = cfg["method"]

    if method == "Full_Attn":
        inp = tok(make_chat_prompt(tok, tok.decode(ctx_ids, skip_special_tokens=True), question), return_tensors="pt").input_ids.to(device)
        pred = greedy_generate(model, tok, inp, max_new_tokens=max_new)
        return pred, time.time() - t0, torch.cuda.max_memory_allocated(device) / (1024**3)

    swa_w = cfg.get("swa_window", 2048)
    if method == "SWA_2048":
        inp = tok(make_chat_prompt(tok, tok.decode(ctx_ids[-swa_w:], skip_special_tokens=True), question), return_tensors="pt").input_ids.to(device)
        pred = greedy_generate(model, tok, inp, max_new_tokens=max_new)
        return pred, time.time() - t0, torch.cuda.max_memory_allocated(device) / (1024**3)

    # Online-TTFT (prefix-only update on dropped prefix 0..L-swa_w)
    target_layers = cfg["target_layers"]
    fast_params = []
    for li in target_layers:
        p = model.model.layers[li].mlp.down_proj.weight
        p.data.copy_(base_fast_cpu[li].to(device))
        p.requires_grad_(True)
        fast_params.append(p)

    if len(ctx_ids) > swa_w:
        opt = torch.optim.AdamW(fast_params, lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.0)
        upd_ids = ctx_ids[:-swa_w]
        x_upd = torch.tensor([upd_ids], dtype=torch.long, device=device)
        L_u = x_upd.size(1)
        chunk = cfg.get("chunk", 1024)
        for s0 in range(0, L_u, chunk):
            seg = x_upd[:, s0 : min(L_u, s0 + chunk)]
            if seg.size(1) < 16:
                continue
            for _ in range(cfg.get("steps", 1)):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=seg, use_cache=False).logits
                    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), seg[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
                opt.step()

    for p in fast_params:
        p.requires_grad_(False)

    inp = tok(make_chat_prompt(tok, tok.decode(ctx_ids[-swa_w:], skip_special_tokens=True), question), return_tensors="pt").input_ids.to(device)
    pred = greedy_generate(model, tok, inp, max_new_tokens=max_new)

    for li in target_layers:
        model.model.layers[li].mlp.down_proj.weight.data.copy_(base_fast_cpu[li].to(device))

    return pred, time.time() - t0, torch.cuda.max_memory_allocated(device) / (1024**3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--ruler_n", type=int, default=15)
    ap.add_argument("--lb_n", type=int, default=30)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    model_dir = "./models/Qwen2.5-1.5B-Instruct"
    lb_dir = Path("./data/LongBench")

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    all_target = list(range(n_layers - 6, n_layers))
    base_fast_cpu = {li: model.model.layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in all_target}

    METHOD_MAP = {
        "Full_Attn": dict(method="Full_Attn"),
        "SWA_2048": dict(method="SWA_2048", swa_window=2048),
        "Online_TTFT_gentle": dict(method="TTFT", swa_window=2048, target_layers=list(range(n_layers - 2, n_layers)), lr=3e-5, steps=1, chunk=1024),
        "Online_TTFT_aggr": dict(method="TTFT", swa_window=2048, target_layers=all_target, lr=2e-4, steps=1, chunk=1024),
    }

    ruler_items = build_formal_ruler(tok, lb_dir, n_per_task=args.ruler_n)
    lb_items = build_formal_longbench(tok, lb_dir, n_per_task=args.lb_n, min_tokens=3000)
    print(f"Formal Track 2 Ready: RULER={len(ruler_items)} items, LongBench={len(lb_items)} items | running={args.methods}", flush=True)

    out = {"ruler": {}, "longbench": {}}
    for mname in args.methods:
        cfg = METHOD_MAP[mname]
        gc.collect()
        torch.cuda.empty_cache()

        # 1. RULER
        r_by_len = collections.defaultdict(lambda: collections.defaultdict(list))
        r_fmt, r_times, r_vrams = [], [], []
        for it in ruler_items:
            pred, dt, vr = run_item(model, tok, base_fast_cpu, it["context"], it["question"], device, 20, cfg)
            r_by_len[str(it["length"])][it["task"]].append(1.0 if it["gold"] in pred else 0.0)
            r_fmt.append(1.0 if re.search(r"\d{6}", pred) else 0.0)
            r_times.append(dt)
            r_vrams.append(vr)
        r_sum = {
            "avg_sec": round(sum(r_times) / len(r_times), 3),
            "peak_vram_gb": round(max(r_vrams), 2),
            "format_compliance_pct": round(100.0 * sum(r_fmt) / len(r_fmt), 1),
            "by_length": {},
        }
        for L_str in ["4096", "8192", "16384", "32768"]:
            td, all_h = {}, []
            for tk, hs in r_by_len[L_str].items():
                td[tk] = round(100.0 * sum(hs) / len(hs), 1)
                all_h.extend(hs)
            td["mean"] = round(100.0 * sum(all_h) / max(1, len(all_h)), 1)
            r_sum["by_length"][L_str] = td
        out["ruler"][mname] = r_sum
        print(
            f"[RULER {mname}] 4K={r_sum['by_length']['4096']['mean']}% | 8K={r_sum['by_length']['8192']['mean']}% | "
            f"16K={r_sum['by_length']['16384']['mean']}% | 32K={r_sum['by_length']['32768']['mean']}% | "
            f"fmt={r_sum['format_compliance_pct']}% | avg={r_sum['avg_sec']}s | VRAM={r_sum['peak_vram_gb']}GB",
            flush=True,
        )

        # 2. LongBench
        lb_by_task = collections.defaultdict(list)
        lb_d4, lb_times, lb_vrams = [], [], []
        for it in lb_items:
            pred, dt, vr = run_item(model, tok, base_fast_cpu, it["context"], it["question"], device, 64, cfg)
            lb_by_task[it["task"]].append(score_longbench(pred, it["answers"], it["lang"], it["metric"]))
            lb_d4.append(dist4(pred))
            lb_times.append(dt)
            lb_vrams.append(vr)
        lb_sum = {
            "avg_sec": round(sum(lb_times) / len(lb_times), 3),
            "peak_vram_gb": round(max(lb_vrams), 2),
            "mean_dist4": round(sum(lb_d4) / len(lb_d4), 3),
            "by_task": {},
        }
        all_s = []
        for tk, scs in lb_by_task.items():
            lb_sum["by_task"][tk] = round(100.0 * sum(scs) / len(scs), 2)
            all_s.extend(scs)
        lb_sum["mean"] = round(100.0 * sum(all_s) / max(1, len(all_s)), 2)
        out["longbench"][mname] = lb_sum
        print(
            f"[LongBench {mname}] mean={lb_sum['mean']} | "
            + " | ".join(f"{k}={v}" for k, v in lb_sum["by_task"].items())
            + f" | dist4={lb_sum['mean_dist4']} | avg={lb_sum['avg_sec']}s | VRAM={lb_sum['peak_vram_gb']}GB",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
