#!/usr/bin/env python3
"""
TTT Thesis - Track 1, Step 1:
Controlled Long-Context (2K -> 32K) Comparison on V5-204M (24L x 768d, model_final_16p4B.pt):
  1. Full_Attn         : Standard Full Causal Attention (RoPE theta=500k extrapolated up to 32K)
  2. SWA_2048          : Sliding Window Attention (window=2048, stride=1024, O(1) memory, forgets >2K)
  3. TTT_NTP_Last6_lr1 : Strictly causal chunked TTT-NTP (w=2048, chunk=1024, update last 6 MLP dn, lr=1e-3)
  4. TTT_NTP_Last6_lr3 : Same with lr=3e-3 (adaptation speed ablation)
  5. TTT_NTP_Last12    : Update last 12 MLP dn (layer-depth ablation)

STRICT CAUSALITY GUARANTEE (ZERO DATA LEAKAGE):
  For every chunk C_k, token-level NLL on C_k is ALWAYS evaluated BEFORE taking the TTT gradient step on C_k.
  Weights are restored bit-identically to base_state before every new document.
"""
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "./pretrain")
import train_v41_dense125m as base_mod


BUCKETS = [
    ("0-2K", 0, 2048),
    ("2K-4K", 2048, 4096),
    ("4K-8K", 4096, 8192),
    ("8K-16K", 8192, 16384),
    ("16K-32K", 16384, 32768),
]


def token_nll_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # logits: [1, T, V], targets: [1, T] -> returns [T] float32 NLL
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        targets.reshape(-1),
        reduction="none",
    )


@torch.no_grad()
def eval_full_attn_doc(model, ids: list, device) -> tuple:
    """Evaluate full causal attention across the entire document (up to 32K)."""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    L = x.size(1)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    # Chunked LM head to avoid giant [1, 32768, 32064] logits OOM while keeping full 32K causal attention
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pos_ids = torch.arange(L, device=device).unsqueeze(0)
        h = model.emb(x)
        for blk in model.blocks:
            h = blk(h, model.cos, model.sin, pos_ids, block_mask=None)
        h = model.norm(h)
        h_shift = h[:, :-1, :]
        t_shift = x[:, 1:]
        nlls = []
        chunk = 2048
        for s in range(0, h_shift.size(1), chunk):
            lc = model.head(h_shift[:, s : s + chunk, :])
            nlls.append(token_nll_from_logits(lc, t_shift[:, s : s + chunk]).cpu())
    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return torch.cat(nlls, dim=0), dt, vram_gb


@torch.no_grad()
def eval_swa_doc(model, ids: list, device, window: int = 2048, stride: int = 1024) -> tuple:
    """Sliding Window Attention baseline (window=2048, stride=1024, local RoPE 0..window-1)."""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    L = x.size(1)
    nll_all = torch.zeros(L - 1, dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    pos = 0
    while pos < L - 1:
        end = min(pos + stride, L) if pos > 0 else min(window, L)
        start = max(0, end - window)
        seg = x[:, start:end]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(seg, return_logits=True)
        seg_nll = token_nll_from_logits(logits[:, :-1, :], seg[:, 1:]).cpu()
        # Only score newly covered target positions [pos .. end-2]
        eval_from = pos - start
        nll_all[pos : end - 1] = seg_nll[eval_from:]
        pos = end - 1
        if end == L:
            break

    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return nll_all, dt, vram_gb


def eval_ttt_ntp_doc(
    model,
    base_params_cpu: dict,
    ids: list,
    device,
    adapt_layers: int = 6,
    lr: float = 1e-3,
    window: int = 2048,
    stride: int = 1024,
    steps_per_chunk: int = 1,
) -> tuple:
    """
    Strictly causal TTT-NTP (Ouyang et al., EMNLP 2026):
      - Restore fast weights to base_params_cpu at document start
      - For each sliding chunk:
          1) EVALUATE NLL on newly uncovered tokens strictly BEFORE updating
          2) UPDATE last `adapt_layers` MLP `dn` weights using NTP loss on the new chunk
    """
    # Restore clean base fast weights
    n_layers = len(model.blocks)
    target_indices = list(range(n_layers - adapt_layers, n_layers))
    fast_params = []
    for li in target_indices:
        p = model.blocks[li].dn.weight
        p.data.copy_(base_params_cpu[li].to(device))
        p.requires_grad_(True)
        fast_params.append(p)

    opt = torch.optim.AdamW(fast_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    L = x.size(1)
    nll_all = torch.zeros(L - 1, dtype=torch.float32)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    pos = 0
    while pos < L - 1:
        end = min(pos + stride, L) if pos > 0 else min(window, L)
        start = max(0, end - window)
        seg = x[:, start:end]
        eval_from = pos - start

        # Step 1: Strictly causal evaluation BEFORE updating on this chunk
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(seg, return_logits=True)
        seg_nll = token_nll_from_logits(logits[:, :-1, :], seg[:, 1:]).cpu()
        nll_all[pos : end - 1] = seg_nll[eval_from:]

        # Step 2: Online TTT-NTP gradient update on this chunk (skip if last chunk)
        if end < L:
            for _ in range(steps_per_chunk):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Forward only needs grad from target_indices[0] onward!
                    # Standard forward with frozen earlier layers automatically skips early grads.
                    logits_tr = model(seg, return_logits=True)
                    loss = F.cross_entropy(
                        logits_tr[:, eval_from:-1, :].reshape(-1, logits_tr.size(-1)).float(),
                        seg[:, eval_from + 1 :].reshape(-1),
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
                opt.step()

        pos = end - 1
        if end == L:
            break

    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return nll_all, dt, vram_gb


def aggregate_bucket_stats(doc_results: list) -> dict:
    out = {}
    for lang_filter in ["all", "zh", "en"]:
        sub = [r for r in doc_results if lang_filter == "all" or r["lang"] == lang_filter]
        if not sub:
            continue
        b_stats = {}
        for bname, s0, s1 in BUCKETS:
            vals = []
            for r in sub:
                nll = r["nll"]
                if len(nll) > s0:
                    seg = nll[s0 : min(s1, len(nll))]
                    if len(seg) > 0:
                        vals.append(seg.mean().item())
            if vals:
                mean_nll = sum(vals) / len(vals)
                b_stats[bname] = {
                    "nll": round(mean_nll, 4),
                    "ppl": round(math.exp(min(20.0, mean_nll)), 2),
                    "n_docs": len(vals),
                }
        all_nll = sum(r["nll"].mean().item() for r in sub) / len(sub)
        total_tok = sum(len(r["nll"]) for r in sub)
        total_sec = sum(r["dt"] for r in sub)
        out[lang_filter] = {
            "overall_nll": round(all_nll, 4),
            "overall_ppl": round(math.exp(min(20.0, all_nll)), 2),
            "tok_per_sec": round(total_tok / max(total_sec, 1e-6), 1),
            "peak_vram_gb": round(max(r["vram_gb"] for r in sub), 2),
            "buckets": b_stats,
        }
    return out


def main():
    device = torch.device("cuda:0")
    data_p = Path("./data/longctx_eval_32k.pt")
    ckpt_p = Path("./checkpoints/v5_204m_final_16p4B.pt")
    out_p = Path("./raw_data/step1_204m_ttt_ntp.json")

    docs = torch.load(data_p, map_location="cpu", weights_only=False)
    print(f"Loaded {len(docs)} held-out long docs (zh={sum(d['lang']=='zh' for d in docs)}, en={sum(d['lang']=='en' for d in docs)})", flush=True)

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["max_len"] = 32768
    model = base_mod.MiniMindDense125M(**cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Save CPU copies of all MLP dn weights for bit-exact per-doc reset
    base_dn_cpu = {i: blk.dn.weight.detach().cpu().clone() for i, blk in enumerate(model.blocks)}

    methods = [
        ("Full_Attn", lambda d: eval_full_attn_doc(model, d["input_ids"], device)),
        ("SWA_2048", lambda d: eval_swa_doc(model, d["input_ids"], device, window=2048, stride=1024)),
        ("TTT_NTP_L6_lr1e-3", lambda d: eval_ttt_ntp_doc(model, base_dn_cpu, d["input_ids"], device, adapt_layers=6, lr=1e-3)),
        ("TTT_NTP_L6_lr3e-3", lambda d: eval_ttt_ntp_doc(model, base_dn_cpu, d["input_ids"], device, adapt_layers=6, lr=3e-3)),
        ("TTT_NTP_L12_lr1e-3", lambda d: eval_ttt_ntp_doc(model, base_dn_cpu, d["input_ids"], device, adapt_layers=12, lr=1e-3)),
    ]

    summary = {"model": str(ckpt_p), "num_docs": len(docs), "methods": {}}

    for mname, fn in methods:
        gc.collect()
        torch.cuda.empty_cache()
        t_m = time.time()
        doc_res = []
        for d in docs:
            nll, dt, vram = fn(d)
            doc_res.append({"id": d["id"], "lang": d["lang"], "len": d["len"], "nll": nll, "dt": dt, "vram_gb": vram})
        # Restore weights after TTT method
        for i, blk in enumerate(model.blocks):
            blk.dn.weight.data.copy_(base_dn_cpu[i].to(device))
            blk.dn.weight.requires_grad_(False)
        stats = aggregate_bucket_stats(doc_res)
        summary["methods"][mname] = stats
        zh_b = stats.get("zh", {}).get("buckets", {})
        en_b = stats.get("en", {}).get("buckets", {})
        print(
            f"\n[{mname}] ({time.time()-t_m:.1f}s) | ALL NLL={stats['all']['overall_nll']:.4f} (PPL={stats['all']['overall_ppl']:.2f}) "
            f"| TPS={stats['all']['tok_per_sec']:.0f} | VRAM={stats['all']['peak_vram_gb']:.2f}GB",
            flush=True,
        )
        if zh_b:
            print("  ZH NLL by pos: " + " | ".join(f"{k}={v['nll']:.4f}" for k, v in zh_b.items()), flush=True)
        if en_b:
            print("  EN NLL by pos: " + " | ".join(f"{k}={v['nll']:.4f}" for k, v in en_b.items()), flush=True)

    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
