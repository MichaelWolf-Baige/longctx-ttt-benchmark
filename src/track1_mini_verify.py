#!/usr/bin/env python3
"""
Track 1 Bulletproof Minimal Verification Suite (GPU 1, ~3 min):
  1. Full_Attn_NTK          : Zero-shot NTK-Aware RoPE scaling (alpha=8 for 4K->32K) as Oracle upper bound
  2. SWA_4096               : Compute-matched larger SWA window (model natively annealed at 4096)
  3. Online_TTFT_SingleFwd  : Fixed single-forward Online-TTFT (no redundant 24L forward!) + LR sweep (3e-3, 6e-3, 1e-2) + ||dW||/||W0||
  4. SWA_4096_Online_TTFT   : Verify Online-TTFT stacks monotonically on top of SWA_4096 (>4K memory gain)
  5. Chunk_Shuffle_Control  : Shuffle prefix chunks (0..16K) before evaluating 16K..32K to disentangle
                              style/lexical adaptation vs ordered long-range narrative memory!
"""
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "./pretrain")
sys.path.insert(0, "./src")
import train_v41_dense125m as base_mod
from bench_step1_online_ttft import BUCKETS, aggregate_bucket_stats, token_nll_from_logits, eval_swa_doc


def build_ntk_rope_cache(max_len: int, head_dim: int, base_theta: float, scale_factor: float, device):
    # NTK-Aware RoPE scaling: theta' = theta * scale^(d / (d - 2))
    theta_ntk = base_theta * (scale_factor ** (head_dim / (head_dim - 2)))
    inv_freq = 1.0 / (theta_ntk ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


@torch.no_grad()
def eval_full_attn_ntk_doc(model, ids: list, cos_ntk, sin_ntk, device) -> tuple:
    x = torch.tensor([ids], dtype=torch.long, device=device)
    L = x.size(1)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pos_ids = torch.arange(L, device=device).unsqueeze(0)
        h = model.emb(x)
        for blk in model.blocks:
            h = blk(h, cos_ntk, sin_ntk, pos_ids, block_mask=None)
        h = model.norm(h)
        h_shift = h[:, :-1, :]
        t_shift = x[:, 1:]
        nlls = []
        for s in range(0, h_shift.size(1), 2048):
            lc = model.head(h_shift[:, s : s + 2048, :])
            nlls.append(token_nll_from_logits(lc, t_shift[:, s : s + 2048]).cpu())
    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return torch.cat(nlls, dim=0), dt, vram_gb


def eval_online_ttft_single_fwd(
    model,
    base_params_cpu: dict,
    ids: list,
    device,
    adapt_layers: int = 6,
    lr: float = 3e-3,
    window: int = 2048,
    stride: int = 1024,
    shuffle_prefix_before: int = 0,
    seed: int = 42,
) -> tuple:
    """
    Fixed single-forward Online-TTFT (strictly causal):
      - Layers 0..(n-adapt-1) run under torch.no_grad() ONCE per chunk.
      - Layers (n-adapt)..(n-1) run ONCE with grad enabled:
          * Logits produced BEFORE opt.step() give strictly causal NLL (zero future leakage!)
          * Same logits compute CE loss -> backward -> opt.step() (no duplicate 24L forward!)
    """
    n_layers = len(model.blocks)
    split_idx = n_layers - adapt_layers
    target_indices = list(range(split_idx, n_layers))
    fast_params = []
    w0_norms = {}
    for li in target_indices:
        p = model.blocks[li].dn.weight
        p.data.copy_(base_params_cpu[li].to(device))
        p.requires_grad_(True)
        fast_params.append(p)
        w0_norms[li] = p.data.float().norm().item()

    opt = torch.optim.AdamW(fast_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    use_ids = list(ids)
    if shuffle_prefix_before > 0 and len(use_ids) > shuffle_prefix_before:
        # Shuffle 1024-token chunks in [0 .. shuffle_prefix_before] while keeping tail intact!
        rng = random.Random(seed)
        c_sz = stride
        prefix_chunks = [use_ids[i : i + c_sz] for i in range(0, shuffle_prefix_before, c_sz)]
        rng.shuffle(prefix_chunks)
        shuffled_prefix = [t for ch in prefix_chunks for t in ch]
        use_ids = shuffled_prefix + use_ids[shuffle_prefix_before:]

    x = torch.tensor([use_ids], dtype=torch.long, device=device)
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
        S = seg.size(1)
        pos_ids = torch.arange(S, device=device).unsqueeze(0)

        # Frozen prefix layers: single no_grad forward
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.emb(seg)
            for li in range(split_idx):
                h = model.blocks[li](h, model.cos, model.sin, pos_ids, block_mask=None)
        h_mid = h.detach()

        if end < L:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_cur = h_mid
                for li in target_indices:
                    h_cur = model.blocks[li](h_cur, model.cos, model.sin, pos_ids, block_mask=None)
                h_cur = model.norm(h_cur)
                logits_eval = model.head(h_cur[:, eval_from:-1, :])
                targets_eval = seg[:, eval_from + 1 :]
                nll_vec = F.cross_entropy(
                    logits_eval.reshape(-1, logits_eval.size(-1)).float(),
                    targets_eval.reshape(-1),
                    reduction="none",
                )
                loss = nll_vec.mean()
            # Record strictly causal NLL BEFORE opt.step()
            nll_all[pos : end - 1] = nll_vec.detach().cpu()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
            opt.step()
        else:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_cur = h_mid
                for li in target_indices:
                    h_cur = model.blocks[li](h_cur, model.cos, model.sin, pos_ids, block_mask=None)
                h_cur = model.norm(h_cur)
                logits_eval = model.head(h_cur[:, eval_from:-1, :])
                targets_eval = seg[:, eval_from + 1 :]
                nll_vec = token_nll_from_logits(logits_eval, targets_eval).cpu()
            nll_all[pos : end - 1] = nll_vec

        pos = end - 1
        if end == L:
            break

    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    rel_shifts = [
        (model.blocks[li].dn.weight.data.float() - base_params_cpu[li].to(device).float()).norm().item()
        / max(w0_norms[li], 1e-8)
        for li in target_indices
    ]
    mean_rel_shift = sum(rel_shifts) / len(rel_shifts)
    return nll_all, dt, vram_gb, mean_rel_shift


def main():
    device = torch.device("cuda:0")
    data_p = Path("./data/longctx_eval_32k.pt")
    ckpt_p = Path("./checkpoints/v5_204m_final_16p4B.pt")
    out_p = Path("./raw_data/track1_mini_verify.json")

    docs = torch.load(data_p, map_location="cpu", weights_only=False)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["max_len"] = 32768
    model = base_mod.MiniMindDense125M(**cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    base_dn_cpu = {i: blk.dn.weight.detach().cpu().clone() for i, blk in enumerate(model.blocks)}
    cos_ntk, sin_ntk = build_ntk_rope_cache(32768, cfg["d"] // cfg["nh"], cfg["rope_theta"], scale_factor=8.0, device=device)

    methods = [
        ("Full_Attn_NTK8x", lambda d: (*eval_full_attn_ntk_doc(model, d["input_ids"], cos_ntk, sin_ntk, device), 0.0)),
        ("SWA_4096", lambda d: (*eval_swa_doc(model, d["input_ids"], device, window=4096, stride=1024), 0.0)),
        ("Online_TTFT_w2048_lr3e-3_1fwd", lambda d: eval_online_ttft_single_fwd(model, base_dn_cpu, d["input_ids"], device, adapt_layers=6, lr=3e-3, window=2048, stride=1024)),
        ("Online_TTFT_w2048_lr6e-3_1fwd", lambda d: eval_online_ttft_single_fwd(model, base_dn_cpu, d["input_ids"], device, adapt_layers=6, lr=6e-3, window=2048, stride=1024)),
        ("Online_TTFT_w2048_lr1e-2_1fwd", lambda d: eval_online_ttft_single_fwd(model, base_dn_cpu, d["input_ids"], device, adapt_layers=6, lr=1e-2, window=2048, stride=1024)),
        ("Online_TTFT_w4096_lr3e-3_1fwd", lambda d: eval_online_ttft_single_fwd(model, base_dn_cpu, d["input_ids"], device, adapt_layers=6, lr=3e-3, window=4096, stride=1024)),
        ("Online_TTFT_w2048_lr3e-3_SHUFFLE16K", lambda d: eval_online_ttft_single_fwd(model, base_dn_cpu, d["input_ids"], device, adapt_layers=6, lr=3e-3, window=2048, stride=1024, shuffle_prefix_before=16384)),
    ]

    summary = {"methods": {}}
    for mname, fn in methods:
        gc.collect()
        torch.cuda.empty_cache()
        t_m = time.time()
        doc_res, shifts = [], []
        use_docs = [d for d in docs if d["len"] >= 32768] if "SHUFFLE16K" in mname else docs
        for d in use_docs:
            nll, dt, vram, rel_s = fn(d)
            doc_res.append({"id": d["id"], "lang": d["lang"], "len": d["len"], "nll": nll, "dt": dt, "vram_gb": vram})
            shifts.append(rel_s)
        for i, blk in enumerate(model.blocks):
            blk.dn.weight.data.copy_(base_dn_cpu[i].to(device))
            blk.dn.weight.requires_grad_(False)
        stats = aggregate_bucket_stats(doc_res)
        stats["mean_rel_weight_shift"] = round(sum(shifts) / max(1, len(shifts)), 5)
        summary["methods"][mname] = stats
        en_b = stats.get("en", {}).get("buckets", {})
        zh_b = stats.get("zh", {}).get("buckets", {})
        print(
            f"[{mname}] ({time.time()-t_m:.1f}s) | ALL={stats['all']['overall_nll']:.4f} | TPS={stats['all']['tok_per_sec']:.0f} | "
            f"VRAM={stats['all']['peak_vram_gb']:.2f}GB | dW/W0={stats['mean_rel_weight_shift']:.4f}",
            flush=True,
        )
        if en_b:
            print("  EN: " + " | ".join(f"{k}={v['nll']:.4f}" for k, v in en_b.items()), flush=True)
        if zh_b:
            print("  ZH: " + " | ".join(f"{k}={v['nll']:.4f}" for k, v in zh_b.items()), flush=True)

    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
