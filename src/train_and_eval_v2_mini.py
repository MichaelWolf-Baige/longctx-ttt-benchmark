#!/usr/bin/env python3
"""
Single-GPU Fast Minimal Controlled Ablation (30M tokens on pure_long_4096, ~7 min) for Track 1 V2:
  - Trains V5TTTV2Model (Delta-Rule + LM-aligned next-token Conv1D) with swa_window=512 on 100% pure >=4096 docs
  - Immediately evaluates on longctx_eval_32k.pt with DECOUPLED swa_stride=1024 (identical to SWA_2048!)
  - Runs BOTH `TTT_ON` and `TTT_OFF (delta_scale=0)` on the exact same checkpoint to prove causal fast-weight gain!
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

sys.path.insert(0, "./pretrain")
sys.path.insert(0, "./src")
import train_v41_dense125m as base_mod
from bench_step1_online_ttft import aggregate_bucket_stats, token_nll_from_logits
from ttt_modules_v2 import build_v5_ttt_v2, newton_schulz_5, flex_attention as compiled_flex

base_mod.flex_attention = compiled_flex


def get_cosine_lr(step, total_steps, peak_lr, min_lr, warmup_steps):
    if step <= warmup_steps:
        return peak_lr * step / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def eval_v2_decoupled_doc(model, ids: list, device, swa_window: int = 2048, swa_stride: int = 1024, chunk_size: int = 512, ttt_off: bool = False):
    """
    STRICTLY DECOUPLED evaluation:
      - Sliding window = swa_window (2048), sliding stride = swa_stride (1024, identical to SWA_2048!)
      - Inside the newly uncovered stride [eval_from:], fast weights read & update in chunks of `chunk_size`
      - Zero double-counting, zero future leakage!
    """
    x = torch.tensor([ids], dtype=torch.long, device=device)
    L = x.size(1)
    nll_all = torch.zeros(L - 1, dtype=torch.float32)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    fast_states = None
    pos = 0
    while pos < L - 1:
        end = min(pos + swa_stride, L) if pos > 0 else min(swa_window, L)
        start = max(0, end - swa_window)
        seg = x[:, start:end]
        eval_from = pos - start
        S = seg.size(1)
        pos_ids = torch.arange(S, device=device).unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x0 = model.emb(seg)
            # Compute next-token target strictly inside the new segment [eval_from:] per chunk_size
            x0_new_t = model.compute_chunked_ntp_target(x0[:, eval_from:, :], chunk_size) if not ttt_off else None
            h = x0
            new_states = []
            for i, blk in enumerate(model.blocks):
                if i >= model.ttt_start:
                    B_s, L_s, D_s = h.shape
                    h1 = blk.base.n1(h)
                    q = blk.base.qn(blk.base.q(h1).view(B_s, L_s, blk.base.nh, blk.base.hd)).transpose(1, 2)
                    k = blk.base.kn(blk.base.k(h1).view(B_s, L_s, blk.base.nkv, blk.base.hd)).transpose(1, 2)
                    v = blk.base.v(h1).view(B_s, L_s, blk.base.nkv, blk.base.hd).transpose(1, 2)
                    q, k = base_mod.apply_rope(q, k, model.cos, model.sin, pos_ids)
                    q, k = q.to(v.dtype), k.to(v.dtype)
                    if blk.base.nh != blk.base.nkv:
                        rep = blk.base.nh // blk.base.nkv
                        k = k.repeat_interleave(rep, dim=1)
                        v = v.repeat_interleave(rep, dim=1)
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    y = y.transpose(1, 2).contiguous().view(B_s, L_s, D_s)
                    h = h + blk.base.o(y)

                    h2 = blk.base.n2(h)
                    z = F.silu(blk.base.g(h2)) * blk.base.u(h2)
                    slow_out = blk.base.dn(z)

                    if ttt_off:
                        h = h + slow_out
                        new_states.append(None)
                        continue

                    st_in = fast_states[i - model.ttt_start] if fast_states is not None else None
                    if st_in is None:
                        dW = h.new_zeros((B_s, D_s, blk.inter_dim), dtype=torch.float32)
                        M = h.new_zeros((B_s, D_s, blk.inter_dim), dtype=torch.float32) if blk.mode == "lact_delta_muon" else None
                    else:
                        dW = st_in["dW"]
                        M = st_in.get("M", None)

                    z_norm = F.normalize(z.float(), dim=-1).to(z.dtype)
                    # Prefix tokens [0:eval_from] only need slow_out + read with current dW (not scored, just for next layer ctx)
                    fo_parts = []
                    if eval_from > 0:
                        fo_parts.append(torch.bmm(z_norm[:, :eval_from, :].float(), dW.transpose(-2, -1)).to(h.dtype))

                    # New tokens [eval_from:] read & update in chunks of `chunk_size`
                    z_new = z_norm[:, eval_from:, :]
                    h2_new = h2[:, eval_from:, :]
                    v_new = blk.w_target(x0_new_t)
                    eta_new = torch.sigmoid(blk.eta_proj(h2_new))
                    gamma = torch.sigmoid(blk.gamma_logit)
                    rms_scale = 0.2 * math.sqrt(max(D_s, blk.inter_dim))
                    L_new = z_new.size(1)

                    for s0 in range(0, L_new, chunk_size):
                        s1 = min(L_new, s0 + chunk_size)
                        zc = z_new[:, s0:s1, :]
                        vc = v_new[:, s0:s1, :]
                        ec = eta_new[:, s0:s1, :]
                        fo_f32 = torch.bmm(zc.float(), dW.transpose(-2, -1))
                        fo_parts.append(fo_f32.to(h.dtype))

                        err = vc.float() - fo_f32
                        grad_w = torch.bmm((err * ec.float()).transpose(-2, -1), zc.float()) / float(s1 - s0)
                        if blk.mode == "lact_delta_muon":
                            M = 0.9 * M + grad_w
                            orth = newton_schulz_5(M, steps=5)
                            step_sz = ec.mean(dim=(1, 2)).view(B_s, 1, 1) * (0.05 * rms_scale)
                            dW = gamma * dW + step_sz * orth
                        else:
                            dW = gamma * dW + 2.0 * grad_w

                    fast_out = blk.fast_norm(torch.cat(fo_parts, dim=1))
                    slow_rms = slow_out.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(h.dtype)
                    h = h + slow_out + (blk.delta_scale * slow_rms) * fast_out
                    st_out = {"dW": dW, "M": M} if blk.mode == "lact_delta_muon" else {"dW": dW}
                    new_states.append(st_out)
                else:
                    h = blk(h, model.cos, model.sin, pos_ids, block_mask=None)
            fast_states = new_states
            logits = model.head(model.norm(h[:, eval_from:-1, :]))

        nll_all[pos : end - 1] = token_nll_from_logits(logits, seg[:, eval_from + 1 :]).cpu()
        pos = end - 1
        if end == L:
            break

    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return nll_all, dt, vram_gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--mode", choices=["inplace_delta", "lact_delta_muon"], required=True)
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--swa_window", type=int, default=512)
    ap.add_argument("--max_tokens", type=int, default=32_000_000)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=32)
    ap.add_argument("--peak_lr", type=float, default=3e-4)
    ap.add_argument("--ttt_lr_mult", type=float, default=5.0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load pure_long_4096 (0 EOT, 0 PAD)
    bin_p = "./data/pure_long_4096/pure_long_4096_shard_000.bin"
    arr = np.memmap(bin_p, dtype=np.uint16, mode="r").reshape(-1, 4096)
    n_blocks = arr.shape[0]

    gbs_tok = args.micro_bs * args.grad_accum * 4096
    total_steps = max(1, args.max_tokens // gbs_tok)

    ckpt_p = "./checkpoints/v5_204m_final_16p4B.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    base_m = base_mod.MiniMindDense125M(**ck["cfg"])
    base_m.load_state_dict(ck["model"])
    model = build_v5_ttt_v2(base_m, ttt_layers=6, mode=args.mode, chunk_size=args.chunk_size).to(device)

    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.x0_conv.parameters():
        p.requires_grad_(True)
    for i in range(model.ttt_start, model.n_layers):
        for p in model.blocks[i].parameters():
            p.requires_grad_(True)
    for p in model.norm.parameters():
        p.requires_grad_(True)

    ttt_new, base_adapt = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ["x0_conv", "w_target", "eta_proj", "gamma_logit", "delta_scale", "fast_norm"]):
            ttt_new.append(p)
        else:
            base_adapt.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": ttt_new, "lr": args.peak_lr * args.ttt_lr_mult, "weight_decay": 0.01},
            {"params": base_adapt, "lr": args.peak_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    # Static SWA block_mask (since pure_long_4096 has 0 EOTs, mask is identical for every batch!)
    w = args.swa_window
    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w)
    bmask = create_block_mask(mask_mod, B=args.micro_bs, H=None, Q_LEN=4096, KV_LEN=4096, device=device)
    pos_ids = torch.arange(4096, device=device).unsqueeze(0).expand(args.micro_bs, 4096)

    print(f"=== [{args.run_name}] mode={args.mode} chunk={args.chunk_size} swa={w} steps={total_steps} ({total_steps*gbs_tok/1e6:.1f}M tok) ===", flush=True)
    t0 = time.time()
    cursor = 0
    for step in range(1, total_steps + 1):
        st_t0 = time.time()
        lr_val = get_cosine_lr(step, total_steps, args.peak_lr, 1e-5, max(10, total_steps // 10))
        opt.param_groups[0]["lr"] = lr_val * args.ttt_lr_mult
        opt.param_groups[1]["lr"] = lr_val
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            idx = [(cursor + k) % n_blocks for k in range(args.micro_bs)]
            cursor = (cursor + args.micro_bs) % n_blocks
            x = torch.from_numpy(np.array(arr[idx], dtype=np.int64)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, pos_ids=pos_ids, block_mask=bmask, pad_id=17)
            (loss / args.grad_accum).backward()
            loss_acc += loss.item() / args.grad_accum
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item()
        opt.step()
        if step == 1 or step % 15 == 0 or step == total_steps:
            tps = gbs_tok / max(time.time() - st_t0, 1e-6)
            ds = round(model.blocks[-1].delta_scale.item(), 3)
            print(f"  [{args.run_name}] step {step:3d}/{total_steps} ({step*gbs_tok/1e6:4.1f}M) | loss={loss_acc:.4f} | gnorm={gnorm:.2f} | {tps:6.0f} tok/s | d_scale={ds}", flush=True)

    ckpt_out = out_dir / f"{args.run_name}.pt"
    torch.save({"model": model.state_dict(), "cfg": model.cfg, "args": vars(args)}, ckpt_out)
    print(f"CPT done in {(time.time()-t0)/60:.1f}m -> {ckpt_out}", flush=True)

    # Immediate Decoupled Eval: TTT_ON vs TTT_OFF (same checkpoint!)
    model.eval()
    docs = torch.load("./data/longctx_eval_32k.pt", map_location="cpu", weights_only=False)
    eval_res = {}
    for tag, is_off in [("TTT_ON_c512", False), ("TTT_OFF_causal_ctrl", True)]:
        gc.collect()
        torch.cuda.empty_cache()
        doc_res = []
        for d in docs:
            nll, dt, vram = eval_v2_decoupled_doc(model, d["input_ids"], device, swa_window=2048, swa_stride=1024, chunk_size=args.chunk_size, ttt_off=is_off)
            doc_res.append({"id": d["id"], "lang": d["lang"], "len": d["len"], "nll": nll, "dt": dt, "vram_gb": vram})
        st = aggregate_bucket_stats(doc_res)
        eval_res[tag] = st
        en_b = st["en"]["buckets"]
        zh_b = st["zh"]["buckets"]
        print(
            f"  [EVAL {args.run_name} | {tag}] ALL={st['all']['overall_nll']:.4f} | TPS={st['all']['tok_per_sec']:.0f} | VRAM={st['all']['peak_vram_gb']:.2f}GB | "
            f"EN_16-32K={en_b['16K-32K']['nll']:.4f} | ZH_8-16K={zh_b['8K-16K']['nll']:.4f}",
            flush=True,
        )
    (out_dir / f"{args.run_name}_mini_eval.json").write_text(json.dumps(eval_res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
