#!/usr/bin/env python3
"""
Lightweight 4096-Context CPT for In-Place TTT [3] & LaCT-Muon [4] on V5-204M (2xRTX 3090, DDP + BF16).
- Initializes directly from model_final_16p4B.pt (zero scratch pretraining!)
- Freezes layers 0..17 + embeddings; trains x0_conv + last 6 TTT-wrapped layers (fast & preserves base knowledge)
- Uses Sliding Window Attention (window=1024) during 4096-token CPT so tokens in 1024..4096
  MUST learn to utilize the TTT fast-weight memory to recall earlier chunks!
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, "./pretrain")
sys.path.insert(0, "./src")
import train_v41_dense125m as base_mod
from ttt_modules_v1 import V5TTTModel, flex_attention as compiled_flex_attention

base_mod.flex_attention = compiled_flex_attention


def get_cosine_lr(step, total_steps, peak_lr, min_lr, warmup_steps):
    if step <= warmup_steps:
        return peak_lr * step / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--mode", choices=["inplace_sgd", "lact_muon"], required=True)
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--ttt_layers", type=int, default=6)
    ap.add_argument("--swa_window", type=int, default=1024)
    ap.add_argument(
        "--base_ckpt",
        default="./checkpoints/v5_204m_final_16p4B.pt",
    )
    ap.add_argument(
        "--stage_dir",
        default="./data/v5_16p4b_bins/stage2_anneal_4096",
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_tokens", type=int, default=250_000_000)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=32)
    ap.add_argument("--peak_lr", type=float, default=3e-4)
    ap.add_argument("--ttt_lr_mult", type=float, default=3.0)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--log_interval", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    stream = base_mod.MultiShardBlockStream(args.stage_dir, rank, world)
    seq_len = stream.seq_len
    gbs_tokens = args.micro_bs * args.grad_accum * world * seq_len
    total_steps = max(1, args.max_tokens // gbs_tokens)

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_model = base_mod.MiniMindDense125M(**ck["cfg"])
    base_model.load_state_dict(ck["model"])

    raw_model = V5TTTModel(base_model, ttt_layers=args.ttt_layers, mode=args.mode, chunk_size=args.chunk_size).to(device)

    # Freeze embeddings & early layers (0 .. n_layers - ttt_layers - 1); train x0_conv + TTT layers + final norm
    for p in raw_model.parameters():
        p.requires_grad_(False)
    for p in raw_model.x0_conv.parameters():
        p.requires_grad_(True)
    for i in range(raw_model.ttt_start, raw_model.n_layers):
        for p in raw_model.blocks[i].parameters():
            p.requires_grad_(True)
    for p in raw_model.norm.parameters():
        p.requires_grad_(True)

    ttt_new_params, base_adapt_params = [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ["x0_conv", "w_target", "eta_proj", "gamma_logit", "delta_scale", "fast_norm"]):
            ttt_new_params.append(p)
        else:
            base_adapt_params.append(p)

    n_train = sum(p.numel() for p in ttt_new_params) + sum(p.numel() for p in base_adapt_params)
    n_new = sum(p.numel() for p in ttt_new_params)
    if rank == 0:
        print(
            f"=== [{args.run_name} CPT START] mode={args.mode} chunk={args.chunk_size} swa={args.swa_window} | "
            f"trainable={n_train/1e6:.2f}M (new_ttt={n_new/1e6:.2f}M) | steps={total_steps} ({total_steps*gbs_tokens/1e6:.1f}M tok) ===",
            flush=True,
        )

    ddp_model = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False)
    opt = torch.optim.AdamW(
        [
            {"params": ttt_new_params, "lr": args.peak_lr * args.ttt_lr_mult, "weight_decay": 0.01},
            {"params": base_adapt_params, "lr": args.peak_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    cursor = 0
    t0 = time.time()
    speeds = []
    final_loss = 0.0

    for step in range(1, total_steps + 1):
        st_t0 = time.time()
        lr_val = get_cosine_lr(step, total_steps, args.peak_lr, args.min_lr, args.warmup_steps)
        opt.param_groups[0]["lr"] = lr_val * args.ttt_lr_mult
        opt.param_groups[1]["lr"] = lr_val

        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for ga in range(args.grad_accum):
            x, cursor = stream.get_batch(cursor, args.micro_bs, device)
            sync_ctx = ddp_model.no_sync() if ga < args.grad_accum - 1 else torch.enable_grad()
            with sync_ctx:
                doc_ids, pos_ids = base_mod.make_doc_ids_and_pos(x, eot_id=0)
                w = args.swa_window

                def mask_mod(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

                bmask = create_block_mask(mask_mod, B=x.size(0), H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = ddp_model(x, pos_ids=pos_ids, block_mask=bmask, pad_id=17)
                (loss / args.grad_accum).backward()
                loss_accum += loss.item() / args.grad_accum

        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for p in raw_model.parameters() if p.requires_grad], 1.0
        ).item()
        opt.step()

        dt = time.time() - st_t0
        tps = gbs_tokens / max(dt, 1e-6)
        if step > 2:
            speeds.append(tps)
        final_loss = loss_accum

        if rank == 0 and (step == 1 or step % args.log_interval == 0 or step == total_steps):
            vram = torch.cuda.max_memory_allocated(device) / (1024**3)
            avg_tps = sum(speeds[-15:]) / max(1, len(speeds[-15:])) if speeds else tps
            eta_m = ((total_steps - step) * gbs_tokens) / max(1.0, avg_tps) / 60.0
            d_scales = [round(raw_model.blocks[i].delta_scale.item(), 3) for i in range(raw_model.ttt_start, raw_model.n_layers)]
            print(
                f"  [{args.run_name}] step {step:4d}/{total_steps} ({step*gbs_tokens/1e6:5.1f}M tok) | "
                f"lr={lr_val:.2e} | loss={loss_accum:.4f} | gnorm={gnorm:.2f} | {tps:7.0f} tok/s | "
                f"VRAM={vram:.2f}GB | d_scale={d_scales[-1]} | ETA={eta_m:.1f}m",
                flush=True,
            )

    dist.barrier()
    if rank == 0:
        ckpt_p = out_dir / f"{args.run_name}.pt"
        torch.save({"model": raw_model.state_dict(), "cfg": raw_model.cfg, "args": vars(args)}, ckpt_p)
        print(
            f"=== [{args.run_name} CPT DONE] final_loss={final_loss:.4f} | elapsed={(time.time()-t0)/60:.1f}m | saved={ckpt_p} ===",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
