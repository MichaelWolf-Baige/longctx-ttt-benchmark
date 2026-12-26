#!/usr/bin/env python3
"""
V5-200M Production 2-Stage WSD Pretrainer (24L x 768d Dense, 203.97M params, Hybrid Muon + AdamW)
- Data: ./data/v5_16p4b_bins/
    Stage 1: stage1_base_2048  (14.3673B tokens, seq=2048, micro_bs=8, grad_accum=16, world=2 -> GBS=524,288)
             LR: linear warmup -> stable peak
    Stage 2: stage2_anneal_4096 (1.9910B tokens, seq=4096, micro_bs=2, grad_accum=32, world=2 -> GBS=524,288)
             LR: linear decay peak -> min_lr (WSD annealing)
- Features:
    * DDP + BF16 + FlexAttention Intra-Document Masking + Per-Doc RoPE Reset (theta=500k)
    * Crash-safe atomic latest_ckpt.pt (model + optimizer + stage + step + cursor + RNG) & auto-resume
    * Milestone weights + automated Meta-Eval V2 every --eval_every_m tokens (with CUDA cache cleanup)
    * Append-only metrics logs: train_metrics.jsonl & eval_history.jsonl
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

sys.path.insert(0, "./pretrain")
import train_v41_dense125m as base_mod

MiniMindDense125M = base_mod.MiniMindDense125M
MultiShardBlockStream = base_mod.MultiShardBlockStream
make_doc_ids_and_pos = base_mod.make_doc_ids_and_pos


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class HybridMuonAdamW(torch.optim.Optimizer):
    """Muon (2D hidden matrices with Moonlight RMS scaling) + AdamW (embeddings & 1D norms)."""

    def __init__(
        self,
        muon_params,
        adam_decay_params,
        adam_nodecay_params,
        muon_lr=0.02,
        adam_lr=8e-4,
        momentum=0.95,
        muon_wd=0.01,
        adam_wd=0.1,
        betas=(0.9, 0.95),
        eps=1e-8,
    ):
        defaults = dict(lr=adam_lr)
        super().__init__(
            [
                {
                    "params": muon_params,
                    "kind": "muon",
                    "lr": muon_lr,
                    "base_lr": muon_lr,
                    "wd": muon_wd,
                    "momentum": momentum,
                },
                {
                    "params": adam_decay_params,
                    "kind": "adam",
                    "lr": adam_lr,
                    "base_lr": adam_lr,
                    "wd": adam_wd,
                    "betas": betas,
                    "eps": eps,
                },
                {
                    "params": adam_nodecay_params,
                    "kind": "adam",
                    "lr": adam_lr,
                    "base_lr": adam_lr,
                    "wd": 0.0,
                    "betas": betas,
                    "eps": eps,
                },
            ],
            defaults,
        )

    def set_lr_scale(self, scale: float):
        for g in self.param_groups:
            g["lr"] = g["base_lr"] * scale

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            kind = g["kind"]
            lr = g["lr"]
            wd = g["wd"]
            if kind == "muon":
                mom = g["momentum"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(grad)
                    buf = st["buf"]
                    buf.mul_(mom).add_(grad)
                    u = grad.add(buf, alpha=mom)
                    orth = zeropower_via_newtonschulz5(u, steps=5)
                    rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)
            else:
                b1, b2 = g["betas"]
                eps = g["eps"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["step"] += 1
                    m, v = st["m"], st["v"]
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)


def atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def append_jsonl(path: Path, rec: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def compute_wsd_scale(stage: int, step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if stage == 1:
        if warmup_steps > 0 and step <= warmup_steps:
            return max(1e-4, step / float(warmup_steps))
        return 1.0
    # Stage 2: linear annealing from 1.0 -> min_lr_ratio
    prog = min(1.0, max(0.0, step / float(max(1, total_steps))))
    return 1.0 - prog * (1.0 - min_lr_ratio)


def run_eval_and_save(
    tag: str,
    stage: int,
    step: int,
    tokens_seen: int,
    train_loss: float,
    raw_model,
    eval_tok,
    meta_mod,
    eval_suite: str,
    device,
    out_dir: Path,
    args,
    run_probes: bool = False,
):
    gc.collect()
    torch.cuda.empty_cache()

    ms_dir = out_dir / "milestones"
    ms_dir.mkdir(parents=True, exist_ok=True)
    w_path = ms_dir / f"model_{tag}.pt"
    atomic_torch_save(
        {
            "model": raw_model.state_dict(),
            "cfg": raw_model.cfg,
            "stage": stage,
            "step": step,
            "tokens_seen": tokens_seen,
            "tag": tag,
        },
        w_path,
    )

    raw_model.eval()
    t_eval = time.time()
    mr = meta_mod.evaluate_meta_v2(raw_model, eval_tok, eval_suite, device, run_probes=run_probes)
    eval_sec = time.time() - t_eval
    raw_model.train()

    gc.collect()
    torch.cuda.empty_cache()

    ood_bpb = float(mr["bpb"]["mean_5_unbiased"])
    m2 = float(mr["summary"]["core_m2_cf_byte"])
    m3 = float(mr["summary"]["core_m3_cf_pmi"])
    m4 = float(mr["summary"]["mean_m4_correct_prob"])
    rec = {
        "time": time.strftime("%F %T"),
        "tag": tag,
        "stage": stage,
        "step": step,
        "tokens_B": round(tokens_seen / 1e9, 4),
        "train_loss": round(train_loss, 4),
        "eval_sec": round(eval_sec, 1),
        "ood_bpb": round(ood_bpb, 5),
        "ood_bpb_detail": mr["bpb"],
        "core_m2_pct": round(m2, 3),
        "core_m3_pct": round(m3, 3),
        "m4_prob_pct": round(m4, 3),
        "mcq_m2_detail": {b: mr["mcq"][b]["m2_cf_byte_acc"] for b in mr["mcq"]},
    }
    append_jsonl(out_dir / "eval_history.jsonl", rec)
    print(
        f"  >>> [EVAL {tag} | S{stage} step {step} | {tokens_seen/1e9:.3f}B tok] "
        f"OOD={ood_bpb:.4f} | M2={m2:.2f}% | M3={m3:.2f}% | M4={m4:.2f}% | "
        f"zh_prose={mr['bpb']['zh_prose_c3_indep']:.4f} | chid={mr['mcq']['chid_zh']['m2_cf_byte_acc']:.2f}% | "
        f"c3={mr['mcq']['c3_zh']['m2_cf_byte_acc']:.2f}% | eval={eval_sec:.1f}s",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="V5_200M_24L768_Muon_16p4B")
    ap.add_argument(
        "--dataset_root",
        default="./data/v5_16p4b_bins",
    )
    ap.add_argument("--out_dir", required=True)
    # Architecture (locked: 24L x 768d Dense, 203.97M)
    ap.add_argument("--d_model", type=int, default=768)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--nh", type=int, default=12)
    ap.add_argument("--nkv", type=int, default=4)
    ap.add_argument("--inter", type=int, default=2560)
    # Optimizer & WSD LR
    ap.add_argument("--peak_lr", type=float, default=8e-4)
    ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--min_lr_ratio", type=float, default=0.0125)  # 8e-4 -> 1e-5, 0.02 -> 2.5e-4
    ap.add_argument("--warmup_steps", type=int, default=1000)
    # Stage 1 (seq=2048) & Stage 2 (seq=4096) microbatching (both GBS=524,288 on world=2)
    ap.add_argument("--s1_micro_bs", type=int, default=8)
    ap.add_argument("--s1_grad_accum", type=int, default=16)
    ap.add_argument("--s2_micro_bs", type=int, default=2)
    ap.add_argument("--s2_grad_accum", type=int, default=32)
    # Optional step caps (for smoke tests; 0 = full exact 1-epoch of shard manifest)
    ap.add_argument("--s1_max_steps", type=int, default=0)
    ap.add_argument("--s2_max_steps", type=int, default=0)
    # Checkpointing & eval cadence
    ap.add_argument("--save_every_steps", type=int, default=1000)
    ap.add_argument("--eval_every_m", type=float, default=2000.0)  # every 2.0B tokens
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--doc_mask", type=int, default=1)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--auto_resume", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_eval", type=int, default=0)
    ap.add_argument(
        "--tokenizer_dir",
        default="./tokenizer",
    )
    ap.add_argument(
        "--eval_suite",
        default="./v3_ablation_lab/meta_eval/meta_eval_suite_v2.json",
    )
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
    torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify dataset .done gate
    ds_root = Path(args.dataset_root)
    if not (ds_root / ".done").exists():
        raise RuntimeError(f"Dataset gate .done missing in {ds_root}!")

    s1_dir = ds_root / "stage1_base_2048"
    s2_dir = ds_root / "stage2_anneal_4096"
    s1_stream = MultiShardBlockStream(s1_dir, rank, world)
    s2_stream = MultiShardBlockStream(s2_dir, rank, world)

    s1_gbs = args.s1_micro_bs * args.s1_grad_accum * world * s1_stream.seq_len
    s2_gbs = args.s2_micro_bs * args.s2_grad_accum * world * s2_stream.seq_len
    s1_full_steps = (s1_stream.total_blocks * s1_stream.seq_len) // s1_gbs
    s2_full_steps = (s2_stream.total_blocks * s2_stream.seq_len) // s2_gbs
    s1_steps = 0 if args.s1_max_steps < 0 else (args.s1_max_steps if args.s1_max_steps > 0 else s1_full_steps)
    s2_steps = 0 if args.s2_max_steps < 0 else (args.s2_max_steps if args.s2_max_steps > 0 else s2_full_steps)

    raw_model = MiniMindDense125M(
        vocab=32064,
        d=args.d_model,
        layers=args.layers,
        nh=args.nh,
        nkv=args.nkv,
        inter=args.inter,
        max_len=4096,
        rope_theta=500000.0,
    ).to(device)

    total_params = sum(p.numel() for p in raw_model.parameters())
    non_emb_params = total_params - raw_model.emb.weight.numel()

    muon_p, adam_dec, adam_nodec = [], [], []
    seen_ids = set()
    for name, p in raw_model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if p.ndim == 2 and "emb" not in name and "head" not in name:
            muon_p.append(p)
        elif p.ndim >= 2:
            adam_dec.append(p)
        else:
            adam_nodec.append(p)

    opt = HybridMuonAdamW(
        muon_p,
        adam_dec,
        adam_nodec,
        muon_lr=args.muon_lr,
        adam_lr=args.peak_lr,
    )

    # Auto-resume state
    start_stage = 1
    start_step = 0
    block_cursor = 0
    tokens_seen = 0
    next_eval_tokens = int(args.eval_every_m * 1_000_000)

    latest_ckpt = out_dir / "latest_ckpt.pt"
    if args.auto_resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_stage = int(ck["stage"])
        start_step = int(ck["step"])
        block_cursor = int(ck["block_cursor"])
        tokens_seen = int(ck["tokens_seen"])
        next_eval_tokens = int(ck.get("next_eval_tokens", ((tokens_seen // int(args.eval_every_m * 1_000_000)) + 1) * int(args.eval_every_m * 1_000_000)))
        if rank == 0:
            print(
                f"=== [AUTO-RESUME] Loaded {latest_ckpt} | stage={start_stage} step={start_step} "
                f"cursor={block_cursor} tokens_seen={tokens_seen/1e9:.4f}B ===",
                flush=True,
            )

    eval_tok = None
    meta_mod = None
    if rank == 0 and not args.skip_eval:
        eval_tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        meta_mod = SourceFileLoader(
            "meta_eval_v2",
            "./v3_ablation_lab/scripts/meta_03_train_and_eval_v2.py",
        ).load_module()

    if rank == 0:
        print(
            f"=== [{args.run_name}] params={total_params/1e6:.2f}M (non_emb={non_emb_params/1e6:.2f}M) | "
            f"L={args.layers} d={args.d_model} nh={args.nh} nkv={args.nkv} inter={args.inter} ===",
            flush=True,
        )
        print(
            f"    Stage 1 (2048): {s1_steps} steps ({s1_steps*s1_gbs/1e9:.4f}B tok, gbs={s1_gbs:,}, mbs={args.s1_micro_bs}x{args.s1_grad_accum})",
            flush=True,
        )
        print(
            f"    Stage 2 (4096): {s2_steps} steps ({s2_steps*s2_gbs/1e9:.4f}B tok, gbs={s2_gbs:,}, mbs={args.s2_micro_bs}x{args.s2_grad_accum})",
            flush=True,
        )

    stages_cfg = [
        (1, s1_stream, s1_steps, args.s1_micro_bs, args.s1_grad_accum, s1_gbs),
        (2, s2_stream, s2_steps, args.s2_micro_bs, args.s2_grad_accum, s2_gbs),
    ]

    for stage, stream, total_steps, micro_bs, grad_accum, gbs_tokens in stages_cfg:
        if total_steps <= 0 or stage < start_stage:
            continue
        if stage == start_stage and start_step >= total_steps:
            # Stage already finished before crash
            start_stage = stage + 1
            start_step = 0
            block_cursor = 0
            continue

        # Clean CUDA cache and build compiled DDP wrapper per stage (seq_len changes 2048 -> 4096)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        if args.compile:
            torch._dynamo.reset()
            model = torch.compile(raw_model)
        else:
            model = raw_model
        ddp_model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)
        ddp_model.train()

        seq_len = stream.seq_len
        cur_step0 = start_step if stage == start_stage else 0
        if stage > start_stage:
            block_cursor = 0

        if rank == 0:
            print(
                f"\n=== [STAGE {stage} START] seq={seq_len} | steps {cur_step0+1}..{total_steps} | "
                f"cursor={block_cursor} | tokens_seen={tokens_seen/1e9:.4f}B ===",
                flush=True,
            )

        tok_speeds = []
        last_loss = 0.0

        for step in range(cur_step0 + 1, total_steps + 1):
            st_t0 = time.time()
            lr_scale = compute_wsd_scale(stage, step, total_steps, args.warmup_steps, args.min_lr_ratio)
            opt.set_lr_scale(lr_scale)

            opt.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for ga in range(grad_accum):
                x, block_cursor = stream.get_batch(block_cursor, micro_bs, device)
                sync_ctx = ddp_model.no_sync() if ga < grad_accum - 1 else torch.enable_grad()
                with sync_ctx:
                    if args.doc_mask:
                        doc_ids, pos_ids = make_doc_ids_and_pos(x, eot_id=0)

                        def mask_mod(b, h, q_idx, kv_idx):
                            return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

                        bmask = create_block_mask(
                            mask_mod, B=x.size(0), H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device
                        )
                    else:
                        pos_ids, bmask = None, None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = ddp_model(x, pos_ids=pos_ids, block_mask=bmask, pad_id=17)
                    (loss / grad_accum).backward()
                    loss_accum += loss.item() / grad_accum

            gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item()
            opt.step()

            tokens_seen += gbs_tokens
            last_loss = loss_accum
            dt = time.time() - st_t0
            tps = gbs_tokens / max(dt, 1e-6)
            if step > cur_step0 + 3:
                tok_speeds.append(tps)

            if rank == 0 and (step == cur_step0 + 1 or step % args.log_interval == 0 or step == total_steps):
                vram = torch.cuda.max_memory_allocated(device) / (1024**3)
                avg_tps = sum(tok_speeds[-30:]) / max(1, len(tok_speeds[-30:])) if tok_speeds else tps
                rem_steps = total_steps - step
                eta_h = (rem_steps * gbs_tokens) / max(1.0, avg_tps) / 3600.0
                print(
                    f"  [S{stage}] step {step:5d}/{total_steps} ({tokens_seen/1e9:6.3f}B tok) | "
                    f"scale={lr_scale:.4f} | loss={loss_accum:.4f} | gnorm={gnorm:.2f} | "
                    f"{tps:7.0f} tok/s | VRAM={vram:.2f}GB | stage_ETA={eta_h:.2f}h",
                    flush=True,
                )
                append_jsonl(
                    out_dir / "train_metrics.jsonl",
                    {
                        "time": time.strftime("%F %T"),
                        "stage": stage,
                        "step": step,
                        "tokens_B": round(tokens_seen / 1e9, 5),
                        "lr_scale": round(lr_scale, 5),
                        "loss": round(loss_accum, 4),
                        "gnorm": round(gnorm, 4),
                        "tok_per_sec": round(tps, 1),
                        "vram_gb": round(vram, 2),
                    },
                )

            # Periodic crash-safe rolling checkpoint
            if args.save_every_steps > 0 and (step % args.save_every_steps == 0 or step == total_steps):
                dist.barrier()
                if rank == 0:
                    atomic_torch_save(
                        {
                            "model": raw_model.state_dict(),
                            "optimizer": opt.state_dict(),
                            "cfg": raw_model.cfg,
                            "stage": stage,
                            "step": step,
                            "block_cursor": block_cursor,
                            "tokens_seen": tokens_seen,
                            "next_eval_tokens": next_eval_tokens,
                        },
                        latest_ckpt,
                    )
                dist.barrier()

            # Periodic milestone eval (every eval_every_m tokens)
            if not args.skip_eval and args.eval_every_m > 0 and tokens_seen >= next_eval_tokens and step < total_steps:
                dist.barrier()
                if rank == 0:
                    tag = f"S{stage}_{tokens_seen/1e9:.1f}B"
                    run_eval_and_save(
                        tag, stage, step, tokens_seen, last_loss, raw_model, eval_tok, meta_mod, args.eval_suite, device, out_dir, args
                    )
                next_eval_tokens += int(args.eval_every_m * 1_000_000)
                dist.barrier()

        # End-of-stage milestone eval
        dist.barrier()
        if rank == 0:
            tag = "stage1_end" if stage == 1 else "final_16p4B"
            if not args.skip_eval:
                run_eval_and_save(
                    tag,
                    stage,
                    total_steps,
                    tokens_seen,
                    last_loss,
                    raw_model,
                    eval_tok,
                    meta_mod,
                    args.eval_suite,
                    device,
                    out_dir,
                    args,
                    run_probes=(stage == 2),
                )
            else:
                atomic_torch_save(
                    {"model": raw_model.state_dict(), "cfg": raw_model.cfg, "stage": stage, "step": total_steps, "tokens_seen": tokens_seen},
                    out_dir / "milestones" / f"model_{tag}.pt",
                )
            # Update latest_ckpt cleanly marked at end of stage
            atomic_torch_save(
                {
                    "model": raw_model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "cfg": raw_model.cfg,
                    "stage": stage,
                    "step": total_steps,
                    "block_cursor": block_cursor,
                    "tokens_seen": tokens_seen,
                    "next_eval_tokens": next_eval_tokens,
                },
                latest_ckpt,
            )
        dist.barrier()

        # Release stage DDP/compiled wrapper before Stage 2
        del ddp_model
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        (out_dir / ".done").write_text(f"completed {time.strftime('%F %T')} tokens={tokens_seen}\n", encoding="utf-8")
        print(f"=== [{args.run_name} ALL DONE] total_tokens={tokens_seen/1e9:.4f}B ===", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
