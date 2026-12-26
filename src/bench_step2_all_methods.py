#!/usr/bin/env python3
"""
TTT Thesis - Track 1, Step 2 Unified Benchmark:
Evaluates trained In-Place TTT [3] & LaCT-Muon [4] (including small-chunk=64 vs large-chunk=512/1024/2048)
on the exact same 24 zero-overlap 16K-32K documents (`longctx_eval_32k.pt`) and merges with Step 1 results
(`Full_Attn`, `SWA_2048`, `TTT_NTP`) into `step2_204m_all_ttt_methods.json`.
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

sys.path.insert(0, "./pretrain")
sys.path.insert(0, "./src")
import train_v41_dense125m as base_mod
from bench_step1_online_ttft import BUCKETS, aggregate_bucket_stats, token_nll_from_logits
from ttt_modules_v1 import V5TTTModel


@torch.no_grad()
def eval_v5_ttt_doc(model: V5TTTModel, ids: list, device, swa_window: int = 2048, chunk_size: int = 512) -> tuple:
    """
    Exact single-pass SWA (window=2048) + causal chunked TTT forward evaluation (0 -> 32K).
    Uses local periodic/clamped RoPE? No, exact RoPE up to 32K inside SWA window works cleanly,
    OR even cleaner: streaming chunk-by-chunk with local RoPE (matching SWA_2048) + persistent fast_states!
    Wait: let's match SWA_2048 EXACTLY (sliding window=2048, stride=chunk_size, local RoPE 0..2047)
    while carrying `fast_states` strictly causally across all chunks 0 -> 32K!
    """
    x = torch.tensor([ids], dtype=torch.long, device=device)
    L = x.size(1)
    nll_all = torch.zeros(L - 1, dtype=torch.float32)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    # Exact FlexAttention SWA over full sequence with local sliding window=2048
    # To avoid RoPE extrapolation drift at 16K-32K (same as SWA_2048), we stream in non-overlapping
    # chunks of size `chunk_size` with a causal KV lookback of `swa_window` using local positions 0..seg_len-1,
    # while carrying `fast_states` strictly causally from chunk to chunk!
    # Wait: if we pass seg = x[:, start:end], ONLY the new tokens [eval_from:] should update fast_states!
    # Even cleaner & faster: evaluate full [0..L] in ONE pass with FlexAttention SWA + chunk_size,
    # Wait: in V5-204M, RoPE theta=500k had ZERO drift up to 4K; at 32K does SWA with absolute pos_ids drift?
    # Let's avoid ANY RoPE drift by running strictly causal chunked forward where:
    #   - Each chunk C_k has size `chunk_size` (e.g. 64, 512, 1024, 2048)
    #   - Local attention window is `min(swa_window, ...)` with local RoPE 0..seg_len-1
    #   - `fast_states` is updated ONLY on the new chunk C_k (zero double-counting!)
    fast_states = None
    pos = 0
    while pos < L - 1:
        end = min(pos + chunk_size, L)
        start = max(0, end - swa_window)
        seg = x[:, start:end]
        eval_from = pos - start
        S = seg.size(1)
        pos_ids = torch.arange(S, device=device).unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x0 = model.emb(seg)
            x0_c = model.compute_x0_conv(x0)
            h = x0
            new_states = []
            for i, blk in enumerate(model.blocks):
                if i >= model.ttt_start:
                    # 1. Attention on full local window `seg`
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

                    # 2. SwiGLU slow path on full window
                    h2 = blk.base.n2(h)
                    z = F.silu(blk.base.g(h2)) * blk.base.u(h2)
                    slow_out = blk.base.dn(z)

                    # 3. Fast-weight read (strictly using prior state) + update ONLY on new chunk [eval_from:]
                    st_in = fast_states[i - model.ttt_start] if fast_states is not None else None
                    if st_in is None:
                        dW = h.new_zeros((B_s, D_s, blk.inter_dim), dtype=torch.float32)
                        M = h.new_zeros((B_s, D_s, blk.inter_dim), dtype=torch.float32) if blk.mode == "lact_muon" else None
                    else:
                        dW = st_in["dW"]
                        M = st_in.get("M", None)

                    z_norm = F.normalize(z.float(), dim=-1).to(z.dtype)
                    fo = torch.bmm(z_norm.float(), dW.transpose(-2, -1)).to(h.dtype)
                    h = h + slow_out + blk.delta_scale * blk.fast_norm(fo)

                    # Update fast weights strictly using ONLY newly uncovered tokens [eval_from:]
                    zc = z_norm[:, eval_from:, :]
                    vc = blk.w_target(x0_c[:, eval_from:, :])
                    ec = torch.sigmoid(blk.eta_proj(h2[:, eval_from:, :]))
                    gamma = torch.sigmoid(blk.gamma_logit)
                    c_len = float(max(1, zc.size(1)))
                    grad_w = torch.bmm((vc * ec).float().transpose(-2, -1), zc.float()) / c_len
                    if blk.mode == "lact_muon":
                        from ttt_modules_v1 import newton_schulz_5
                        rms_scale = 0.2 * math.sqrt(max(D_s, blk.inter_dim))
                        M = 0.9 * M + grad_w
                        orth = newton_schulz_5(M, steps=5)
                        dW = gamma * dW + (ec.mean(dim=(1, 2)).view(B_s, 1, 1) * rms_scale) * orth
                        new_states.append({"dW": dW, "M": M})
                    else:
                        dW = gamma * dW + grad_w
                        new_states.append({"dW": dW})
                else:
                    h = blk(h, model.cos, model.sin, pos_ids, block_mask=None)
            fast_states = new_states
            h_eval = model.norm(h[:, eval_from:-1, :])
            logits = model.head(h_eval)

        seg_nll = token_nll_from_logits(logits, seg[:, eval_from + 1 :]).cpu()
        nll_all[pos : end - 1] = seg_nll
        pos = end - 1
        if end == L:
            break

    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return nll_all, dt, vram_gb


def main():
    device = torch.device("cuda:0")
    data_p = Path("./data/longctx_eval_32k.pt")
    step1_p = Path("./raw_data/step1_204m_ttt_ntp.json")
    out_p = Path("./raw_data/step2_204m_all_ttt_methods.json")

    docs = torch.load(data_p, map_location="cpu", weights_only=False)
    summary = json.loads(step1_p.read_text(encoding="utf-8")) if step1_p.exists() else {"methods": {}}

    ckpts = [
        (
            "InPlace_TTT_c512",
            "./runs/inplace_ttt_204m/InPlace_TTT_204M.pt",
            512,
        ),
        (
            "InPlace_TTT_c1024",
            "./runs/inplace_ttt_204m/InPlace_TTT_204M.pt",
            1024,
        ),
        (
            "LaCT_Muon_c1024",
            "./runs/lact_muon_204m/LaCT_Muon_204M.pt",
            1024,
        ),
        (
            "LaCT_Muon_c64_smallchunk",
            "./runs/lact_muon_204m/LaCT_Muon_204M.pt",
            64,
        ),
    ]

    loaded_cache = {}
    for mname, ckpt_path, eval_chunk in ckpts:
        if not Path(ckpt_path).exists():
            print(f"[SKIP] missing {ckpt_path}", flush=True)
            continue
        if ckpt_path not in loaded_cache:
            gc.collect()
            torch.cuda.empty_cache()
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"])
            base_cfg = {k: cfg[k] for k in ["vocab", "d", "layers", "nh", "nkv", "inter", "max_len", "rope_theta"]}
            base_m = base_mod.MiniMindDense125M(**base_cfg)
            m = V5TTTModel(base_m, ttt_layers=cfg["ttt_layers"], mode=cfg["ttt_mode"], chunk_size=cfg["chunk_size"]).to(device)
            m.load_state_dict(ck["model"])
            m.eval()
            loaded_cache.clear()
            loaded_cache[ckpt_path] = m
        model = loaded_cache[ckpt_path]

        gc.collect()
        torch.cuda.empty_cache()
        t_m = time.time()
        doc_res = []
        for d in docs:
            nll, dt, vram = eval_v5_ttt_doc(model, d["input_ids"], device, swa_window=2048, chunk_size=eval_chunk)
            doc_res.append({"id": d["id"], "lang": d["lang"], "len": d["len"], "nll": nll, "dt": dt, "vram_gb": vram})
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
    print(f"\nSaved unified Step 2 comparison to {out_p}", flush=True)


if __name__ == "__main__":
    main()
