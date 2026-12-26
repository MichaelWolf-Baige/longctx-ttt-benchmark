#!/usr/bin/env python3
"""
30-Second Minimal Test of TRUE TTT-NTP (Ouyang et al., EMNLP 2026, arXiv:2606.21803):
  - ZERO CPT, ZERO inference backprop!
  - Uses each adapted MLP layer's own next-position contextual state (slow_out_{t+1} or residual delta)
    as the supervision target V_t, and solves a strictly causal chunk-wise Closed-Form Ridge Regression:
        W_fast = (V^T Z) (Z^T Z + lambda I)^{-1}
    Wait: since Z is [C, I=2560] and C=1024 < I, by Woodbury / dual form:
        W_fast = V^T (Z Z^T + lambda I)^{-1} Z   (tiny C x C solve, blazing fast!)
    Or maintain running S_zz = gamma*S_zz + Z^T Z, S_vz = gamma*S_vz + V^T Z (exact ridge across all past chunks!)
"""
import gc, json, math, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, "./pretrain")
sys.path.insert(0, "./src")
import train_v41_dense125m as base_mod
from bench_step1_online_ttft import aggregate_bucket_stats, token_nll_from_logits


@torch.no_grad()
def eval_true_ttt_ntp_doc(model, ids, device, adapt_layers=6, swa_window=2048, stride=1024, lam=50.0, alpha=0.05, gamma=0.95):
    x = torch.tensor([ids], dtype=torch.long, device=device)
    L = x.size(1)
    nll_all = torch.zeros(L - 1, dtype=torch.float32)
    n_layers = len(model.blocks)
    start_l = n_layers - adapt_layers
    I_dim = model.cfg["inter"]
    D_dim = model.cfg["d"]

    # Running sufficient statistics for exact online ridge regression per adapted layer
    S_zz = [torch.zeros((I_dim, I_dim), device=device, dtype=torch.float32) for _ in range(adapt_layers)]
    S_vz = [torch.zeros((D_dim, I_dim), device=device, dtype=torch.float32) for _ in range(adapt_layers)]
    eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)
    W_fast = [None] * adapt_layers

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    pos = 0
    while pos < L - 1:
        end = min(pos + stride, L) if pos > 0 else min(swa_window, L)
        start = max(0, end - swa_window)
        seg = x[:, start:end]
        eval_from = pos - start
        S = seg.size(1)
        pos_ids = torch.arange(S, device=device).unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.emb(seg)
            for li, blk in enumerate(model.blocks):
                if li < start_l:
                    h = blk(h, model.cos, model.sin, pos_ids, block_mask=None)
                else:
                    ai = li - start_l
                    # 1. Attention
                    B_s, L_s, D_s = h.shape
                    h1 = blk.n1(h)
                    q = blk.qn(blk.q(h1).view(B_s, L_s, blk.nh, blk.hd)).transpose(1, 2)
                    k = blk.kn(blk.k(h1).view(B_s, L_s, blk.nkv, blk.hd)).transpose(1, 2)
                    v = blk.v(h1).view(B_s, L_s, blk.nkv, blk.hd).transpose(1, 2)
                    q, k = base_mod.apply_rope(q, k, model.cos, model.sin, pos_ids)
                    q, k = q.to(v.dtype), k.to(v.dtype)
                    if blk.nh != blk.nkv:
                        rep = blk.nh // blk.nkv
                        k = k.repeat_interleave(rep, dim=1)
                        v = v.repeat_interleave(rep, dim=1)
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    y = y.transpose(1, 2).contiguous().view(B_s, L_s, D_s)
                    h = h + blk.o(y)

                    # 2. Slow MLP
                    h2 = blk.n2(h)
                    z = F.silu(blk.g(h2)) * blk.u(h2)  # [1, S, I]
                    slow_out = blk.dn(z)               # [1, S, D]

                    # 3. Strictly causal fast-weight READ using W_fast from PREVIOUS chunks only!
                    if W_fast[ai] is not None:
                        z_n = F.normalize(z.float(), dim=-1)
                        fo = torch.matmul(z_n, W_fast[ai].t()).to(h.dtype)
                        h_out = h + slow_out + alpha * fo
                    else:
                        h_out = h + slow_out

                    # 4. Update sufficient stats using ONLY newly uncovered tokens [eval_from:-1] -> target slow_out[eval_from+1:]
                    if end < L and (S - eval_from) > 2:
                        z_u = F.normalize(z[0, eval_from:-1, :].float(), dim=-1)     # [C-1, I]
                        # Target: residual error to predict next-position slow_out (next contextual MLP output)
                        v_u = slow_out[0, eval_from + 1 :, :].float()                # [C-1, D]
                        S_zz[ai].mul_(gamma).addmm_(z_u.t(), z_u)
                        S_vz[ai].mul_(gamma).addmm_(v_u.t(), z_u)
                        # Exact closed-form ridge: W_fast = S_vz @ (S_zz + lam * I)^{-1}
                        W_fast[ai] = torch.linalg.solve(S_zz[ai] + lam * eye_I, S_vz[ai].t()).t()

                    h = h_out
            logits = model.head(model.norm(h[:, eval_from:-1, :]))

        nll_all[pos : end - 1] = token_nll_from_logits(logits, seg[:, eval_from + 1 :]).cpu()
        pos = end - 1
        if end == L:
            break

    return nll_all, time.time() - t0, torch.cuda.max_memory_allocated(device) / (1024**3)


def main():
    device = torch.device("cuda:0")
    docs = torch.load("./data/longctx_eval_32k.pt", map_location="cpu", weights_only=False)[:6] # 6 docs quick test!
    ck = torch.load("./checkpoints/v5_204m_final_16p4B.pt", map_location="cpu", weights_only=False)
    model = base_mod.MiniMindDense125M(**ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    for alpha in [0.0, 0.02, 0.05, 0.15]:
        res = []
        for d in docs:
            nll, dt, vr = eval_true_ttt_ntp_doc(model, d["input_ids"], device, alpha=alpha, lam=50.0)
            res.append({"id": d["id"], "lang": d["lang"], "len": d["len"], "nll": nll, "dt": dt, "vram_gb": vr})
        st = aggregate_bucket_stats(res)
        print(f"[True_TTT_NTP_Ridge alpha={alpha:.2f}] ALL={st['all']['overall_nll']:.4f} | EN_16-32K={st['en']['buckets']['16K-32K']['nll']:.4f} | TPS={st['all']['tok_per_sec']:.0f} | VRAM={st['all']['peak_vram_gb']:.2f}GB", flush=True)

if __name__ == "__main__":
    main()
