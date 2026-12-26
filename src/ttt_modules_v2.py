#!/usr/bin/env python3
"""
V2 Aligned Implementations of In-Place TTT (Feng et al., ICLR 2026 Oral, arXiv:2604.06169)
and In-Place LaCT-Muon (Zhang et al., ICLR 2026, arXiv:2505.23884 adapted to in-place W_down):
  Fixes all 3 root causes from V1:
    1. LM-Aligned Next-Token Target: strictly within-chunk right-shifted Conv1D(X_0) -> W_target
       (never crosses chunk boundary s1; chunk j updates fast weights ONLY for chunks > j => 100% zero leakage!)
    2. Delta-Rule Error-Correction Update: grad_w = ((v_tilde - dW @ z_norm) * eta)^T @ z_norm / C
       (prevents fast-weight saturation & enables precise memory overwriting over 32K+ tokens)
    3. Healthy gradient initialization (eta_bias=-1.0, delta_scale=0.25) + support for `ttt_off=True`
       (sets fast branch to 0 at eval time to strictly separate fast-weight memory gain from CPT gain!)
"""
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention as _raw_flex_attention

flex_attention = torch.compile(_raw_flex_attention)

sys.path.insert(0, "./pretrain")
import train_v41_dense125m as base_mod

apply_rope = base_mod.apply_rope


def newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.flatten(1).norm(dim=-1).view(-1, 1, 1) + 1e-7
    X = X / norm
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-2, -1))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


class InPlaceTTTV2Block(nn.Module):
    def __init__(self, base_block: nn.Module, d_model: int, inter_dim: int, mode: str = "inplace_delta"):
        super().__init__()
        self.base = base_block
        self.d_model = d_model
        self.inter_dim = inter_dim
        self.mode = mode  # "inplace_delta" | "lact_delta_muon"

        self.w_target = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.w_target.weight, mean=0.0, std=0.02)

        # Healthy initial step-size gate so gradients flow immediately during CPT
        self.eta_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.eta_proj.weight)
        nn.init.constant_(self.eta_proj.bias, -1.0)  # sigmoid(-1.0) ~ 0.269

        self.gamma_logit = nn.Parameter(torch.tensor(3.0))  # sigmoid(3.0) ~ 0.953
        self.delta_scale = nn.Parameter(torch.tensor(0.05))
        self.fast_norm = base_mod.RMSNorm(d_model)

    def forward_with_ttt(
        self,
        x: torch.Tensor,
        x0_ntp_target: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
        block_mask=None,
        chunk_size: int = 512,
        fast_state: dict = None,
        ttt_off: bool = False,
    ):
        B, L, D = x.shape
        # 1. Attention sublayer
        h = self.base.n1(x)
        q = self.base.qn(self.base.q(h).view(B, L, self.base.nh, self.base.hd)).transpose(1, 2)
        k = self.base.kn(self.base.k(h).view(B, L, self.base.nkv, self.base.hd)).transpose(1, 2)
        v = self.base.v(h).view(B, L, self.base.nkv, self.base.hd).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin, pos_ids)
        q, k = q.to(v.dtype), k.to(v.dtype)
        if block_mask is not None:
            y = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)
        else:
            if self.base.nh != self.base.nkv:
                rep = self.base.nh // self.base.nkv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.base.o(y)

        # 2. Pretrained SwiGLU slow path
        h2 = self.base.n2(x)
        z = F.silu(self.base.g(h2)) * self.base.u(h2)
        slow_out = self.base.dn(z)

        if ttt_off:
            return x + slow_out, fast_state

        # 3. Delta-Rule Chunk-wise Fast-Weight Read & Update
        v_tilde = self.w_target(x0_ntp_target)  # [B, L, D]
        eta = torch.sigmoid(self.eta_proj(h2))  # [B, L, 1]
        gamma = torch.sigmoid(self.gamma_logit)
        z_norm = F.normalize(z.float(), dim=-1).to(z.dtype)

        if fast_state is None:
            dW = x.new_zeros((B, D, self.inter_dim), dtype=torch.float32)
            M = x.new_zeros((B, D, self.inter_dim), dtype=torch.float32) if self.mode == "lact_delta_muon" else None
        else:
            dW = fast_state["dW"]
            M = fast_state.get("M", None)

        fast_outs = []
        n_chunks = (L + chunk_size - 1) // chunk_size
        rms_scale = 0.2 * math.sqrt(max(D, self.inter_dim))

        for ci in range(n_chunks):
            s0 = ci * chunk_size
            s1 = min(L, s0 + chunk_size)
            zc = z_norm[:, s0:s1, :]   # [B, C, I]
            vc = v_tilde[:, s0:s1, :]  # [B, C, D]
            ec = eta[:, s0:s1, :]      # [B, C, 1]

            # STRICTLY CAUSAL READ from prior fast weights dW (accumulated ONLY from chunks 0..ci-1)
            fo_f32 = torch.bmm(zc.float(), dW.transpose(-2, -1))  # [B, C, D]
            fast_outs.append(fo_f32.to(x.dtype))

            # DELTA-RULE ERROR-CORRECTION UPDATE: err = v_tilde - dW @ z_norm
            err = vc.float() - fo_f32  # [B, C, D]
            c_len = float(s1 - s0)
            grad_w = torch.bmm((err * ec.float()).transpose(-2, -1), zc.float()) / c_len  # [B, D, I]

            if self.mode == "lact_delta_muon":
                M = 0.9 * M + grad_w
                orth = newton_schulz_5(M, steps=5)
                step_sz = ec.mean(dim=(1, 2)).view(B, 1, 1) * (0.05 * rms_scale)
                dW = gamma * dW + step_sz * orth
            else:
                # Scaled Delta-Rule SGD update (d_model-normalized step)
                dW = gamma * dW + 2.0 * grad_w

        fast_out = self.fast_norm(torch.cat(fast_outs, dim=1))
        slow_rms = slow_out.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(x.dtype)
        x = x + slow_out + (self.delta_scale * slow_rms) * fast_out

        new_state = {"dW": dW}
        if self.mode == "lact_delta_muon":
            new_state["M"] = M
        return x, new_state


class V5TTTV2Model(nn.Module):
    def __init__(self, base_model: nn.Module, ttt_layers: int = 6, mode: str = "inplace_delta", chunk_size: int = 512):
        super().__init__()
        self.cfg = dict(base_model.cfg)
        self.cfg.update({"ttt_layers": ttt_layers, "ttt_mode": mode, "chunk_size": chunk_size, "ttt_version": "v2_delta"})
        self.mode = mode
        self.chunk_size = chunk_size
        self.d_model = base_model.cfg["d"]
        self.inter_dim = base_model.cfg["inter"]
        self.n_layers = len(base_model.blocks)
        self.ttt_start = self.n_layers - ttt_layers

        self.emb = base_model.emb
        self.norm = base_model.norm
        self.head = base_model.head
        self.register_buffer("cos", base_model.cos, persistent=False)
        self.register_buffer("sin", base_model.sin, persistent=False)

        # Within-chunk future-looking Conv1D over right-shifted token embeddings (strictly bounded per chunk!)
        self.conv_k = 4
        self.x0_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=self.conv_k, groups=self.d_model, bias=True
        )
        nn.init.normal_(self.x0_conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.x0_conv.bias)

    def _init_blocks(self, base_model, mode):
        blocks = []
        for i, blk in enumerate(base_model.blocks):
            if i >= self.ttt_start:
                blocks.append(InPlaceTTTV2Block(blk, self.d_model, self.inter_dim, mode=mode))
            else:
                blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

    def compute_chunked_ntp_target(self, x0: torch.Tensor, chunk_size: int) -> torch.Tensor:
        """
        Compute LM-aligned next-token target strictly INSIDE each chunk [s0:s1]:
          For position t in [s0, s1-1], looks at x0[t+1 .. min(t+k, s1-1)] (zero-padded at chunk end).
          Because chunk j's target ONLY updates fast weights for chunks > j, there is ZERO future leakage!
        """
        B, L, D = x0.shape
        outs = []
        for s0 in range(0, L, chunk_size):
            s1 = min(L, s0 + chunk_size)
            seg = x0[:, s0:s1, :]  # [B, C, D]
            # Shift left by 1 so pos t sees x0[t+1], right-pad by conv_k to look forward inside chunk
            seg_next = F.pad(seg[:, 1:, :], (0, 0, 0, self.conv_k))  # [B, C + conv_k - 1, D]
            y = self.x0_conv(seg_next.transpose(1, 2)).transpose(1, 2)  # [B, C, D]
            outs.append(y)
        return torch.cat(outs, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids=None,
        block_mask=None,
        pad_id: int = 17,
        return_logits: bool = False,
        chunk_size: int = None,
        fast_states: list = None,
        return_states: bool = False,
        ttt_off: bool = False,
    ):
        B, L = x.shape
        if pos_ids is None:
            pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        cs = chunk_size if chunk_size is not None else self.chunk_size

        x0 = self.emb(x)
        x0_t = self.compute_chunked_ntp_target(x0, cs) if not ttt_off else x0
        h = x0
        out_states = []
        for i, blk in enumerate(self.blocks):
            if i >= self.ttt_start:
                st_in = fast_states[i - self.ttt_start] if fast_states is not None else None
                h, st_out = blk.forward_with_ttt(
                    h, x0_t, self.cos, self.sin, pos_ids, block_mask,
                    chunk_size=cs, fast_state=st_in, ttt_off=ttt_off
                )
                out_states.append(st_out)
            else:
                h = blk(h, self.cos, self.sin, pos_ids, block_mask)
        h = self.norm(h)
        if return_logits:
            logits = self.head(h)
            return (logits, out_states) if return_states else logits

        targets = x[:, 1:].contiguous()
        if pad_id >= 0:
            targets = targets.masked_fill(targets == pad_id, -100)
        h_shift = h[:, :-1, :].reshape(-1, h.size(-1))
        t_shift = targets.reshape(-1)
        total_loss = h_shift.new_zeros((), dtype=torch.float32)
        total_valid = (t_shift != -100).sum().clamp(min=1)
        for s in range(0, h_shift.size(0), 8192):
            lc = self.head(h_shift[s : s + 8192])
            total_loss = total_loss + F.cross_entropy(lc, t_shift[s : s + 8192], ignore_index=-100, reduction="sum").float()
        loss = total_loss / total_valid.float()
        return (loss, out_states) if return_states else loss


def build_v5_ttt_v2(base_model: nn.Module, ttt_layers: int = 6, mode: str = "inplace_delta", chunk_size: int = 512) -> V5TTTV2Model:
    m = V5TTTV2Model(base_model, ttt_layers=ttt_layers, mode=mode, chunk_size=chunk_size)
    m._init_blocks(base_model, mode)
    return m
