#!/usr/bin/env python3
"""
Faithful PyTorch implementations of:
  1. In-Place TTT (Feng et al., ICLR 2026 Oral):
     - Repurposes pretrained SwiGLU MLP `dn` (down_proj) as fast weights W_down
     - LM-aligned targets via causal Conv1D over token embeddings + learnable W_target
     - Chunk-wise closed-form fast-weight update with learnable step-size eta & decay gamma
  2. LaCT (Zhang et al., ICLR 2026 - Test-Time Training Done Right):
     - Large-chunk fast-weight update with momentum + 5-step Newton-Schulz (Muon) orthogonalization
     - Supports configurable chunk_size (e.g. 64 vs 1024/2048) for controlled efficiency & accuracy ablations
"""
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention as _raw_flex_attention, create_block_mask

flex_attention = torch.compile(_raw_flex_attention)

sys.path.insert(0, "./pretrain")
import train_v41_dense125m as base_mod

apply_rope = base_mod.apply_rope


def newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Differentiable-friendly / fast BF16 5-step Newton-Schulz orthogonalization for LaCT-Muon fast weights."""
    # G: [B, D, I]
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


class InPlaceTTTWrapper(nn.Module):
    """
    Wraps a pretrained DenseBlock in-place:
      - Keeps pretrained Attention + SwiGLU (g, u, dn) weights intact
      - Adds lightweight LM-aligned target head (W_target), step-size gate (eta_proj), decay gate (gamma_proj)
      - Supports both:
          mode="inplace_sgd"  : In-Place TTT (Feng et al., ICLR 2026) closed-form Hebbian/SGD fast-weight update
          mode="lact_muon"    : LaCT (Zhang et al., ICLR 2026) large-chunk Momentum + Muon fast-weight update
    """

    def __init__(self, base_block: nn.Module, d_model: int, inter_dim: int, mode: str = "inplace_sgd"):
        super().__init__()
        self.base = base_block
        self.d_model = d_model
        self.inter_dim = inter_dim
        self.mode = mode

        # LM-aligned target projection from causal Conv1D(X_0)
        self.w_target = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.w_target.weight, mean=0.0, std=0.02)

        # Per-token step-size gate eta (initialized small so model starts close to pretrained base)
        self.eta_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.eta_proj.weight)
        nn.init.constant_(self.eta_proj.bias, -3.5)  # sigmoid(-3.5) ~ 0.029

        # Per-chunk decay gate gamma (initialized ~0.95 for long-range memory retention)
        self.gamma_logit = nn.Parameter(torch.tensor(3.0))  # sigmoid(3.0) ~ 0.952

        # Output scaling factor for fast-weight delta branch (initialized small for smooth CPT start)
        self.delta_scale = nn.Parameter(torch.tensor(0.1))

        # RMSNorm on fast-weight read output for stability over 32K+ tokens
        self.fast_norm = base_mod.RMSNorm(d_model)

    def forward_with_ttt(
        self,
        x: torch.Tensor,
        x0_conv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
        block_mask=None,
        chunk_size: int = 512,
        fast_state: dict = None,
    ):
        """
        x       : [B, L, D] hidden states
        x0_conv : [B, L, D] causal Conv1D over token embeddings (LM-aligned signal)
        fast_state: optional dict {"dW": [B, D, I], "M": [B, D, I]} for streaming across windows
        """
        B, L, D = x.shape
        # 1. Pretrained Attention sublayer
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

        # 2. Pretrained SwiGLU intermediate activations Z: [B, L, I]
        h2 = self.base.n2(x)
        z = F.silu(self.base.g(h2)) * self.base.u(h2)
        slow_out = self.base.dn(z)  # [B, L, D]

        # 3. In-Place TTT / LaCT chunk-wise fast-weight read & update on W_down
        # Target V_tilde from LM-aligned causal Conv1D(X_0)
        v_tilde = self.w_target(x0_conv)  # [B, L, D]
        eta = torch.sigmoid(self.eta_proj(h2))  # [B, L, 1]
        gamma = torch.sigmoid(self.gamma_logit)
        z_norm = F.normalize(z.float(), dim=-1).to(z.dtype)  # unit-norm keys for stable fast-weight update

        if fast_state is None:
            dW = x.new_zeros((B, D, self.inter_dim), dtype=torch.float32)
            M = x.new_zeros((B, D, self.inter_dim), dtype=torch.float32) if self.mode == "lact_muon" else None
        else:
            dW = fast_state["dW"]
            M = fast_state.get("M", None)

        fast_outs = []
        n_chunks = (L + chunk_size - 1) // chunk_size
        rms_scale = 0.2 * math.sqrt(max(D, self.inter_dim))

        for ci in range(n_chunks):
            s0 = ci * chunk_size
            s1 = min(L, s0 + chunk_size)
            zc = z_norm[:, s0:s1, :]  # [B, C, I]
            vc = v_tilde[:, s0:s1, :]  # [B, C, D]
            ec = eta[:, s0:s1, :]  # [B, C, 1]

            # STRICTLY CAUSAL READ: chunk ci only reads dW accumulated from chunks 0..ci-1
            fo = torch.bmm(zc.float(), dW.transpose(-2, -1)).to(x.dtype)  # [B, C, D]
            fast_outs.append(fo)

            # UPDATE dW using chunk ci (skip if last chunk during non-streaming training? Keep for streaming!)
            c_len = float(s1 - s0)
            # Weighted outer product sum: [B, D, C] @ [B, C, I] -> [B, D, I]
            grad_w = torch.bmm((vc * ec).float().transpose(-2, -1), zc.float()) / c_len
            if self.mode == "lact_muon":
                # LaCT: Momentum + 5-step Newton-Schulz orthogonalization (Muon fast-weight optimizer)
                M = 0.9 * M + grad_w
                orth = newton_schulz_5(M, steps=5)
                dW = gamma * dW + (ec.mean(dim=(1, 2)).view(B, 1, 1) * rms_scale) * orth
            else:
                # In-Place TTT: closed-form chunk-wise fast-weight update
                dW = gamma * dW + grad_w

        fast_out = self.fast_norm(torch.cat(fast_outs, dim=1))
        x = x + slow_out + self.delta_scale * fast_out

        new_state = {"dW": dW}
        if self.mode == "lact_muon":
            new_state["M"] = M
        return x, new_state


class V5TTTModel(nn.Module):
    """Wraps MiniMindDense125M with In-Place TTT or LaCT-Muon on the last `ttt_layers` blocks."""

    def __init__(self, base_model: nn.Module, ttt_layers: int = 6, mode: str = "inplace_sgd", chunk_size: int = 512):
        super().__init__()
        self.cfg = dict(base_model.cfg)
        self.cfg.update({"ttt_layers": ttt_layers, "ttt_mode": mode, "chunk_size": chunk_size})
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

        # Shared causal depthwise Conv1D over initial token embeddings X_0 (kernel=4, strictly causal)
        self.conv_k = 4
        self.x0_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=self.conv_k, groups=self.d_model, bias=True
        )
        nn.init.normal_(self.x0_conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.x0_conv.bias)

        blocks = []
        for i, blk in enumerate(base_model.blocks):
            if i >= self.ttt_start:
                blocks.append(InPlaceTTTWrapper(blk, self.d_model, self.inter_dim, mode=mode))
            else:
                blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

    def compute_x0_conv(self, x0: torch.Tensor) -> torch.Tensor:
        # x0: [B, L, D] -> causal Conv1D -> [B, L, D]
        xt = x0.transpose(1, 2)  # [B, D, L]
        xt = F.pad(xt, (self.conv_k - 1, 0))
        return self.x0_conv(xt).transpose(1, 2)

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
    ):
        B, L = x.shape
        if pos_ids is None:
            pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        cs = chunk_size if chunk_size is not None else self.chunk_size

        x0 = self.emb(x)
        x0_c = self.compute_x0_conv(x0)
        h = x0
        out_states = []
        for i, blk in enumerate(self.blocks):
            if i >= self.ttt_start:
                st_in = fast_states[i - self.ttt_start] if fast_states is not None else None
                h, st_out = blk.forward_with_ttt(h, x0_c, self.cos, self.sin, pos_ids, block_mask, chunk_size=cs, fast_state=st_in)
                out_states.append(st_out)
            else:
                h = blk(h, self.cos, self.sin, pos_ids, block_mask)
        h = self.norm(h)
        if return_logits:
            logits = self.head(h)
            return (logits, out_states) if return_states else logits

        # Chunked CE loss
        targets = x[:, 1:].contiguous()
        if pad_id >= 0:
            targets = targets.masked_fill(targets == pad_id, -100)
        h_shift = h[:, :-1, :].reshape(-1, h.size(-1))
        t_shift = targets.reshape(-1)
        chunk = 8192
        total_loss = h_shift.new_zeros((), dtype=torch.float32)
        total_valid = (t_shift != -100).sum().clamp(min=1)
        for s in range(0, h_shift.size(0), chunk):
            lc = self.head(h_shift[s : s + chunk])
            total_loss = total_loss + F.cross_entropy(lc, t_shift[s : s + chunk], ignore_index=-100, reduction="sum").float()
        loss = total_loss / total_valid.float()
        return (loss, out_states) if return_states else loss
