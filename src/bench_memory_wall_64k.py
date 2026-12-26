#!/usr/bin/env python3
"""
Step 5: 2K -> 64K Memory Wall & Latency Scaling Benchmark on V5-204M (Single RTX 3090 24GB).
Measures Peak VRAM (GB) and Throughput (tok/s) & Wall-Clock Latency (s) across L in [2048, 4096, 8192, 16384, 32768, 65536]
for:
  1. Full_Attn          (O(L^2) time, O(L) activation/KV growth -> hits memory/latency wall!)
  2. SWA_2048           (O(1) VRAM, O(L) linear latency)
  3. Online_TTFT_1fwd   (O(1) VRAM, O(L) linear latency with single-forward last-6-layer backprop)
  4. InPlace_TTT_c1024  (O(1) VRAM, O(L) linear latency, closed-form Delta-Rule forward update)
  5. LaCT_Muon_c1024    (O(1) VRAM, O(L) linear latency, Delta-Rule + 5-step Newton-Schulz Muon)
"""
import gc, json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, "./pretrain")
sys.path.insert(0, "./src")
import train_v41_dense125m as base_mod
from bench_step1_online_ttft import eval_full_attn_doc, eval_swa_doc
from track1_mini_verify import eval_online_ttft_single_fwd
from ttt_modules_v2 import build_v5_ttt_v2
from train_and_eval_v2_mini import eval_v2_decoupled_doc

LENGTHS = [2048, 4096, 8192, 16384, 32768, 65536]


def run_safe(fn):
    gc.collect()
    torch.cuda.empty_cache()
    try:
        torch.cuda.synchronize()
        res = fn()
        torch.cuda.synchronize()
        # res: (nll, dt, vram_gb, ...)
        return {"ok": True, "sec": round(res[1], 3), "vram_gb": round(res[2], 2)}
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            gc.collect()
            torch.cuda.empty_cache()
            return {"ok": False, "error": "OOM"}
        raise


def main():
    device = torch.device("cuda:0")
    ckpt_p = "./checkpoints/v5_204m_final_16p4B.pt"
    out_p = Path("./raw_data/memory_wall_2k_to_64k.json")

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["max_len"] = 65536
    base_model = base_mod.MiniMindDense125M(**cfg).to(device)
    base_model.load_state_dict(ck["model"])
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_dn_cpu = {i: blk.dn.weight.detach().cpu().clone() for i, blk in enumerate(base_model.blocks)}

    # Synthetic deterministic token sequences up to 64K
    torch.manual_seed(42)
    seq_64k = torch.randint(100, 30000, (65536,)).tolist()

    # Warmup GPU
    _ = eval_swa_doc(base_model, seq_64k[:2048], device)

    results = {"lengths": LENGTHS, "methods": {}}

    # 1. Full_Attn, SWA_2048, Online_TTFT_1fwd
    for mname in ["Full_Attn", "SWA_2048", "Online_TTFT_1fwd"]:
        results["methods"][mname] = {}
        for L in LENGTHS:
            ids = seq_64k[:L]
            if mname == "Full_Attn":
                r = run_safe(lambda: eval_full_attn_doc(base_model, ids, device))
            elif mname == "SWA_2048":
                r = run_safe(lambda: eval_swa_doc(base_model, ids, device, window=2048, stride=1024))
            else:
                r = run_safe(lambda: eval_online_ttft_single_fwd(base_model, base_dn_cpu, ids, device, adapt_layers=6, lr=6e-3, window=2048, stride=1024))
                for i, blk in enumerate(base_model.blocks):
                    blk.dn.weight.data.copy_(base_dn_cpu[i].to(device))
                    blk.dn.weight.requires_grad_(False)
            if r["ok"]:
                r["tps"] = round(L / max(r["sec"], 1e-6), 1)
            results["methods"][mname][str(L)] = r
            print(f"  [{mname:18s}] L={L:5d} | {r}", flush=True)

    del base_model, base_dn_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # 2. InPlace_TTT_c1024 & LaCT_Muon_c1024 (V2 architecture)
    for mname, mode in [("InPlace_TTT_c1024", "inplace_delta"), ("LaCT_Muon_c1024", "lact_delta_muon")]:
        m_base = base_mod.MiniMindDense125M(**cfg)
        m_base.load_state_dict(ck["model"])
        m_ttt = build_v5_ttt_v2(m_base, ttt_layers=6, mode=mode, chunk_size=1024).to(device)
        m_ttt.eval()
        _ = eval_v2_decoupled_doc(m_ttt, seq_64k[:2048], device, swa_window=2048, swa_stride=1024, chunk_size=1024)
        results["methods"][mname] = {}
        for L in LENGTHS:
            ids = seq_64k[:L]
            r = run_safe(lambda: eval_v2_decoupled_doc(m_ttt, ids, device, swa_window=2048, swa_stride=1024, chunk_size=1024))
            if r["ok"]:
                r["tps"] = round(L / max(r["sec"], 1e-6), 1)
            results["methods"][mname][str(L)] = r
            print(f"  [{mname:18s}] L={L:5d} | {r}", flush=True)
        del m_ttt, m_base
        gc.collect()
        torch.cuda.empty_cache()

    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
