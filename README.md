# Long-Context Test-Time Training (TTT) Benchmark & Reproduction

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a> | <a href="https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b">Hugging Face Dataset (16.36B Tokens)</a>
</p>

A controlled, zero-leakage reproduction and comparative study of Test-Time Training (TTT) methods for long-context language modeling on consumer dual-GPU hardware (2x RTX 3090 24GB).

## Overview

We evaluate four orthogonal TTT paradigms under a unified **dual-track experimental framework**:
- **Track 1 (Controlled Mechanistic Study)**: A scratch-pretrained, fully transparent **204M Dense Transformer (`24L x 768d`, GQA 3:1, QK-RMSNorm, RoPE `theta=500k`)** trained on **16.36B** curated bilingual tokens with **Hybrid Muon + AdamW** under a 2-stage WSD schedule (`2048 -> 4096`).
- **Track 2 (Downstream Long-Context Evaluation)**: Open-source **`Qwen2.5-1.5B-Instruct`** evaluated on **120 natural-haystack RULER items (4K-32K)** and **120 LongBench items (>3,000 tokens, 4 bilingual tasks)**.

### Reproduced Methods
1. **Online-TTFT (NTP-Backprop)** (inference-time adaptation mechanism of TTT-E2E): Single-forward last-6-layer MLP `down_proj` online cross-entropy adaptation with bit-exact per-document reset.
2. **In-Place TTT** (*Feng et al., ICLR 2026 Oral, arXiv:2604.06169*): Repurposes pretrained MLP `W_down` as chunk-wise fast weights with within-chunk right-shifted `Conv1D` LM-aligned targets, Delta-Rule error correction, and `slow_rms` residual-scale matching.
3. **In-Place LaCT-Muon** (adapted from *Zhang et al., ICLR 2026, arXiv:2505.23884*): Large-chunk Momentum + 5-step BF16 Newton-Schulz orthogonalized fast-weight updates.
4. **TTT-NTP (Closed-Form Ridge)** (*Ouyang et al., Findings of EMNLP 2026, arXiv:2606.21803*): Zero-CPT closed-form ridge regression baseline supervised by next-position contextual MLP states.

## Key Empirical Findings

### 1. Track 1: 0 -> 32K Zero-Leakage Streaming NLL & Compute-Matched Comparison (204M)
| Method | ALL NLL (↓) | EN 16K-32K (↓) | ZH 8K-16K (↓) | Throughput (tok/s) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Full_Attn` (4K extrapolated) | 4.2703 | 5.3994 | 4.2434 | 35,312 | 1.83 GB |
| `SWA_2048` (baseline) | 3.6311 | 3.2582 | 3.9967 | 27,633 | 1.41 GB |
| `SWA_4096` (compute-matched) | 3.6135 | 3.2303 | 3.9857 | 14,658 | 2.03 GB |
| **`Online_TTFT` (`w=2048, L6, lr=6e-3`, 1-fwd)** | **3.6022** | **3.2089** | **3.9624** | **20,223** | 2.23 GB |
| **`SWA_4096 + Online_TTFT`** | **3.5941** | **3.1930** | **3.9630** | 11,328 | 3.50 GB |

- **Chunk-Shuffle Causal Disentanglement**: Shuffling `0-16K` prefix chunks yields `3.2188` vs. ordered `3.2138` on EN `16K-32K` (vs. SWA `3.2582`), revealing **88.7%** order-invariant lexical/style adaptation and **11.3%** ordered long-range memory.
- **Muon Deep Residual BF16 Underflow Diagnosis**: Deep layers of Muon-pretrained backbones exhibit high residual magnitudes (`RMS = 4,834.6`, `slow_out RMS = 1,128.9`), causing standard `RMSNorm(1.0)` fast-weight branches to underflow to exact zero in BF16. Matching injection scale via `slow_rms` resolves underflow cleanly.

### 2. Track 2: 2K -> 64K Memory Wall & Throughput Crossover (Single RTX 3090)
| Method | 2K VRAM / TPS | 16K VRAM / TPS | 32K VRAM / TPS | **64K VRAM / TPS** |
| :--- | :---: | :---: | :---: | :---: |
| `Full_Attn` | 1.43 GB / 51.2k | 1.47 GB / 44.3k | 1.84 GB / 32.5k | **2.87 GB / 20.9k** |
| `SWA_2048` | 1.42 GB / 50.0k | 1.42 GB / 27.8k | 1.42 GB / 27.8k | **1.42 GB / 27.8k** |
| **`InPlace_TTT_c1024`** | 1.61 GB / 45.5k | 1.61 GB / 24.9k | **1.61 GB** / 24.9k | **1.61 GB (-44%) / 24.9k (+19%)** |
| `InPlace_LaCT_Muon_c1024` | 1.66 GB / 33.6k | 1.66 GB / 20.8k | **1.66 GB** / 20.7k | **1.66 GB (-42%) / 20.8k** |
| `Online_TTFT_1fwd` | 1.46 GB / 53.9k | 2.22 GB / 20.9k | 2.22 GB / 20.7k | **2.22 GB / 20.6k** |

## Pretraining Data & Curation Pipeline

- **Open-Source Dataset (Hugging Face)**: [MichaelWolf123/v5-200m-longctx-pretrain-16p4b](https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b) — includes the 32K `tokenizer/`, `pure_long_4096/` (149.36M zero-EOT continuous 4096-token blocks for TTT CPT), and the full 16.36B 2-stage binary shards (`04_final_bins_17b/`).
- **Full Data Processing Documentation**: See [`data_pipeline/README.md`](data_pipeline/README.md) for the complete 6-stage pipeline (Gate-0 audit → 86k fingerprint decontamination → 125M@1.5B 4-way proxy verification → topic-capped 6-bucket packing → Gate-2 decoded audit → pure long-doc extraction).

## Repository Structure

```text
longctx-ttt-benchmark/
├── README.md / README_zh.md   # Bilingual documentation (EN / ZH)
├── data_pipeline/             # 16.36B pretraining corpus curation, decontamination & Gate-2 audit pipeline
├── pretrain/                  # 204M 2-stage WSD + Hybrid Muon pretraining script
├── src/                       # All TTT modules (V1/V2), CPT, causal verification, Track 2 & 64K memory wall scripts
├── raw_data/                  # Verified raw JSON/JSONL logs from all experiments (zero hardcoded numbers)
├── scripts/                   # Publication-grade 600-DPI PNG + Vector PDF figure generator
├── requirements.txt
└── LICENSE
```

## Quick Start: Reproduce All Publication Figures

```bash
pip install -r requirements.txt
python scripts/plot_all_figures.py
```

All figures will be generated directly from `raw_data/` into `figures/` (both 600-DPI PNG and vector PDF).

## License

This project is released under the [MIT License](LICENSE).
