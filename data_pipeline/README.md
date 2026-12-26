# V5-200M 16.36B Pretraining & Long-Context Corpus Pipeline

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a> | <a href="https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b">Hugging Face Dataset</a> | <a href="../README.md">Back to Main README</a>
</p>

> **Hugging Face Dataset**: [MichaelWolf123/v5-200m-longctx-pretrain-16p4b](https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b)  
> **Format**: Flat little-endian `uint16` token IDs (`vocab_size = 32,000`, `EOT = 0`, `PAD = 17`, **Zero-PAD**, **Zero implicit top-up**)

---

## 1. End-to-End Data Processing Pipeline (端到端数据处理全流程)

```text
Raw Public Sources (ZH/EN Web, Wiki, Novels, QA, Python Code, Math)
   │
   ▼  [Stage A: Gate-0 Candidate Audit]  (v5_gate0_baseline_audit.py)
   │  • Reject high-noise/duplicate/traditional-heavy/template-heavy sources
   │  • 86,027 evaluation 25-char fingerprint decontamination scan -> 0.00% overlap
   │
   ▼  [Stage B: Targeted Narrative & QA Curation]  (v5_p00_dl_narrative_qa.py)
   │  • Curate Chinese novels (slang/fantasy filtered), Zhihu-KOL, COIG-CQIA, Firefly
   │  • Strip forum UI artifacts (👍/👎/👁), SEO abnormal spacing, ads & press templates
   │
   ▼  [Stage C: 125M @ 1.5B 4-Way Proxy Verification]  (v5_eval_8dim_probes.py)
   │  • Controlled 8-dim probe (5-domain unbiased OOD BPB, CORE M2/M3/M4, ICL gain, Dist-4, MBPP AST)
   │  • V5-Pilot-B outperforms V4.1 by -0.1084 OOD BPB & +4.41% CORE M2
   │
   ▼  [Stage D: 6-Bucket Topic-Capped Packing]  (v5_p04_build_final_17b.py + v5_p04b_fix_stage2_econ.py)
   │  • Per-topic real-time throttling: cap econ/law/society <= 24% (no global quality-score bias)
   │  • Zero-PAD Best-Fit packing with explicit EOT=0 boundaries & zero implicit top-up
   │  • Stage 1: 14.3673B tokens (seq_len=2048, 30 shards)
   │  • Stage 2:  1.9910B tokens (seq_len=4096,  4 shards)
   │
   ▼  [Stage E: Gate-2 Decoded Hard-Gate Audit]  (v5_p05_final_bin_audit.py)
   │  • Large-sample decoded audit (S1: 10,240 docs, S2: 7,028 docs) -> 6/6 Hard Gates 100% PASS
   │
   ▼  [Stage F: Pure Long-Doc Pool Extraction for TTT CPT]
      • Filter single documents >= 4,096 tokens from Stage 2 shards
      • Export `pure_long_4096/` (149.36M tokens, 36,466 continuous blocks, 0 EOT, 0 PAD)
```

---

## 2. Exact 6-Bucket Corpus Allocation (`04_final_bins_17b/`, 16.3583B Tokens)

| Bucket ID | Domain / Content Focus | Stage 1 (`2048`, 30 shards) | Stage 2 (`4096`, 4 shards) | Total Tokens | Key Cleaning & Cap Rules |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `C0_zh_commonsense_web` | Chinese general web & daily commonsense | 5.4204 B | 0.4000 B | **5.8204 B** | Topic-capped (`econ_law_soc <= 24%`), zero ads/SEO |
| `C1_zh_wiki_book_prose` | Clean simplified ZH Wiki, textbooks & prose | 2.1756 B | 0.5500 B | **2.7256 B** | Long-tail trivia/stub filter, simplified Chinese only |
| `C1b_zh_narrative_qa` | Chinese novels + Zhihu-KOL + COIG-CQIA + Firefly | 1.0713 B | 0.2910 B | **1.3623 B** | Strictly `<= 2.0` epochs; slang/fantasy regex filtered |
| `C2_en_general_qa` | FineWeb-Edu, Cosmopedia (detemplated), StackExchange | 1.7000 B | 0.3000 B | **2.0000 B** | Heavy template (`Course Unit:`) stripped |
| `C3_code_python_core` | Clean Python (+ light JS/C++), AST-valid | 2.2000 B | 0.2000 B | **2.4000 B** | Markdown fences stripped, FIM ratio capped at 15% |
| `C4_math_elem_logic` | FineMath-4+, InfiWebMath-4+ (UI-cleaned) | 1.8000 B | 0.2500 B | **2.0500 B** | Forum UI (`👍/👁`) stripped; duplicate-heavy MegaMath dropped |
| **Total (Zero Top-up)** | **All 6 Buckets Combined** | **14.3673 B** | **1.9910 B** | **16.3583 B** | **80.2 tokens/param for 204M Dense backbone** |

---

## 3. Proxy Validation Results (125M @ 1.5B Tokens, Seed=42)

Raw logs: `../raw_data/ab_comparison_4way.json`

| Corpus Version | 5-Domain Unbiased OOD BPB (↓) | `zh_prose` (↓) | `zh_wiki` (↓) | CORE M2 (↑) | `chid_zh` (↑) | `c3_zh` (↑) | Temp=0.7 Dist-4 (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V3.1` (Legacy Baseline) | 1.2542 | 1.3020 | 1.4796 | 14.33% | 58.38% | 37.00% | 0.56 |
| `V4.1` (STEM-Skewed) | 1.2948 | 1.3529 | 1.5304 | 15.55% | 52.12% | 39.67% | 0.71 |
| `V5-Pilot-A` (Curated Local) | **1.1849** | 1.2275 | 1.3226 | 18.36% | 62.12% | 37.17% | 0.67 |
| **`V5-Pilot-B` (+14% Narrative/QA)** | 1.1864 | **1.2100** | **1.3210** | **19.96%** | **69.12%** | **39.00%** | **0.76** |

---

## 4. Gate-2 Final Decoded Audit Summary (`raw_data/v5_final_17b_gate2_audit.json`)

| Hard Gate | Verification Metric | Stage 1 (`10,240` sampled docs) | Stage 2 (`7,028` sampled docs) | Verdict |
| :--- | :--- | :---: | :---: | :---: |
| **G0** | `PAD (id=17)` & Stray Special Tokens | `0` / `0` | `0` / `0` | **PASS** |
| **G1** | 50-char Benchmark Decontamination Overlap | `0.00%` | `0.00%` | **PASS** |
| **G2** | Token-Weighted `econ_law_soc` Topic Ratio | `23.31%` | `23.77%` | **PASS** |
| **G3** | Ads / SEO / Forum UI Artifacts | `0.00%` | `0.00%` | **PASS** |
| **G4** | Wiki Long-Tail Stub Ratio | `3.1%` | `2.1%` | **PASS** |
| **G5** | Zero Implicit Top-up & Exact Shard Accounting | `14.3673B` (30 shards) | `1.9910B` (4 shards) | **PASS** |

---

## 5. Pure Long-Document CPT Pool (`pure_long_4096/`)

To eliminate cross-document fast-weight state contamination during Test-Time Training (TTT) continual pretraining (where standard packed Stage-2 blocks have a median document length of only 567 tokens), we extract continuous 4,096-token slices strictly from single documents `>= 4,096` tokens:
- **Total blocks**: `36,466` (`149,364,736` tokens from `34,922` independent long documents)
- **EOT count**: `0` | **PAD count**: `0`
- **Direct download**: [Hugging Face `pure_long_4096/`](https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b/tree/main/pure_long_4096)

## 6. Quick Usage

```python
import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO = "MichaelWolf123/v5-200m-longctx-pretrain-16p4b"
tok = AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
bin_path = hf_hub_download(REPO, "pure_long_4096/pure_long_4096_shard_000.bin", repo_type="dataset")

blocks = np.memmap(bin_path, dtype=np.uint16, mode="r").reshape(-1, 4096)
print("Shape:", blocks.shape, "| Sample:", tok.decode(blocks[0][:120]))
```
