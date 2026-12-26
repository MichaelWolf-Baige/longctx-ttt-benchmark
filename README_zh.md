# 长上下文测试时训练（TTT）基准复现与 64K 扩展分析

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b">Hugging Face 开源预训练数据集 (16.36B Tokens)</a>
</p>

本项目在消费级双卡平台（2× RTX 3090 24GB）上，建立了严格零数据泄漏、可全链路复现的长上下文 **测试时训练（Test-Time Training, TTT）** 横向对比基准，完整开源 **204M Hybrid Muon 基座预训练代码、16.36B 语料清洗与门控审计流水线、四类代表性 TTT 算法实现、原始实测 JSON 日志及出版级图表复现脚本**。

---

## 核心架构与双轨评测设计

- **轨道一（全透明受控机理研究）**：从头构建 16.36B 零污染中英双语语料，采用 **Hybrid Muon + AdamW** 优化器与两阶段 WSD（`2048 → 4096`）调度预训练 **204M Dense 基座**（`24L × 768d`, GQA 3:1, QK-RMSNorm, RoPE `θ=500k`），在 0% 重叠 `0 → 32K` 双语长文档上开展流式因果评测。
- **轨道二（下游长上下文实战）**：基于开源 **`Qwen2.5-1.5B-Instruct`**，在 **120 题自然文本干草堆 RULER（4K–32K）** 与 **120 题 LongBench（>3,000 tokens，中英 4 任务）** 上开展大样本评测，并同步监控格式遵循率与生成多样性（`Dist-4`）。

### 已复现的四类代表性 TTT 范式
1. **`Online-TTFT (NTP-Backprop)`**（对应 TTT-E2E 推理期在线微调机制）：单次前向分段计算流，零架构改动、零 CPT，仅更新后 6 层 MLP `down_proj`，文档结束无损重置。
2. **`In-Place TTT`**（*Feng et al., ICLR 2026 Oral, arXiv:2604.06169*）：原地复用预训练 MLP `W_down` 为快权重；V2 版对齐块内右移 `Conv1D` LM 目标、Delta-Rule 误差修正与 `slow_rms` 残差量级匹配。
3. **`In-Place LaCT-Muon`**（借鉴 *Zhang et al., ICLR 2026, arXiv:2505.23884*）：在原地大块线性快权重上引入动量与 5 步 BF16 Newton-Schulz 正交化更新器。
4. **`TTT-NTP` 闭式岭回归**（*Ouyang et al., Findings of EMNLP 2026, arXiv:2606.21803*）：以对应 MLP 层下一位置隐状态为监督目标的零 CPT 闭式岭回归对照实现。

---

## 关键实测结果

### 1. 轨道一：`0 → 32K` 零泄漏位置级 NLL 与算力公平对照（204M）

| 方法 | 综合 ALL NLL (↓) | 英文 16K–32K (↓) | 中文 8K–16K (↓) | 吞吐 (tok/s) | 峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Full_Attn`（4K 外推） | 4.2703 | 5.3994 | 4.2434 | 35,312 | 1.83 GB |
| `SWA_2048`（滑窗基线） | 3.6311 | 3.2582 | 3.9967 | 27,633 | 1.41 GB |
| `SWA_4096`（大滑窗算力对照） | 3.6135 | 3.2303 | 3.9857 | 14,658 | 2.03 GB |
| **`Online_TTFT`（`w=2048, L6, lr=6e-3`, 单前向）** | **3.6022** | **3.2089** | **3.9624** | **20,223** | 2.23 GB |
| **`SWA_4096 + Online_TTFT`（叠加互补）** | **3.5941** | **3.1930** | **3.9630** | 11,328 | 3.50 GB |

- **Chunk Shuffle 因果拆解**：随机打乱 `0–16K` 块顺序后 EN `16K–32K` NLL 为 `3.2188`（正常顺序 `3.2138`，SWA `3.2582`），揭示约 **88.7%** 收益来自顺序无关的文档分布适应，**11.3%** 来自跨段顺序记忆。
- **Muon 残差流 BF16 下溢诊断**：实测 Hybrid Muon 基座第 18 层残差流 `RMS = 4,834.6`（`slow_out RMS = 1,128.9`），导致常规 `RMSNorm(1.0)` 快权重分支在 BF16 下舍入归零；采用 `slow_rms` 残差量级注入即可消除下溢。

### 2. 单卡 RTX 3090 `2K → 64K` 显存墙与吞吐交叉点

| 方法 | 2K 显存 / 吞吐 | 16K 显存 / 吞吐 | 32K 显存 / 吞吐 | **64K 显存 / 吞吐** |
| :--- | :---: | :---: | :---: | :---: |
| `Full_Attn` | 1.43 GB / 51.2k | 1.47 GB / 44.3k | 1.84 GB / 32.5k | **2.87 GB / 20.9k** |
| `SWA_2048` | 1.42 GB / 50.0k | 1.42 GB / 27.8k | 1.42 GB / 27.8k | **1.42 GB / 27.8k** |
| **`InPlace_TTT_c1024`** | 1.61 GB / 45.5k | 1.61 GB / 24.9k | **1.61 GB** / 24.9k | **1.61 GB (-44%) / 24.9k (+19%)** |
| `InPlace_LaCT_Muon_c1024` | 1.66 GB / 33.6k | 1.66 GB / 20.8k | **1.66 GB** / 20.7k | **1.66 GB (-42%) / 20.8k** |
| `Online_TTFT_1fwd` | 1.46 GB / 53.9k | 2.22 GB / 20.9k | 2.22 GB / 20.7k | **2.22 GB / 20.6k** |

---

## 预训练语料开源与数据处理全流程（Hugging Face + `data_pipeline/`）

- **Hugging Face 完整二进制数据集与分词器**：[MichaelWolf123/v5-200m-longctx-pretrain-16p4b](https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b)（国内镜像：[hf-mirror.com](https://hf-mirror.com/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b) ；含配套 32K `tokenizer/`、`pure_long_4096/` 149.36M 零 EOT 纯长文池、及 `04_final_bins_17b/` 16.36B 完整两阶段预训练分片）；
- **完整数据处理流程文档**：详见中文版 [`data_pipeline/README_zh.md`](data_pipeline/README_zh.md)（英文版 [`data_pipeline/README.md`](data_pipeline/README.md)），涵盖从原始开源语料到 16.36B 终版二进制分片的 **6 阶段端到端流水线**：
  1. **Gate-0 候选源验货与去污染**（`v5_gate0_baseline_audit.py`）：基于 86,027 条评测 25-char 指纹实时拦截评测泄漏（压至 `0.00%`），淘汰高重复/广告软文/繁体源；
  2. **定向叙事与问答补盲**（`v5_p00_dl_narrative_qa.py`）：补充中文小说（加粗口/玄幻正则过滤）、Zhihu-KOL、COIG-CQIA 与 Firefly，清洗论坛点赞 UI 与 SEO 空格噪声；
  3. **125M@1.5B 4-Way 代理验证**（`v5_eval_8dim_probes.py`）：8 维行为探针证实 `V5-Pilot-B` 较旧版 `V4.1` 无偏 OOD BPB 降 `-0.1084`、CORE M2 涨 `+4.41%`；
  4. **6 大分桶主题限流与零补齐打包**（`v5_p04_build_final_17b.py` & `v5_p04b_fix_stage2_econ.py`）：按主题实时限流将政经占比压至 ≤24%，Zero-PAD 打包 `Stage 1 (14.37B, 2048)` + `Stage 2 (1.99B, 4096)`；
  5. **Gate-2 大样本解码终验**（`v5_p05_final_bin_audit.py`）：S1 抽检 10,240 篇、S2 抽检 7,028 篇，6 项硬门控 100% PASS（见 `raw_data/v5_final_17b_gate2_audit.json`）；
  6. **TTT 专用纯长文池抽取**（`pure_long_4096/`）：从 Stage 2 筛出单篇 `≥4096 tokens` 的连续长文 36,466 块（149.36M tokens，0 EOT、0 PAD），彻底消除跨文档快权重状态污染。

---

## 仓库目录结构

```text
longctx-ttt-benchmark/
├── README.md / README_zh.md   # 中英双语说明文档
├── data_pipeline/             # 16.36B 预训练语料下载、清洗、去污染、配比打包与门控审计流水线
├── pretrain/                  # 204M 两阶段 WSD + Hybrid Muon 正式预训练源码
├── src/                       # 四类 TTT 算法模块 (V1/V2)、CPT、因果验证、轨道二及 64K 显存墙脚本
├── raw_data/                  # 全部实测原始 JSON/JSONL 日志（零硬编码）
├── scripts/                   # 600-DPI PNG + 矢量 PDF 出版级图表一键复现脚本
├── requirements.txt
└── LICENSE
```

## 快速开始：一键复现全部高清图表

```bash
pip install -r requirements.txt
python scripts/plot_all_figures.py
```

运行后将直接读取 `raw_data/` 并在 `figures/` 目录输出全部 7 张 600-DPI PNG 与矢量 PDF 图表。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
