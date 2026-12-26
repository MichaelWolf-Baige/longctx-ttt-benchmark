# V5-200M 16.36B 预训练与长上下文语料处理全流程

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b">Hugging Face 数据集</a> | <a href="../README_zh.md">返回项目中文主页</a>
</p>

> **Hugging Face 开源数据集**：[MichaelWolf123/v5-200m-longctx-pretrain-16p4b](https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b)（国内镜像：[hf-mirror.com](https://hf-mirror.com/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b)）  
> **数据格式**：扁平小端 `uint16` 词元 ID 数组（词表大小 `32,000`，`EOT = 0`，`PAD = 17`，**零填充 Zero-PAD**、**零隐式补齐**）

---

## 1. 端到端六阶段数据处理全流程

```text
原始公开语料源（中英网页、维基百科、中文叙事小说、问答社区、Python 代码、数学推理）
   │
   ▼  [阶段 A：Gate-0 候选源验货与去污染]  (v5_gate0_baseline_audit.py)
   │  • 淘汰高噪声、高重复、繁体主导、广告软文与强模板化数据源
   │  • 内置 86,027 条评测基准 25-char 指纹实时扫描拦截 -> 评测泄漏压至 0.00%
   │
   ▼  [阶段 B：定向叙事与高质量问答补盲]  (v5_p00_dl_narrative_qa.py)
   │  • 补充中文叙事小说（加粗口/玄幻/网文模板正则过滤）、Zhihu-KOL、COIG-CQIA、Firefly
   │  • 清洗论坛点赞/浏览 UI 噪声（👍/👎/👁）、SEO 异常空格、软文与公文模板
   │
   ▼  [阶段 C：125M @ 1.5B 4-Way 受控代理验证]  (v5_eval_8dim_probes.py)
   │  • 统一 8 维行为探针评测（5 域无偏 OOD BPB、CORE M2/M3/M4、ICL 增益、Dist-4、MBPP AST）
   │  • V5-Pilot-B 较旧版 V4.1 无偏 OOD BPB 骤降 -0.1084，CORE M2 跃升 +4.41%
   │
   ▼  [阶段 D：6 大分桶按主题实时限流与零补齐打包]  (v5_p04_build_final_17b.py + v5_p04b_fix_stage2_econ.py)
   │  • 按主题实时限流：将经济/法律/社会公文占比硬压制在 ≤ 24%（杜绝全局质量打分偏置）
   │  • Zero-PAD Best-Fit 打包，显式 EOT=0 边界分隔，零隐式补齐
   │  • Stage 1：14.3673B tokens（seq_len=2048，30 个分片）
   │  • Stage 2： 1.9910B tokens（seq_len=4096， 4 个分片）
   │
   ▼  [阶段 E：Gate-2 大样本解码硬门控终验]  (v5_p05_final_bin_audit.py)
   │  • 大样本解码抽检（Stage 1 抽检 10,240 篇，Stage 2 抽检 7,028 篇）-> 6/6 硬门控 100% PASS
   │
   ▼  [阶段 F：TTT 专用纯长文池抽取]
      • 从 Stage 2 分片中严格筛选单篇连续长度 ≥ 4,096 tokens 的独立长文档
      • 导出 `pure_long_4096/`（149.36M tokens，36,466 块，0 EOT，0 PAD）
```

---

## 2. 六大分桶精确配比（`04_final_bins_17b/`，总计 16.3583B Tokens）

| 分桶编号 | 领域与核心内容 | Stage 1（`2048`, 30 分片） | Stage 2（`4096`, 4 分片） | 合计 Token | 核心清洗与限流规则 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `C0_zh_commonsense_web` | 中文通用网页与日常通识 | 5.4204 B | 0.4000 B | **5.8204 B** | 按主题限流（`econ_law_soc ≤ 24%`），零广告/SEO |
| `C1_zh_wiki_book_prose` | 洁净简体中文维基、教材与散文 | 2.1756 B | 0.5500 B | **2.7256 B** | 过滤长尾冷僻词条与过短条目，仅保留简体中文 |
| `C1b_zh_narrative_qa` | 中文小说 + Zhihu-KOL + COIG-CQIA + Firefly | 1.0713 B | 0.2910 B | **1.3623 B** | 严格限制 `≤ 2.0` epochs；粗口/玄幻正则过滤 |
| `C2_en_general_qa` | FineWeb-Edu、去模板 Cosmopedia、StackExchange | 1.7000 B | 0.3000 B | **2.0000 B** | 剥离强模板前缀（如 `Course Unit:`） |
| `C3_code_python_core` | 洁净 Python（含少量 JS/C++），通过 AST 校验 | 2.2000 B | 0.2000 B | **2.4000 B** | 去除 Markdown 围栏，FIM 比例上限 15% |
| `C4_math_elem_logic` | FineMath-4+、去 UI 噪声 InfiWebMath-4+ | 1.8000 B | 0.2500 B | **2.0500 B** | 剥离论坛 UI（`👍/👁`）；淘汰高重复 MegaMath |
| **总计（零隐式补齐）** | **全部 6 大分桶合计** | **14.3673 B** | **1.9910 B** | **16.3583 B** | **对应 204M Dense 基座约 80.2 tokens/param** |

---

## 3. 125M @ 1.5B 四组受控代理消融结果（Seed=42）

原始实测日志见：[`../raw_data/ab_comparison_4way.json`](../raw_data/ab_comparison_4way.json)

| 语料版本 | 5 域无偏 OOD BPB (↓) | `zh_prose` (↓) | `zh_wiki` (↓) | CORE M2 (↑) | `chid_zh` (↑) | `c3_zh` (↑) | Temp=0.7 Dist-4 (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V3.1`（旧基线） | 1.2542 | 1.3020 | 1.4796 | 14.33% | 58.38% | 37.00% | 0.56 |
| `V4.1`（理工偏向版） | 1.2948 | 1.3529 | 1.5304 | 15.55% | 52.12% | 39.67% | 0.71 |
| `V5-Pilot-A`（本地净化版） | **1.1849** | 1.2275 | 1.3226 | 18.36% | 62.12% | 37.17% | 0.67 |
| **`V5-Pilot-B`（+14% 叙事/问答）** | 1.1864 | **1.2100** | **1.3210** | **19.96%** | **69.12%** | **39.00%** | **0.76** |

---

## 4. Gate-2 终版二进制大样本解码审计结果（`raw_data/v5_final_17b_gate2_audit.json`）

| 硬门控项 | 审计指标 | Stage 1（抽检 `10,240` 篇） | Stage 2（抽检 `7,028` 篇） | 验收结论 |
| :--- | :--- | :---: | :---: | :---: |
| **G0** | `PAD (id=17)` 与杂散特殊词元 | `0` / `0` | `0` / `0` | **PASS** |
| **G1** | 50-char 评测基准去污染重叠率 | `0.00%` | `0.00%` | **PASS** |
| **G2** | 按 Token 加权政经/法律/社会占比 | `23.31%` | `23.77%` | **PASS** |
| **G3** | 广告 / SEO / 论坛 UI 噪声残留 | `0.00%` | `0.00%` | **PASS** |
| **G4** | 维基长尾过短条目占比 | `3.1%` | `2.1%` | **PASS** |
| **G5** | 零隐式补齐与精确分片账目核对 | `14.3673B`（30 分片） | `1.9910B`（4 分片） | **PASS** |

---

## 5. TTT 专用纯长文继续预训练池（`pure_long_4096/`）

在常规 Stage 2 打包分片中，单篇文档长度中位数仅为 567 tokens（4096 块中仅 4.5% 无 EOT 截断），直接用于测试时训练（TTT）继续预训练会引入严重的跨文档快权重状态污染。为此，本项目专门从 Stage 2 抽取单篇长度严格 `≥ 4,096 tokens` 的连续长文切片：
- **总块数**：`36,466` 块（共 `149,364,736` tokens，源自 `34,922` 篇独立长文档）
- **EOT 计数**：`0` | **PAD 计数**：`0`
- **直接下载**：[Hugging Face `pure_long_4096/`](https://huggingface.co/datasets/MichaelWolf123/v5-200m-longctx-pretrain-16p4b/tree/main/pure_long_4096)

## 6. 快速加载示例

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
