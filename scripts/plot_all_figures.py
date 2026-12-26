#!/usr/bin/env python3
"""
Publication-Grade (NeurIPS / ICLR / Nature Style) Figure Generator
Generates 600-DPI PNG + Vector PDF figures strictly from verified raw_data/*.json.

Design System:
  - Colorblind-safe refined Okabe-Ito + Paul Tol palette (muted, harmonious, print-safe)
  - Soft charcoal (#2C313A) spines & text instead of harsh #000000
  - Despined axes (top/right removed on single-y plots; subtle horizontal gridlines behind data)
  - White-edged markers (markeredgecolor='white') & frameless legends
  - Consistent lowercase bold panel labels (a), (b), (c) and uncluttered callouts
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------- Publication Design System ----------------
CHARCOAL = "#2C313A"
MUTED_TEXT = "#525866"
GRID_COLOR = "#E6E8EC"

PAL = {
    "blue": "#0072B2",       # Okabe-Ito Deep Blue
    "sky": "#56B4E9",        # Okabe-Ito Sky Blue
    "teal": "#009E73",       # Okabe-Ito Bluish Green
    "amber": "#E69F00",      # Okabe-Ito Orange/Amber
    "crimson": "#C83E37",    # Nature Refined Crimson
    "purple": "#7A5195",     # Tol Muted Purple
    "rose": "#CC6677",       # Tol Rose
    "slate": "#7D8590",      # Neutral Slate Gray
    "light_slate": "#B0B7C3",
    "sand": "#F6E8C3",       # Soft Highlight Band
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": CHARCOAL,
    "axes.labelsize": 9.5,
    "axes.labelcolor": CHARCOAL,
    "axes.edgecolor": "#4A505C",
    "axes.linewidth": 0.85,
    "xtick.color": CHARCOAL,
    "ytick.color": CHARCOAL,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 8.3,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DATA_DIR = Path(__file__).resolve().parent.parent / "raw_data"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def style_ax(ax, has_twin=False):
    ax.spines["top"].set_visible(False)
    if not has_twin:
        ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, color=GRID_COLOR, alpha=0.95, zorder=0)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)


def save_pub(fig, stem: str):
    png_p = FIG_DIR / f"{stem}.png"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_p, bbox_inches="tight", pad_inches=0.12, dpi=600)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {png_p.name} + {pdf_p.name}")


def plot_fig1():
    ab4 = json.loads((DATA_DIR / "ab_comparison_4way.json").read_text(encoding="utf-8"))
    arch4 = json.loads((DATA_DIR / "arch_ablation_4way.json").read_text(encoding="utf-8"))
    v24_16 = json.loads((DATA_DIR / "arch_24L_vs_16L_1p5b.json").read_text(encoding="utf-8"))

    # --- Standalone Fig 1a (for Chapter 3.1: Data Proxy Ablation) ---
    fig_a, ax = plt.subplots(figsize=(7.6, 4.2))
    style_ax(ax, has_twin=True)
    models_k = ["V3.1", "V4.1", "V5_PilotA", "V5_PilotB"]
    models_d = ["V3.1\n(旧基线)", "V4.1\n(STEM偏向)", "V5-Pilot-A\n(纯本地净化)", "V5-Pilot-B\n(选定配比)"]
    ood_d = [float(ab4[k]["mean_5_unbiased_ood_bpb"]) for k in models_k]
    m2_d = [float(ab4[k]["core_m2_cf_byte"]) * 100.0 for k in models_k]

    x = np.arange(len(models_d))
    w = 0.34
    b1 = ax.bar(x - w / 2, ood_d, w, color=PAL["blue"], alpha=0.90, edgecolor="white", linewidth=0.9, label="5 域无偏 OOD BPB (↓)", zorder=3)
    ax.set_ylabel("无偏 OOD BPB (越低越好)", color=PAL["blue"], fontweight="bold")
    ax.set_ylim(1.12, 1.345)
    ax.set_xticks(x)
    ax.set_xticklabels(models_d, fontsize=9.0)
    ax.set_title("语料重构 4-Way 受控代理实验 (125M @ 1.5B Tokens, Seed=42)", pad=10)
    for bar, v in zip(b1, ood_d):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2, color=PAL["blue"], fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#4A505C")
    ax2.spines["right"].set_linewidth(0.85)
    ax2.grid(False)
    b2 = ax2.bar(x + w / 2, m2_d, w, color=PAL["amber"], alpha=0.90, edgecolor="white", linewidth=0.9, label="CORE M2 综合准确率 % (↑)", zorder=3)
    ax2.set_ylabel("CORE M2 准确率 (%)", color="#B87300", fontweight="bold")
    ax2.set_ylim(10, 24.5)
    for bar, v in zip(b2, m2_d):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, color="#9A6000", fontweight="bold")

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=1, fontsize=8.4)
    save_pub(fig_a, "fig1a_data_proxy_ablation")

    # --- 1x2 Fig 1bc (for Chapter 2.3: Architecture & Muon Optimizer Ablation) ---
    fig_bc, axes = plt.subplots(1, 2, figsize=(13.6, 4.5), gridspec_kw={"wspace": 0.25})

    ax = axes[0]
    style_ax(ax)
    a_keys = ["ArchA_32L640_AdamW", "ArchB_24L768_AdamW", "ArchC_16L896_AdamW", "ArchD_Winner_Muon"]
    a_labels = ["32L×640d\nAdamW", "24L×768d\nAdamW", "16L×896d\nAdamW", "16L×896d\nHybrid Muon"]
    runs_a = arch4["runs"]
    ood_a = [runs_a[k]["mean_5_unbiased_ood_bpb"] for k in a_keys]
    tps_a = [runs_a[k]["avg_tok_per_sec"] / 1000.0 for k in a_keys]

    x = np.arange(len(a_keys))
    colors = [PAL["light_slate"], "#8FA8C8", PAL["blue"], PAL["teal"]]
    bars = ax.bar(x, ood_a, 0.52, color=colors, edgecolor="white", linewidth=0.9, zorder=3)
    ax.set_ylabel("无偏 OOD BPB (越低越好)", fontweight="bold")
    ax.set_ylim(1.24, 1.345)
    ax.set_xticks(x)
    ax.set_xticklabels(a_labels, fontsize=8.8)
    ax.set_title("(a) 204M 架构与优化器消融 (600M tok)", pad=10)
    for idx, (bar, v, t) in enumerate(zip(bars, ood_a, tps_a)):
        col_t = PAL["teal"] if idx == 3 else CHARCOAL
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.4f}\n({t:.1f}k/s)", ha="center", va="bottom", fontsize=8.1, color=col_t, fontweight="bold" if idx == 3 else "normal")

    ax = axes[1]
    style_ax(ax)
    r24 = v24_16["runs"]["Verify_24L768_Muon_1p5B"]
    r16 = v24_16["runs"]["Verify_16L896_Muon_1p5B"]
    toks = [600, 1000, 1500]
    y24 = [r24["milestone_curve"][0]["ood_bpb"], r24["milestone_curve"][1]["ood_bpb"], r24["mean_5_unbiased_ood_bpb"]]
    y16 = [r16["milestone_curve"][0]["ood_bpb"], r16["milestone_curve"][1]["ood_bpb"], r16["mean_5_unbiased_ood_bpb"]]

    ax.plot(toks, y24, "o-", color=PAL["crimson"], linewidth=2.4, markersize=7.2, markeredgecolor="white", markeredgewidth=1.0, label="24L×768d + Hybrid Muon (选定)", zorder=4)
    ax.plot(toks, y16, "s--", color=PAL["blue"], linewidth=2.1, markersize=6.6, markeredgecolor="white", markeredgewidth=1.0, label="16L×896d + Hybrid Muon", zorder=3)
    for t, v1, v2 in zip(toks, y24, y16):
        ax.annotate(f"{v1:.4f}", (t, v1), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.3, color=PAL["crimson"], fontweight="bold")
        ax.annotate(f"{v2:.4f}", (t, v2), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.3, color=PAL["blue"])
    ax.set_xlabel("训练 Token 数 (M)", fontweight="bold")
    ax.set_ylabel("无偏 OOD BPB (越低越好)", fontweight="bold")
    ax.set_xticks(toks)
    ax.set_xlim(520, 1580)
    ax.set_ylim(1.12, 1.288)
    ax.set_title("(b) 24L vs 16L 同配 Hybrid Muon 1.5B 对照轨迹", pad=10)
    ax.legend(loc="upper right", fontsize=8.5)
    save_pub(fig_bc, "fig1bc_arch_muon_ablation")


def plot_fig2():
    recs = [json.loads(line) for line in (DATA_DIR / "eval_history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    toks = [r["tokens_B"] for r in recs]
    ood = [r["ood_bpb"] for r in recs]
    zh_prose = [r["ood_bpb_detail"]["zh_prose_c3_indep"] for r in recs]
    zh_wiki = [r["ood_bpb_detail"]["zh_wiki_clean"] for r in recs]
    zh_math = [r["ood_bpb_detail"]["zh_math_logic"] for r in recs]
    code = [r["ood_bpb_detail"]["code_modern"] for r in recs]

    m2 = [r["core_m2_pct"] for r in recs]
    m3 = [r["core_m3_pct"] for r in recs]
    m4 = [r["m4_prob_pct"] for r in recs]
    chid = [r["mcq_m2_detail"]["chid_zh"] for r in recs]
    c3 = [r["mcq_m2_detail"]["c3_zh"] for r in recs]
    cmmlu = [r["mcq_m2_detail"]["cmmlu_zh"] for r in recs]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"wspace": 0.24})

    # (a) OOD BPB WSD trajectory
    ax = axes[0]
    style_ax(ax)
    ax.axvspan(14.367, 16.55, color=PAL["sand"], alpha=0.55, zorder=0, label="Stage 2 退火区 (4096 线性衰减)")
    ax.axvline(14.367, color="#C88A00", linestyle=":", linewidth=1.3, zorder=1)

    ax.plot(toks, zh_wiki, "s--", color=PAL["purple"], linewidth=1.35, markersize=4.5, alpha=0.85, label="zh_wiki (1.1269)")
    ax.plot(toks, code, "d--", color=PAL["slate"], linewidth=1.35, markersize=4.5, alpha=0.85, label="code_modern (1.1310)")
    ax.plot(toks, zh_prose, "^--", color=PAL["blue"], linewidth=1.35, markersize=4.5, alpha=0.85, label="zh_prose (1.0508)")
    ax.plot(toks, zh_math, "v--", color=PAL["teal"], linewidth=1.35, markersize=4.5, alpha=0.85, label="zh_math (0.7876)")
    ax.plot(toks, ood, "o-", color=PAL["crimson"], linewidth=2.6, markersize=6.5, markeredgecolor="white", markeredgewidth=0.9, label="5 域无偏均值 (0.9825)", zorder=5)

    ax.annotate("S1 终点: 1.0548", (14.367, 1.0548), textcoords="offset points", xytext=(-92, -26),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.0), fontsize=8.2, fontweight="bold", color=PAL["crimson"])
    ax.annotate("WSD 退火终值:\n0.9825 (-0.0723)", (16.358, 0.9825), textcoords="offset points", xytext=(-108, -38),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.1), fontsize=8.3, fontweight="bold", color=PAL["crimson"])

    ax.set_xlabel("累计预训练 Token 数 (B)", fontweight="bold")
    ax.set_ylabel("无偏 OOD BPB (越低越好)", fontweight="bold")
    ax.set_title("(a) V5-204M 16.36B 两阶段 WSD 预训练 OOD BPB 轨迹", pad=10)
    ax.set_xlim(1.5, 16.85)
    ax.set_ylim(0.73, 1.38)
    ax.legend(loc="lower left", ncol=2, fontsize=7.6, columnspacing=0.9)

    # (b) Downstream Commonsense & Knowledge
    ax = axes[1]
    style_ax(ax)
    ax.axvspan(14.367, 16.55, color=PAL["sand"], alpha=0.55, zorder=0)
    ax.axvline(14.367, color="#C88A00", linestyle=":", linewidth=1.3, zorder=1)
    ax.plot(toks, chid, "o-", color=PAL["crimson"], linewidth=2.1, markersize=5.8, markeredgecolor="white", markeredgewidth=0.8, label="CHID 中文成语 (80.5%)")
    ax.plot(toks, c3, "s-", color=PAL["blue"], linewidth=2.0, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8, label="C3 阅读常识 (46.7%)")
    ax.plot(toks, m4, "^-", color=PAL["teal"], linewidth=2.0, markersize=5.8, markeredgecolor="white", markeredgewidth=0.8, label="M4 正确概率 (41.6%)")
    ax.plot(toks, cmmlu, "d-", color=PAL["purple"], linewidth=1.8, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8, label="CMMLU 知识 (32.4%)")
    ax.plot(toks, m2, "v-", color=PAL["amber"], linewidth=2.2, markersize=6.0, markeredgecolor="white", markeredgewidth=0.8, label="CORE M2 综合 (27.4%)")
    ax.plot(toks, m3, "P--", color=PAL["slate"], linewidth=1.6, markersize=5.2, label="CORE M3 PMI (16.5%)")

    ax.set_xlabel("累计预训练 Token 数 (B)", fontweight="bold")
    ax.set_ylabel("评测得分 / 准确率 (%)", fontweight="bold")
    ax.set_title("(b) 下游常识与知识基准随训练规模演化 (2B → 16.36B)", pad=10)
    ax.set_xlim(1.5, 16.85)
    ax.set_ylim(10, 88)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.64), fontsize=7.9)

    save_pub(fig, "fig2_pretrain_16p4b_wsd_curve")


def plot_fig3():
    s2 = json.loads((DATA_DIR / "step2_204m_all_ttt_methods.json").read_text(encoding="utf-8"))
    t1v = json.loads((DATA_DIR / "track1_mini_verify.json").read_text(encoding="utf-8"))
    M = s2["methods"]
    V = t1v["methods"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"wspace": 0.24})

    # (a) English PG-19 32K position-wise NLL
    ax = axes[0]
    style_ax(ax)
    b_en = ["0-2K", "2K-4K", "4K-8K", "8K-16K", "16K-32K"]
    x_en = np.arange(len(b_en))
    plot_specs = [
        (M["Full_Attn"], "Full Attention (4K 外推崩塌)", "o--", PAL["slate"], 1.9, 5.8),
        (M["SWA_2048"], "SWA-2048 (滑窗基线)", "s-", PAL["blue"], 2.0, 5.8),
        (V["SWA_4096"], "SWA-4096 (大滑窗算力对照)", "^--", PAL["teal"], 2.0, 6.2),
        (V["Online_TTFT_w2048_lr6e-3_1fwd"], "Online-TTFT (w=2048, lr=6e-3)", "D-", PAL["crimson"], 2.4, 6.2),
        (V["Online_TTFT_w4096_lr3e-3_1fwd"], "SWA-4096 + Online-TTFT (叠加)", "P-", PAL["purple"], 2.3, 6.8),
    ]
    for src, lbl, sty, col, lw, ms in plot_specs:
        ys = [src["en"]["buckets"][b]["nll"] for b in b_en]
        ax.plot(x_en, ys, sty, color=col, linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.85, label=lbl, zorder=4)

    ax.annotate("4K 外推崩塌\nNLL = 5.40 (PPL = 221)", (4, M["Full_Attn"]["en"]["buckets"]["16K-32K"]["nll"]),
                textcoords="offset points", xytext=(-112, -26),
                arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=1.0), fontsize=8.0, color=MUTED_TEXT)
    ax.annotate("SWA-4096 + TTFT: 3.1930\n(较 SWA-2048 降 -0.0652)", (4, V["Online_TTFT_w4096_lr3e-3_1fwd"]["en"]["buckets"]["16K-32K"]["nll"]),
                textcoords="offset points", xytext=(-185, 68),
                arrowprops=dict(arrowstyle="->", color=PAL["purple"], lw=1.1), fontsize=8.2, fontweight="bold", color=PAL["purple"])

    ax.set_xticks(x_en)
    ax.set_xticklabels(b_en)
    ax.set_xlabel("文档 Token 位置区间", fontweight="bold")
    ax.set_ylabel("Token 级 NLL 损失 (越低越好)", fontweight="bold")
    ax.set_title("(a) 英文 PG-19 (12 篇 32K 零泄漏长书) 位置级 NLL", pad=10)
    ax.set_ylim(3.05, 5.70)
    ax.legend(loc="upper left", fontsize=7.9)

    # (b) Net Delta-NLL Gain
    ax = axes[1]
    style_ax(ax)
    b_zh = ["0-2K", "2K-4K", "4K-8K", "8K-16K"]
    d_en = [V["Online_TTFT_w2048_lr6e-3_1fwd"]["en"]["buckets"][b]["nll"] - M["SWA_2048"]["en"]["buckets"][b]["nll"] for b in b_en]
    d_zh = [V["Online_TTFT_w2048_lr6e-3_1fwd"]["zh"]["buckets"][b]["nll"] - M["SWA_2048"]["zh"]["buckets"][b]["nll"] for b in b_zh]

    w = 0.34
    b1 = ax.bar(x_en - w / 2, d_en, w, color=PAL["crimson"], alpha=0.9, edgecolor="white", linewidth=0.8, label="英文 PG-19 (32K) ΔNLL", zorder=3)
    b2 = ax.bar(x_en[:4] + w / 2, d_zh, w, color=PAL["blue"], alpha=0.9, edgecolor="white", linewidth=0.8, label="中文 vcsum (16K) ΔNLL", zorder=3)
    ax.axhline(0.0, color=CHARCOAL, linewidth=0.95, zorder=4)

    for bar, v in zip(b1, d_en):
        if v < -0.001:
            ax.text(bar.get_x() + bar.get_width() / 2, v - 0.0018, f"{v:.4f}", ha="center", va="top", fontsize=7.8, color=PAL["crimson"], fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2 + 0.16, 0.0015, "0.0000 (严格零泄漏)", ha="center", va="bottom", fontsize=7.8, color=MUTED_TEXT, fontweight="bold")
    for bar, v in zip(b2, d_zh):
        if v < -0.001:
            ax.text(bar.get_x() + bar.get_width() / 2, v - 0.0018, f"{v:.4f}", ha="center", va="top", fontsize=7.8, color=PAL["blue"], fontweight="bold")

    ax.set_xticks(x_en)
    ax.set_xticklabels(b_en)
    ax.set_xlabel("文档 Token 位置区间", fontweight="bold")
    ax.set_ylabel("相对 SWA-2048 的净增益 ΔNLL (越负越好)", fontweight="bold")
    ax.set_title("(b) Online-TTFT (lr=6e-3) 随长度增长的净收益放大", pad=10)
    ax.set_ylim(-0.058, 0.009)
    ax.legend(loc="lower left", fontsize=8.3)

    save_pub(fig, "fig3_longctx_position_nll")


def plot_fig4():
    s2 = json.loads((DATA_DIR / "step2_204m_all_ttt_methods.json").read_text(encoding="utf-8"))
    t1v = json.loads((DATA_DIR / "track1_mini_verify.json").read_text(encoding="utf-8"))
    M = s2["methods"]
    V = t1v["methods"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"wspace": 0.28})

    # (a) U-shaped LR Sweep & Weight Shift
    ax = axes[0]
    style_ax(ax, has_twin=True)
    lrs = ["0\n(SWA)", "1e-3", "3e-3", "6e-3\n(最优)", "1e-2\n(过拟合)"]
    nlls = [
        M["SWA_2048"]["all"]["overall_nll"],
        M["TTT_NTP_L6_lr1e-3"]["all"]["overall_nll"],
        V["Online_TTFT_w2048_lr3e-3_1fwd"]["all"]["overall_nll"],
        V["Online_TTFT_w2048_lr6e-3_1fwd"]["all"]["overall_nll"],
        V["Online_TTFT_w2048_lr1e-2_1fwd"]["all"]["overall_nll"],
    ]
    shifts = [
        V["Online_TTFT_w2048_lr3e-3_1fwd"]["mean_rel_weight_shift"] * 100.0,
        V["Online_TTFT_w2048_lr6e-3_1fwd"]["mean_rel_weight_shift"] * 100.0,
        V["Online_TTFT_w2048_lr1e-2_1fwd"]["mean_rel_weight_shift"] * 100.0,
    ]
    x = np.arange(len(lrs))
    ax.plot(x, nlls, "o-", color=PAL["crimson"], linewidth=2.5, markersize=7.2, markeredgecolor="white", markeredgewidth=1.0, label="24 篇综合 ALL NLL (↓)", zorder=5)
    for xi, yi in zip(x, nlls):
        y_off = 10 if xi != 3 else -16
        ax.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=8.1, color=PAL["crimson"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(lrs)
    ax.set_xlabel("Online-TTFT 学习率 (后 6 层 MLP down_proj)", fontweight="bold")
    ax.set_ylabel("综合 NLL 损失 (越低越好)", color=PAL["crimson"], fontweight="bold")
    ax.set_ylim(3.592, 3.638)
    ax.set_title(r"(a) 学习率 U 型拐点与相对权重偏移 ($\|\Delta W\|/\|W_0\|$)", pad=10)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#4A505C")
    ax2.spines["right"].set_linewidth(0.85)
    ax2.grid(False)
    ax2.bar(x[2:], shifts, 0.34, color=PAL["blue"], alpha=0.28, edgecolor=PAL["blue"], linewidth=0.9, label=r"相对权重偏移 $\|\Delta W\|/\|W_0\|$ (%)", zorder=2)
    for xi, si in zip(x[2:], shifts):
        y_pos = si - 0.52 if xi == 2 else si + 0.18
        ax2.text(xi, y_pos, f"{si:.2f}%", ha="center", va="bottom", fontsize=7.9, color=PAL["blue"], fontweight="bold")
    ax2.set_ylabel("相对权重偏移 (%)", color=PAL["blue"], fontweight="bold")
    ax2.set_ylim(0, 7.6)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.9)

    # (b) Compute-Matched Accuracy vs Throughput Pareto Frontier
    ax = axes[1]
    style_ax(ax)
    pts = [
        (M["SWA_2048"], "SWA-2048 (基线)", PAL["blue"], (-38, -22)),
        (V["SWA_4096"], "SWA-4096 (大滑窗)", PAL["teal"], (-36, 12)),
        (V["Online_TTFT_w2048_lr6e-3_1fwd"], "Online-TTFT (w=2048, 单前向最优)", PAL["crimson"], (-75, -20)),
        (V["Online_TTFT_w4096_lr3e-3_1fwd"], "SWA-4096 + Online-TTFT", PAL["purple"], (12, -3)),
        (M["InPlace_TTT_c1024"], "In-Place TTT (c=1024, 闭式)", PAL["amber"], (-72, 12)),
        (M["LaCT_Muon_c1024"], "In-Place LaCT-Muon (c=1024)", PAL["slate"], (-96, -22)),
    ]
    # Subtle Pareto frontier guide connecting SWA-4096+TTFT -> Online-TTFT -> SWA-2048
    px = [V["Online_TTFT_w4096_lr3e-3_1fwd"]["all"]["tok_per_sec"] / 1000.0,
          V["Online_TTFT_w2048_lr6e-3_1fwd"]["all"]["tok_per_sec"] / 1000.0,
          M["SWA_2048"]["all"]["tok_per_sec"] / 1000.0]
    py = [V["Online_TTFT_w4096_lr3e-3_1fwd"]["en"]["buckets"]["16K-32K"]["nll"],
          V["Online_TTFT_w2048_lr6e-3_1fwd"]["en"]["buckets"]["16K-32K"]["nll"],
          M["SWA_2048"]["en"]["buckets"]["16K-32K"]["nll"]]
    ax.plot(px, py, linestyle=":", color="#CBD2D9", linewidth=1.6, zorder=2, label="帕累托前沿")

    for src, lbl, col, offset in pts:
        tx = src["all"]["tok_per_sec"] / 1000.0
        ny = src["en"]["buckets"]["16K-32K"]["nll"]
        vr = src["all"]["peak_vram_gb"]
        ax.scatter(tx, ny, s=vr * 95, color=col, alpha=0.88, edgecolors="white", linewidths=1.3, zorder=5)
        ax.scatter(tx, ny, s=vr * 95, facecolors="none", edgecolors=col, linewidths=1.0, zorder=6)
        ax.annotate(lbl, (tx, ny), textcoords="offset points", xytext=offset, fontsize=8.0, color=col, fontweight="bold")

    ax.set_xlabel("推理吞吐 (k tok/s，越靠右越快)", fontweight="bold")
    ax.set_ylabel("EN 16K–32K NLL (越靠下越准)", fontweight="bold")
    ax.set_title("(b) 算力公平对比：精度–吞吐–显存帕累托前沿 (面积∝显存)", pad=10)
    ax.set_xlim(9, 31.0)
    ax.set_ylim(3.184, 3.270)

    save_pub(fig, "fig4_ttt_efficiency_tradeoff")


def plot_fig5():
    p = DATA_DIR / "track2_formal_merged.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    R, LB = d["ruler"], d["longbench"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"wspace": 0.24})
    order = [
        ("Full_Attn", "Full Attention (上界)", PAL["blue"], "o-"),
        ("SWA_2048", "SWA-2048 (滑窗基线)", PAL["teal"], "s-"),
        ("Online_TTFT_gentle", "Online-TTFT 温和版 (L2, lr=3e-5)", PAL["amber"], "^-"),
        ("Online_TTFT_aggr", "Online-TTFT 激进版 (L6, lr=2e-4)", PAL["crimson"], "D--"),
    ]

    # (a) RULER 4K -> 32K
    ax = axes[0]
    style_ax(ax)
    lens = ["4096", "8192", "16384", "32768"]
    xl = np.arange(len(lens))
    for k, lbl, col, sty in order:
        ys = [R[k]["by_length"][L]["mean"] for L in lens]
        ax.plot(xl, ys, sty, color=col, linewidth=2.2, markersize=6.8, markeredgecolor="white", markeredgewidth=0.9,
                label=f"{lbl} (格式率 {R[k]['format_compliance_pct']}%)", zorder=4)
    ax.annotate("4K 中 40% 落在尾部 2048 窗口内\n8K–32K 全部窗口外 (均 0%)", (1.0, 0.0),
                textcoords="offset points", xytext=(15, 22),
                arrowprops=dict(arrowstyle="->", color=MUTED_TEXT, lw=1.0), fontsize=7.9, color=MUTED_TEXT)
    ax.set_xticks(xl)
    ax.set_xticklabels(["4K", "8K", "16K", "32K"])
    ax.set_xlabel("上下文长度 (自然文本干草堆，每长度 30 题)", fontweight="bold")
    ax.set_ylabel("RULER 精确召回率 (%)", fontweight="bold")
    ax.set_ylim(-6, 108)
    ax.set_title("(a) Qwen2.5-1.5B-Instruct 自然文本 RULER (120 题)", pad=10)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.8)

    # (b) LongBench 4 bilingual tasks
    ax = axes[1]
    style_ax(ax)
    tasks = ["multifieldqa_zh", "dureader", "qasper", "hotpotqa", "mean"]
    tlbls = ["MultiFieldQA\n(中)", "DuReader\n(中)", "Qasper\n(英)", "HotpotQA\n(英)", "四任务\n均值"]
    xt = np.arange(len(tasks))
    w = 0.20
    for idx, (k, lbl, col, _) in enumerate(order):
        vals = [LB[k]["by_task"][t] if t != "mean" else LB[k]["mean"] for t in tasks]
        off = (idx - 1.5) * w
        bars = ax.bar(xt + off, vals, w * 0.92, color=col, alpha=0.9, edgecolor="white", linewidth=0.7,
                      label=f"{lbl} (Dist-4={LB[k]['mean_dist4']})", zorder=3)
        for bar, v in zip(bars, vals):
            y_bump = 1.3 if (idx == 2 and v < 25) else 0.55
            ax.text(bar.get_x() + bar.get_width() / 2, v + y_bump, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, color=CHARCOAL)
    ax.set_xticks(xt)
    ax.set_xticklabels(tlbls, fontsize=8.5)
    ax.set_ylabel("LongBench 评测得分 (F1 / ROUGE-L, %)", fontweight="bold")
    ax.set_ylim(0, 53)
    ax.set_title("(b) LongBench 中英长文问答 (>3000 tok, 120 题)", pad=10)
    ax.legend(loc="upper right", fontsize=7.5)

    save_pub(fig, "fig5_track2_ruler_longbench")


def plot_fig6():
    p = DATA_DIR / "memory_wall_2k_to_64k.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    lens = d["lengths"]
    M = d["methods"]
    xl = np.arange(len(lens))
    xlbls = [f"{L // 1024}K" for L in lens]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"wspace": 0.24})
    specs = [
        ("Full_Attn", "Full Attention (O(L) 显存 / O(L²) 延迟)", PAL["slate"], "o--", 2.2),
        ("SWA_2048", "SWA-2048 (O(1) 显存基线)", PAL["blue"], "s-", 2.0),
        ("InPlace_TTT_c1024", "In-Place TTT (c=1024, 前向闭式)", PAL["teal"], "^-", 2.3),
        ("LaCT_Muon_c1024", "In-Place LaCT-Muon (c=1024)", PAL["purple"], "d-", 2.0),
        ("Online_TTFT_1fwd", "Online-TTFT (单前向反传)", PAL["crimson"], "P-", 2.1),
    ]

    # (a) Peak VRAM
    ax = axes[0]
    style_ax(ax)
    ax.axvspan(3.8, 5.2, color=PAL["sand"], alpha=0.45, zorder=0)
    for k, lbl, col, sty, lw in specs:
        ys = [M[k][str(L)]["vram_gb"] for L in lens]
        ax.plot(xl, ys, sty, color=col, linewidth=lw, markersize=6.4, markeredgecolor="white", markeredgewidth=0.9, label=lbl, zorder=4)
    ax.annotate("64K 撞上显存墙: 2.87 GB\n(In-Place TTT 仅 1.61 GB，省 44%)", (5, M["Full_Attn"]["65536"]["vram_gb"]),
                textcoords="offset points", xytext=(-178, -28),
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=1.0), fontsize=8.0, fontweight="bold", color=CHARCOAL)
    ax.set_xticks(xl)
    ax.set_xticklabels(xlbls)
    ax.set_xlabel("输入序列长度 L (单卡 RTX 3090 24GB 实测)", fontweight="bold")
    ax.set_ylabel("峰值显存占用 (GB)", fontweight="bold")
    ax.set_ylim(1.15, 3.20)
    ax.set_title("(a) 2K → 64K 峰值显存墙扩展曲线 (O(L) vs O(1))", pad=10)
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Throughput
    ax = axes[1]
    style_ax(ax)
    ax.axvspan(4.5, 5.2, color=PAL["sand"], alpha=0.45, zorder=0)
    for k, lbl, col, sty, lw in specs:
        ys = [M[k][str(L)]["tps"] / 1000.0 for L in lens]
        ax.plot(xl, ys, sty, color=col, linewidth=lw, markersize=6.4, markeredgecolor="white", markeredgewidth=0.9, label=lbl, zorder=4)
    ax.annotate("64K 吞吐交叉反超:\nIn-Place TTT 24.9k > Full Attn 20.9k (+19%)", (5, M["InPlace_TTT_c1024"]["65536"]["tps"] / 1000.0),
                textcoords="offset points", xytext=(-250, 40),
                arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=1.1), fontsize=8.0, fontweight="bold", color=PAL["teal"])
    ax.set_xticks(xl)
    ax.set_xticklabels(xlbls)
    ax.set_xlabel("输入序列长度 L (单卡 RTX 3090 24GB 实测)", fontweight="bold")
    ax.set_ylabel("推理吞吐量 (k tok/s，越高越快)", fontweight="bold")
    ax.set_ylim(14, 59)
    ax.set_title("(b) 2K → 64K 推理吞吐扩展曲线与 64K 交叉反超点", pad=10)
    ax.legend(loc="upper right", fontsize=7.8)

    save_pub(fig, "fig6_memory_wall_2k_64k")


if __name__ == "__main__":
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    print("ALL 6 PUBLICATION-GRADE FIGURES (600-DPI PNG + VECTOR PDF) GENERATED!")
